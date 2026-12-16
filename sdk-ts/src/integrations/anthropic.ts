/**
 * Brenducate TypeScript SDK — Anthropic JS/TS Provider Adapter
 *
 * Pure protocol translator over `CallGuardrail` across:
 *   - `client.messages.create(...)` (non-streaming & `stream: true`)
 *   - `client.messages.stream(...)` (MessageStream helper with `.finalMessage()`)
 */

import { CircuitBreaker } from "../circuitBreaker.js";
import {
  asRecord,
  CompletedCallData,
  extractMessagesPrompt,
  isAlreadyWrapped,
  markWrapped,
  StreamInspector,
  ToolCallDescriptor,
} from "../guardrail.js";
import { Brenducate } from "../monitor.js";
import { extractAnthropicUsage } from "../pricing.js";

export interface WrapAnthropicOptions {
  /** Brenducate instance. Omit to run 100% locally/offline with zero network calls. */
  client?: Brenducate;
  /** @deprecated Backward-compatible alias for `client`. */
  pulse?: Brenducate;
  agentId?: string;
  tenantId?: string;
  circuitBreaker?: CircuitBreaker;
}

const DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5-20250929";

function extractAnthropicPreview(response: unknown): string {
  const content = asRecord(response)?.content;
  if (!Array.isArray(content)) return "";
  return content
    .map((b) => String(asRecord(b)?.text ?? ""))
    .filter(Boolean)
    .join(" ")
    .slice(0, 300);
}

function extractAnthropicToolCalls(response: unknown): ToolCallDescriptor[] {
  const content = asRecord(response)?.content;
  if (!Array.isArray(content)) return [];
  const calls: ToolCallDescriptor[] = [];
  for (const block of content) {
    const b = asRecord(block);
    if (b?.type === "tool_use" && typeof b.name === "string") {
      calls.push({ name: b.name, args: b.input ?? {} });
    }
  }
  return calls;
}

function extractAnthropicCompletedData(response: unknown): CompletedCallData {
  return {
    usage: extractAnthropicUsage(asRecord(response)?.usage),
    contentPreview: extractAnthropicPreview(response),
    toolCalls: extractAnthropicToolCalls(response),
  };
}

function createAnthropicStreamInspector(): StreamInspector {
  const usage: Record<string, number> = {
    input_tokens: 0,
    cache_read_input_tokens: 0,
    cache_creation_input_tokens: 0,
    output_tokens: 0,
  };
  const textChunks: string[] = [];
  const toolBlocks = new Map<
    number,
    { name: string; partialJson: string; initialInput?: unknown }
  >();

  return {
    inspectChunk(ev) {
      if (ev.type === "message_start") {
        const u = asRecord(asRecord(ev.message)?.usage);
        if (u) {
          usage.input_tokens = Number(u.input_tokens ?? usage.input_tokens);
          usage.cache_read_input_tokens = Number(
            u.cache_read_input_tokens ?? usage.cache_read_input_tokens
          );
          usage.cache_creation_input_tokens = Number(
            u.cache_creation_input_tokens ?? usage.cache_creation_input_tokens
          );
          usage.output_tokens = Number(u.output_tokens ?? usage.output_tokens);
        }
      } else if (ev.type === "message_delta") {
        const u = asRecord(ev.usage);
        if (u?.output_tokens !== undefined) usage.output_tokens = Number(u.output_tokens);
      } else if (ev.type === "content_block_start") {
        const cb = asRecord(ev.content_block);
        if (cb?.type === "tool_use" && typeof cb.name === "string") {
          const idx = typeof ev.index === "number" ? ev.index : toolBlocks.size;
          toolBlocks.set(idx, { name: cb.name, partialJson: "", initialInput: cb.input });
        }
      } else if (ev.type === "content_block_delta") {
        const delta = asRecord(ev.delta);
        if (typeof delta?.text === "string" && textChunks.length < 40) {
          textChunks.push(delta.text);
        } else if (delta?.type === "input_json_delta" && typeof delta.partial_json === "string") {
          const idx = typeof ev.index === "number" ? ev.index : toolBlocks.size - 1;
          const existing = toolBlocks.get(idx);
          if (existing) existing.partialJson += delta.partial_json;
        }
      }
    },
    finish(): CompletedCallData {
      const toolCalls = Array.from(toolBlocks.keys())
        .sort((a, b) => a - b)
        .map((idx) => toolBlocks.get(idx))
        .filter(
          (blk): blk is { name: string; partialJson: string; initialInput?: unknown } =>
            Boolean(blk?.name)
        )
        .map((blk) => ({
          name: blk.name,
          args: blk.partialJson.length > 0 ? blk.partialJson : (blk.initialInput ?? {}),
        }));
      return {
        usage: extractAnthropicUsage(usage),
        contentPreview: textChunks.join("").slice(0, 300),
        toolCalls,
      };
    },
  };
}

/**
 * Wrap an Anthropic JS/TS client (`new Anthropic()`) with in-process Brenducate guardrails.
 * Idempotent: calling `wrapAnthropic(client)` multiple times (e.g. under HMR) is a safe no-op.
 */
export function wrapAnthropic<T extends Record<string, any>>(
  client: T,
  options: WrapAnthropicOptions = {}
): T {
  if (isAlreadyWrapped(client)) return client;

  const pulse = options.client ?? options.pulse ?? new Brenducate();
  const guardrail = pulse._createGuardrail({
    agentId: options.agentId ?? "anthropic-agent",
    providerLabel: "Anthropic",
    defaultTenant: options.tenantId,
    breaker: options.circuitBreaker ?? new CircuitBreaker(),
  });

  if (client?.messages && typeof client.messages.create === "function") {
    const origCreate = client.messages.create;
    client.messages.create = function wrappedCreate(
      params: Record<string, unknown>,
      reqOptions?: Record<string, unknown>
    ): Promise<any> {
      return guardrail.executeAsync({
        rawParams: params,
        requestOptions: reqOptions,
        defaultModel: DEFAULT_ANTHROPIC_MODEL,
        extractPrompt: (p) => extractMessagesPrompt(p.messages),
        prepareRequest(ctx) {
          if (ctx.wasDegraded) ctx.callParams.model = ctx.executedModel;
        },
        invoke(ctx) {
          return ctx.cleanedOptions !== undefined
            ? origCreate.call(client.messages, ctx.callParams, ctx.cleanedOptions)
            : origCreate.call(client.messages, ctx.callParams);
        },
        invokeRaw() {
          return reqOptions !== undefined
            ? origCreate.call(client.messages, params, reqOptions)
            : origCreate.call(client.messages, params);
        },
        handleResponse(response, ctx, complete) {
          if (
            ctx.callParams.stream === true &&
            response &&
            typeof response[Symbol.asyncIterator] === "function"
          ) {
            return guardrail.wrapAsyncIterable(
              response,
              createAnthropicStreamInspector(),
              complete
            );
          }
          complete(extractAnthropicCompletedData(response));
          return response;
        },
      });
    };
  }

  if (client?.messages && typeof client.messages.stream === "function") {
    const origStream = client.messages.stream;
    client.messages.stream = function wrappedStream(
      params: Record<string, unknown>,
      reqOptions?: Record<string, unknown>
    ): any {
      return guardrail.executeSync({
        rawParams: params,
        requestOptions: reqOptions,
        defaultModel: DEFAULT_ANTHROPIC_MODEL,
        extractPrompt: (p) => extractMessagesPrompt(p.messages),
        prepareRequest(ctx) {
          if (ctx.wasDegraded) ctx.callParams.model = ctx.executedModel;
        },
        invoke(ctx) {
          return ctx.cleanedOptions !== undefined
            ? origStream.call(client.messages, ctx.callParams, ctx.cleanedOptions)
            : origStream.call(client.messages, ctx.callParams);
        },
        invokeRaw() {
          return reqOptions !== undefined
            ? origStream.call(client.messages, params, reqOptions)
            : origStream.call(client.messages, params);
        },
        handleResponse(msgStream, _ctx, complete) {
          const finishMessage = (finalMsg: unknown) => {
            if (finalMsg) complete(extractAnthropicCompletedData(finalMsg));
          };
          if (msgStream && typeof msgStream.finalMessage === "function") {
            const origFinal = msgStream.finalMessage.bind(msgStream);
            msgStream.finalMessage = async () => {
              const msg = await origFinal();
              finishMessage(msg);
              return msg;
            };
            if (typeof msgStream.on === "function") {
              msgStream.on("finalMessage", finishMessage);
            }
          }
          return msgStream;
        },
      });
    };
  }

  markWrapped(client);
  return client;
}
