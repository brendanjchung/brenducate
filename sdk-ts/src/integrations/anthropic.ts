/**
 * Brenducate TypeScript SDK — Anthropic JS/TS Client Auto-Instrumentation
 *
 * Wraps `@anthropic-ai/sdk` clients across:
 *   - `client.messages.create(...)` (non-streaming & `stream: true`)
 *   - `client.messages.stream(...)` (MessageStream helper with `.finalMessage()` & async iteration)
 */

import { CircuitBreaker, CircuitBreakerError } from "../circuitBreaker.js";
import {
  asRecord,
  completeCall,
  evaluatePreCallGuardrails,
  extractMessagesPrompt,
  extractTenantHeader,
  isAlreadyWrapped,
  markWrapped,
  PreparedGuardrailCall,
  shipBlockedCall,
} from "../guardrail.js";
import { Brenducate } from "../monitor.js";
import { extractAnthropicUsage } from "../pricing.js";
import { ToolCallDescriptor } from "../toolFingerprint.js";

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

function wrapAnthropicEventStream(
  rawStream: AsyncIterable<unknown>,
  onComplete: (
    usageObj: Record<string, number>,
    preview: string,
    toolCalls: ToolCallDescriptor[]
  ) => void
): AsyncIterable<unknown> {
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
  let recorded = false;

  const finalize = () => {
    if (recorded) return;
    recorded = true;
    const collected = Array.from(toolBlocks.keys())
      .sort((a, b) => a - b)
      .map((idx) => toolBlocks.get(idx))
      .filter((blk): blk is { name: string; partialJson: string; initialInput?: unknown } =>
        Boolean(blk?.name)
      )
      .map((blk) => ({
        name: blk.name,
        args: blk.partialJson.length > 0 ? blk.partialJson : (blk.initialInput ?? {}),
      }));
    try {
      onComplete(usage, textChunks.join("").slice(0, 300), collected);
    } catch (err) {
      if (err instanceof CircuitBreakerError) throw err;
    }
  };

  const inspectEvent = (ev: Record<string, unknown>) => {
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
  };

  return {
    [Symbol.asyncIterator]() {
      const inner = rawStream[Symbol.asyncIterator]();
      return {
        async next() {
          const res = await inner.next();
          if (res.done) {
            finalize();
            return res;
          }
          const ev = asRecord(res.value);
          if (ev) inspectEvent(ev);
          return res;
        },
        async return(val?: unknown) {
          finalize();
          return inner.return ? inner.return(val) : { value: val, done: true };
        },
        async throw(err?: unknown) {
          finalize();
          if (inner.throw) return inner.throw(err);
          throw err;
        },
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
  const agentId = options.agentId ?? "anthropic-agent";
  const defaultTenant = options.tenantId;
  const breaker = options.circuitBreaker ?? new CircuitBreaker();

  const prepareCall = (
    rawParams: Record<string, unknown>,
    reqOptions?: Record<string, unknown>
  ): {
    callParams: Record<string, unknown>;
    cleanedOptions?: Record<string, unknown>;
    promptStr: string;
    prepared: PreparedGuardrailCall;
  } => {
    const callParams: Record<string, unknown> = { ...(rawParams ?? {}) };
    const scope = Brenducate.getCurrentScope();
    const promptStr = extractMessagesPrompt(callParams.messages);
    const requestedModel = String(callParams.model ?? DEFAULT_ANTHROPIC_MODEL);

    try {
      const { tenantId, cleanedOptions } = extractTenantHeader(
        callParams,
        reqOptions,
        scope?.tenantId,
        defaultTenant
      );
      const prepared = evaluatePreCallGuardrails({
        pulse,
        scope,
        tenantId,
        requestedModel,
        breaker,
      });
      if (prepared.wasDegraded) callParams.model = prepared.executedModel;
      return { callParams, cleanedOptions, promptStr, prepared };
    } catch (err) {
      if (err instanceof CircuitBreakerError) {
        shipBlockedCall({ pulse, agentId, scope, err, model: requestedModel, promptStr });
      }
      throw err;
    }
  };

  const recordMessage = (
    prepared: PreparedGuardrailCall,
    promptStr: string,
    startMs: number,
    usageObj: unknown,
    preview: string,
    toolCalls: ToolCallDescriptor[]
  ) => {
    completeCall({
      pulse,
      agentId,
      providerLabel: "Anthropic",
      prepared,
      promptStr,
      contentPreview: preview,
      usage: extractAnthropicUsage(usageObj),
      latencyMs: Math.max(0, Date.now() - startMs),
      toolCalls,
    });
  };

  if (client?.messages && typeof client.messages.create === "function") {
    const origCreate = client.messages.create;
    client.messages.create = async function wrappedCreate(
      params: Record<string, unknown>,
      reqOptions?: Record<string, unknown>
    ): Promise<any> {
      let prep: ReturnType<typeof prepareCall>;
      try {
        prep = prepareCall(params ?? {}, reqOptions);
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
        return reqOptions !== undefined
          ? origCreate.call(client.messages, params, reqOptions)
          : origCreate.call(client.messages, params);
      }

      const startMs = Date.now();
      const response =
        prep.cleanedOptions !== undefined
          ? await origCreate.call(client.messages, prep.callParams, prep.cleanedOptions)
          : await origCreate.call(client.messages, prep.callParams);

      if (
        prep.callParams.stream === true &&
        response &&
        typeof response[Symbol.asyncIterator] === "function"
      ) {
        return wrapAnthropicEventStream(response, (usageObj, preview, toolCalls) => {
          recordMessage(prep.prepared, prep.promptStr, startMs, usageObj, preview, toolCalls);
        });
      }

      try {
        recordMessage(
          prep.prepared,
          prep.promptStr,
          startMs,
          asRecord(response)?.usage,
          extractAnthropicPreview(response),
          extractAnthropicToolCalls(response)
        );
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
      }
      return response;
    };
  }

  if (client?.messages && typeof client.messages.stream === "function") {
    const origStream = client.messages.stream;
    client.messages.stream = function wrappedStream(
      params: Record<string, unknown>,
      reqOptions?: Record<string, unknown>
    ): any {
      let prep: ReturnType<typeof prepareCall>;
      try {
        prep = prepareCall(params ?? {}, reqOptions);
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
        return reqOptions !== undefined
          ? origStream.call(client.messages, params, reqOptions)
          : origStream.call(client.messages, params);
      }

      const startMs = Date.now();
      const msgStream =
        prep.cleanedOptions !== undefined
          ? origStream.call(client.messages, prep.callParams, prep.cleanedOptions)
          : origStream.call(client.messages, prep.callParams);

      let recorded = false;
      const recordOnce = (finalMsg: unknown) => {
        if (recorded || !finalMsg) return;
        recorded = true;
        try {
          recordMessage(
            prep.prepared,
            prep.promptStr,
            startMs,
            asRecord(finalMsg)?.usage,
            extractAnthropicPreview(finalMsg),
            extractAnthropicToolCalls(finalMsg)
          );
        } catch (err) {
          if (err instanceof CircuitBreakerError) throw err;
        }
      };

      if (msgStream && typeof msgStream.finalMessage === "function") {
        const origFinal = msgStream.finalMessage.bind(msgStream);
        msgStream.finalMessage = async () => {
          const msg = await origFinal();
          recordOnce(msg);
          return msg;
        };
        if (typeof msgStream.on === "function") {
          msgStream.on("finalMessage", (msg: unknown) => recordOnce(msg));
        }
      }

      return msgStream;
    };
  }

  markWrapped(client);
  return client;
}
