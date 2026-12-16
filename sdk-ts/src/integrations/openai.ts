/**
 * Brenducate TypeScript SDK — OpenAI JS/TS Provider Adapter
 *
 * Pure protocol translator over `CallGuardrail` across:
 *   - `client.chat.completions.create(...)` (non-streaming & streaming)
 *   - `client.responses.create(...)` (non-streaming & streaming)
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
import { extractOpenAIUsage } from "../pricing.js";

export interface WrapOpenAIOptions {
  /** Brenducate instance. Omit to run 100% locally/offline with zero network calls. */
  client?: Brenducate;
  /** @deprecated Backward-compatible alias for `client`. */
  pulse?: Brenducate;
  agentId?: string;
  tenantId?: string;
  circuitBreaker?: CircuitBreaker;
}

function extractOpenAIPrompt(params: Record<string, unknown>): string {
  const fromMessages = extractMessagesPrompt(params.messages);
  if (fromMessages) return fromMessages;
  const input = params.input;
  if (typeof input === "string") return input.slice(0, 500);
  if (Array.isArray(input) && input.length > 0) {
    const last = input[input.length - 1];
    const obj = asRecord(last);
    return obj
      ? String(obj.content ?? JSON.stringify(obj)).slice(0, 500)
      : String(last ?? "").slice(0, 500);
  }
  return "";
}

function extractResponsePreview(response: unknown): string {
  const r = asRecord(response);
  if (!r) return "";
  if (Array.isArray(r.choices) && r.choices.length > 0) {
    const msg = asRecord(asRecord(r.choices[0])?.message);
    return String(msg?.content ?? "").slice(0, 300);
  }
  return typeof r.output_text === "string" ? r.output_text.slice(0, 300) : "";
}

function extractOpenAIToolCalls(response: unknown): ToolCallDescriptor[] {
  const r = asRecord(response);
  if (!r) return [];
  const calls: ToolCallDescriptor[] = [];

  if (Array.isArray(r.choices) && r.choices.length > 0) {
    const msg = asRecord(asRecord(r.choices[0])?.message);
    if (msg && Array.isArray(msg.tool_calls)) {
      for (const raw of msg.tool_calls) {
        const item = asRecord(raw);
        const fn = asRecord(item?.function);
        if (fn && typeof fn.name === "string") {
          calls.push({ name: fn.name, args: fn.arguments ?? "" });
          continue;
        }
        const custom = asRecord(item?.custom);
        if (custom && typeof custom.name === "string") {
          calls.push({ name: custom.name, args: custom.input ?? "" });
        }
      }
    } else {
      const fn = asRecord(msg?.function_call);
      if (fn && typeof fn.name === "string") {
        calls.push({ name: fn.name, args: fn.arguments ?? "" });
      }
    }
  }

  if (Array.isArray(r.output)) {
    for (const raw of r.output) {
      const obj = asRecord(raw);
      if (!obj || typeof obj.name !== "string") continue;
      if (obj.type === "function_call") {
        calls.push({ name: obj.name, args: obj.arguments ?? "" });
      } else if (obj.type === "custom_tool_call") {
        calls.push({ name: obj.name, args: obj.input ?? "" });
      }
    }
  }

  return calls;
}

function createOpenAIStreamInspector(): StreamInspector {
  let capturedUsage: unknown = null;
  const textChunks: string[] = [];
  const deltaToolCalls = new Map<number, { name: string; args: string }>();
  let responseToolCalls: ToolCallDescriptor[] = [];
  const itemDoneToolCalls: ToolCallDescriptor[] = [];

  return {
    inspectChunk(chunk) {
      if (chunk.usage) capturedUsage = chunk.usage;
      const respObj = asRecord(chunk.response);
      if (respObj) {
        if (respObj.usage) capturedUsage = respObj.usage;
        if (chunk.type === "response.completed") {
          const extracted = extractOpenAIToolCalls(respObj);
          if (extracted.length > 0) responseToolCalls = extracted;
        }
      }
      if (chunk.type === "response.output_item.done") {
        const item = asRecord(chunk.item);
        if (item && typeof item.name === "string") {
          if (item.type === "function_call") {
            itemDoneToolCalls.push({ name: item.name, args: item.arguments ?? "" });
          } else if (item.type === "custom_tool_call") {
            itemDoneToolCalls.push({ name: item.name, args: item.input ?? "" });
          }
        }
      }
      if (Array.isArray(chunk.choices) && chunk.choices.length > 0) {
        const delta = asRecord(asRecord(chunk.choices[0])?.delta);
        if (typeof delta?.content === "string" && textChunks.length < 40) {
          textChunks.push(delta.content);
        }
        if (Array.isArray(delta?.tool_calls)) {
          for (const rawTc of delta.tool_calls) {
            const tc = asRecord(rawTc);
            const fn = asRecord(tc?.function);
            if (!tc || !fn) continue;
            const idx = typeof tc.index === "number" ? tc.index : deltaToolCalls.size;
            const existing = deltaToolCalls.get(idx) ?? { name: "", args: "" };
            if (typeof fn.name === "string") existing.name += fn.name;
            if (typeof fn.arguments === "string") existing.args += fn.arguments;
            deltaToolCalls.set(idx, existing);
          }
        }
      } else if (typeof chunk.delta === "string" && textChunks.length < 40) {
        textChunks.push(chunk.delta);
      }
    },
    finish(): CompletedCallData {
      const toolCalls =
        deltaToolCalls.size > 0
          ? Array.from(deltaToolCalls.keys())
              .sort((a, b) => a - b)
              .map((idx) => deltaToolCalls.get(idx))
              .filter((e): e is { name: string; args: string } => Boolean(e?.name))
          : responseToolCalls.length > 0
            ? responseToolCalls
            : itemDoneToolCalls;
      return {
        usage: extractOpenAIUsage(capturedUsage),
        contentPreview: textChunks.join("").slice(0, 300),
        toolCalls,
      };
    },
  };
}

/**
 * Wrap an OpenAI JS/TS client (`new OpenAI()`) with in-process Brenducate guardrails.
 * Idempotent: calling `wrapOpenAI(client)` multiple times (e.g. under HMR) is a safe no-op.
 */
export function wrapOpenAI<T extends Record<string, any>>(
  client: T,
  options: WrapOpenAIOptions = {}
): T {
  if (isAlreadyWrapped(client)) return client;

  const pulse = options.client ?? options.pulse ?? new Brenducate();
  const guardrail = pulse._createGuardrail({
    agentId: options.agentId ?? "openai-agent",
    providerLabel: "OpenAI",
    defaultTenant: options.tenantId,
    breaker: options.circuitBreaker ?? new CircuitBreaker(),
  });

  const makeWrappedCreate = (
    targetObj: Record<string, any>,
    origCreate: (...args: any[]) => Promise<any>,
    injectStreamUsage: boolean
  ) => {
    return function wrappedCreate(
      params: Record<string, unknown>,
      reqOptions?: Record<string, unknown>
    ): Promise<any> {
      return guardrail.executeAsync({
        rawParams: params,
        requestOptions: reqOptions,
        defaultModel: "gpt-5",
        extractPrompt: extractOpenAIPrompt,
        prepareRequest(ctx) {
          if (ctx.wasDegraded) ctx.callParams.model = ctx.executedModel;
          if (injectStreamUsage && ctx.callParams.stream === true) {
            ctx.callParams.stream_options = {
              ...(asRecord(ctx.callParams.stream_options) ?? {}),
              include_usage: true,
            };
          }
        },
        invoke(ctx) {
          return ctx.cleanedOptions !== undefined
            ? origCreate.call(targetObj, ctx.callParams, ctx.cleanedOptions)
            : origCreate.call(targetObj, ctx.callParams);
        },
        invokeRaw() {
          return reqOptions !== undefined
            ? origCreate.call(targetObj, params, reqOptions)
            : origCreate.call(targetObj, params);
        },
        handleResponse(response, ctx, complete) {
          if (
            ctx.callParams.stream === true &&
            response &&
            typeof response[Symbol.asyncIterator] === "function"
          ) {
            return guardrail.wrapAsyncIterable(
              response,
              createOpenAIStreamInspector(),
              complete
            );
          }
          complete({
            usage: extractOpenAIUsage(asRecord(response)?.usage),
            contentPreview: extractResponsePreview(response),
            toolCalls: extractOpenAIToolCalls(response),
          });
          return response;
        },
      });
    };
  };

  if (client?.chat?.completions && typeof client.chat.completions.create === "function") {
    client.chat.completions.create = makeWrappedCreate(
      client.chat.completions,
      client.chat.completions.create,
      true
    );
  }
  if (client?.responses && typeof client.responses.create === "function") {
    client.responses.create = makeWrappedCreate(
      client.responses,
      client.responses.create,
      false
    );
  }

  markWrapped(client);
  return client;
}
