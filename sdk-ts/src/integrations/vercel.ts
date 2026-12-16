/**
 * Brenducate TypeScript SDK — Vercel AI SDK Provider Adapter
 *
 * Pure protocol translator over `CallGuardrail` for Next.js / Edge / Node apps
 * using Vercel AI SDK (`ai` v3 / v4 / v5) via `brenducateMiddleware` or `wrapVercelModel`.
 */

import { CircuitBreaker } from "../circuitBreaker.js";
import {
  asRecord,
  CompletedCallData,
  isAlreadyWrapped,
  markWrapped,
  ResolvedDegradation,
  StreamInspector,
  ToolCallDescriptor,
} from "../guardrail.js";
import { Brenducate } from "../monitor.js";
import { extractVercelUsage } from "../pricing.js";

export interface VercelLanguageModelLike {
  modelId: string;
  provider?: string;
  specificationVersion?: string;
  doGenerate: (params: Record<string, unknown>) => Promise<Record<string, any>>;
  doStream: (params: Record<string, unknown>) => Promise<Record<string, any>>;
  [key: string]: unknown;
}

export interface BrenducateVercelOptions {
  /** Brenducate instance. Omit to run 100% locally/offline with zero network calls. */
  client?: Brenducate;
  /** @deprecated Backward-compatible alias for `client`. */
  pulse?: Brenducate;
  agentId?: string;
  tenantId?: string;
  circuitBreaker?: CircuitBreaker;
  /** Optional same-family fallback model instance used when Smart Degradation activates. */
  fallbackModel?: VercelLanguageModelLike;
  /** Optional factory resolving a stepped-down model name (e.g. `gpt-5-mini`) to a Vercel model instance. */
  resolveFallbackModel?: (targetModelId: string) => VercelLanguageModelLike | null | undefined;
}

function extractVercelPrompt(params: Record<string, unknown>): string {
  const prompt = params.prompt;
  if (typeof prompt === "string") return prompt.slice(0, 500);
  if (Array.isArray(prompt) && prompt.length > 0) {
    const last = asRecord(prompt[prompt.length - 1]);
    const content = last?.content;
    if (Array.isArray(content)) {
      return content
        .map((c) => String(asRecord(c)?.text ?? ""))
        .filter(Boolean)
        .join(" ")
        .slice(0, 500);
    }
    return String(content ?? "").slice(0, 500);
  }
  return "";
}

function extractVercelToolCalls(result: unknown): ToolCallDescriptor[] {
  const r = asRecord(result);
  if (!r) return [];
  const calls: ToolCallDescriptor[] = [];

  const collectFrom = (items: unknown[], requireType: boolean) => {
    for (const raw of items) {
      const obj = asRecord(raw);
      if (!obj) continue;
      if (requireType && obj.type !== "tool-call") continue;
      const name = String(obj.toolName ?? obj.name ?? "").trim();
      if (!name) continue;
      const args = obj.input !== undefined ? obj.input : (obj.args ?? {});
      calls.push({ name, args });
    }
  };

  if (Array.isArray(r.toolCalls) && r.toolCalls.length > 0) {
    collectFrom(r.toolCalls, false);
  } else if (Array.isArray(r.content)) {
    collectFrom(r.content, true);
  }
  return calls;
}

function createVercelStreamInspector(executedModel: string): StreamInspector {
  let finalUsage: unknown = null;
  let providerMeta: Record<string, unknown> | undefined = undefined;
  const textChunks: string[] = [];
  const streamToolCalls: ToolCallDescriptor[] = [];
  const seenToolIds = new Set<string>();
  const inputBlocks = new Map<string, { name: string; args: string }>();

  return {
    inspectChunk(obj) {
      if (obj.type === "text-delta") {
        const t = obj.textDelta ?? obj.delta;
        if (typeof t === "string" && textChunks.length < 40) textChunks.push(t);
      } else if (obj.type === "tool-call") {
        const name = String(obj.toolName ?? obj.name ?? "").trim();
        const id = String(obj.toolCallId ?? obj.id ?? "");
        if (id) seenToolIds.add(id);
        if (name) {
          streamToolCalls.push({
            name,
            args: obj.input !== undefined ? obj.input : (obj.args ?? {}),
          });
        }
      } else if (obj.type === "tool-input-start") {
        const id = String(obj.id ?? obj.toolCallId ?? "");
        const name = String(obj.toolName ?? obj.name ?? "").trim();
        if (id && name) inputBlocks.set(id, { name, args: "" });
      } else if (obj.type === "tool-input-delta") {
        const blk = inputBlocks.get(String(obj.id ?? obj.toolCallId ?? ""));
        if (blk && typeof obj.delta === "string") blk.args += obj.delta;
      } else if (obj.type === "finish") {
        if (obj.usage) finalUsage = obj.usage;
        providerMeta = asRecord(obj.providerMetadata) ?? providerMeta;
      }
    },
    finish(): CompletedCallData {
      for (const [id, blk] of inputBlocks.entries()) {
        if (!seenToolIds.has(id) && blk.name) {
          streamToolCalls.push({ name: blk.name, args: blk.args });
        }
      }
      return {
        usage: extractVercelUsage(finalUsage, providerMeta, executedModel),
        contentPreview: textChunks.join("").slice(0, 300),
        toolCalls: streamToolCalls,
      };
    },
  };
}

/**
 * Create a Vercel AI SDK `LanguageModelMiddleware` compatible with `wrapLanguageModel(...)`.
 */
export function brenducateMiddleware(options: BrenducateVercelOptions = {}) {
  const pulse = options.client ?? options.pulse ?? new Brenducate();
  const guardrail = pulse._createGuardrail({
    agentId: options.agentId ?? "vercel-ai-agent",
    providerLabel: "Vercel AI",
    defaultTenant: options.tenantId,
    breaker: options.circuitBreaker ?? new CircuitBreaker(),
  });

  /**
   * Two-phase degradation confirmation: return `null` when no fallback model is
   * configured so `CallGuardrail` does NOT prematurely mutate ExecutionState.
   */
  const resolveDegradedModel = (
    targetModelId: string
  ): ResolvedDegradation<VercelLanguageModelLike> | null => {
    const fallbackTarget = options.resolveFallbackModel
      ? (options.resolveFallbackModel(targetModelId) ?? null)
      : (options.fallbackModel ?? null);
    if (!fallbackTarget) return null;
    return {
      executedModel: fallbackTarget.modelId || targetModelId,
      state: fallbackTarget,
    };
  };

  return {
    wrapGenerate: ({
      doGenerate,
      params,
      model,
    }: {
      doGenerate: () => Promise<Record<string, any>>;
      params: Record<string, unknown>;
      model: VercelLanguageModelLike;
    }) =>
      guardrail.executeAsync<Record<string, any>, VercelLanguageModelLike>({
        rawParams: { ...(params ?? {}), model: model.modelId || "gpt-5" },
        defaultModel: model.modelId || "gpt-5",
        extractPrompt: extractVercelPrompt,
        resolveDegradedModel,
        invoke(ctx) {
          return ctx.degradeState ? ctx.degradeState.doGenerate(params) : doGenerate();
        },
        invokeRaw: doGenerate,
        handleResponse(result, ctx, complete) {
          const textPreview =
            typeof result?.text === "string"
              ? result.text
              : Array.isArray(result?.content)
                ? result.content.map((c: Record<string, unknown>) => String(c?.text ?? "")).join(" ")
                : "";
          complete({
            usage: extractVercelUsage(
              result?.usage,
              asRecord(result?.providerMetadata),
              ctx.executedModel
            ),
            contentPreview: textPreview,
            toolCalls: extractVercelToolCalls(result),
          });
          return result;
        },
      }),

    wrapStream: ({
      doStream,
      params,
      model,
    }: {
      doStream: () => Promise<Record<string, any>>;
      params: Record<string, unknown>;
      model: VercelLanguageModelLike;
    }) =>
      guardrail.executeAsync<Record<string, any>, VercelLanguageModelLike>({
        rawParams: { ...(params ?? {}), model: model.modelId || "gpt-5" },
        defaultModel: model.modelId || "gpt-5",
        extractPrompt: extractVercelPrompt,
        resolveDegradedModel,
        invoke(ctx) {
          return ctx.degradeState ? ctx.degradeState.doStream(params) : doStream();
        },
        invokeRaw: doStream,
        handleResponse(result, ctx, complete) {
          const rawStream = result?.stream as ReadableStream<Record<string, unknown>> | undefined;
          if (!rawStream || typeof rawStream.pipeThrough !== "function") {
            return result;
          }
          return {
            ...result,
            stream: guardrail.wrapReadableStream(
              rawStream,
              createVercelStreamInspector(ctx.executedModel),
              complete
            ),
          };
        },
      }),
  };
}

/**
 * Convenience 1-line wrapper around any Vercel AI SDK language model.
 * Idempotent: wrapping an already-wrapped model returns it unchanged.
 */
export function wrapVercelModel<T extends VercelLanguageModelLike>(
  model: T,
  options: BrenducateVercelOptions = {}
): T {
  if (isAlreadyWrapped(model)) return model;
  const mw = brenducateMiddleware(options);
  const wrapped = {
    ...model,
    doGenerate: (params: Record<string, unknown>) =>
      mw.wrapGenerate({ doGenerate: () => model.doGenerate(params), params, model }),
    doStream: (params: Record<string, unknown>) =>
      mw.wrapStream({ doStream: () => model.doStream(params), params, model }),
  };
  markWrapped(wrapped);
  return wrapped;
}
