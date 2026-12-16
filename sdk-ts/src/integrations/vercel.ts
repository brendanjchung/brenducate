/**
 * Brenducate TypeScript SDK — Vercel AI SDK (`ai`) Middleware & Model Wrapper
 *
 * Works seamlessly across Vercel AI SDK v3, v4, v5, and v6 language model shapes
 * with zero runtime dependency on `ai`.
 */

import { CircuitBreaker, CircuitBreakerError } from "../circuitBreaker.js";
import {
  asRecord,
  completeCall,
  evaluatePreCallGuardrails,
  extractMessagesPrompt,
  isAlreadyWrapped,
  markWrapped,
  PreparedGuardrailCall,
  shipBlockedCall,
} from "../guardrail.js";
import { Brenducate } from "../monitor.js";
import { extractVercelUsage } from "../pricing.js";
import { ToolCallDescriptor } from "../toolFingerprint.js";

export interface VercelLanguageModelLike {
  modelId: string;
  provider?: string;
  specificationVersion?: string;
  doGenerate: (options: Record<string, unknown>) => Promise<Record<string, any>>;
  doStream: (options: Record<string, unknown>) => Promise<Record<string, any>>;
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
  /** Optional cheaper same-family Vercel AI SDK language model instance for Smart Degradation. */
  fallbackModel?: VercelLanguageModelLike;
  /** Dynamic resolver returning a Vercel AI SDK model for the degraded model ID. */
  resolveFallbackModel?: (degradedModelId: string) => VercelLanguageModelLike | null | undefined;
}

function extractVercelPrompt(params: Record<string, unknown>): string {
  if (typeof params.prompt === "string") return params.prompt.slice(0, 500);
  return extractMessagesPrompt(params.prompt);
}

function extractVercelToolCalls(result: unknown): ToolCallDescriptor[] {
  const r = asRecord(result);
  if (!r) return [];
  const calls: ToolCallDescriptor[] = [];

  const collectFrom = (items: unknown[], requireToolType: boolean) => {
    for (const raw of items) {
      const obj = asRecord(raw);
      if (!obj) continue;
      if (requireToolType && obj.type !== "tool-call") continue;
      const name = String(obj.toolName ?? obj.name ?? "").trim();
      if (name) {
        calls.push({
          name,
          args: obj.input !== undefined ? obj.input : (obj.args ?? {}),
        });
      }
    }
  };

  if (Array.isArray(r.toolCalls) && r.toolCalls.length > 0) {
    collectFrom(r.toolCalls, false);
  } else if (Array.isArray(r.content)) {
    collectFrom(r.content, true);
  }
  return calls;
}

interface VercelPrepared {
  prepared: PreparedGuardrailCall;
  fallbackTarget: VercelLanguageModelLike | null;
  promptStr: string;
}

function prepareVercelCall(
  pulse: Brenducate,
  agentId: string,
  options: BrenducateVercelOptions,
  breaker: CircuitBreaker,
  model: VercelLanguageModelLike,
  params: Record<string, unknown>
): VercelPrepared {
  const scope = Brenducate.getCurrentScope();
  const tenantId = scope?.tenantId ?? options.tenantId ?? "default";
  const requestedModel = model.modelId || "gpt-5";
  const promptStr = extractVercelPrompt(params);

  let base: PreparedGuardrailCall;
  try {
    base = evaluatePreCallGuardrails({
      pulse,
      scope,
      tenantId,
      requestedModel,
      breaker,
    });
  } catch (err) {
    if (err instanceof CircuitBreakerError) {
      shipBlockedCall({ pulse, agentId, scope, err, model: requestedModel, promptStr });
    }
    throw err;
  }

  let fallbackTarget: VercelLanguageModelLike | null = null;
  let executedModel = requestedModel;
  let wasDegraded = false;

  if (base.wasDegraded) {
    fallbackTarget = options.resolveFallbackModel
      ? (options.resolveFallbackModel(base.executedModel) ?? null)
      : (options.fallbackModel ?? null);
    if (fallbackTarget) {
      executedModel = fallbackTarget.modelId || base.executedModel;
      wasDegraded = executedModel.toLowerCase() !== requestedModel.toLowerCase();
    }
  }

  return {
    prepared: { ...base, executedModel, wasDegraded },
    fallbackTarget,
    promptStr,
  };
}

/**
 * Create a Vercel AI SDK `LanguageModelMiddleware` compatible with `wrapLanguageModel(...)`.
 */
export function brenducateMiddleware(options: BrenducateVercelOptions = {}) {
  const pulse = options.client ?? options.pulse ?? new Brenducate();
  const agentId = options.agentId ?? "vercel-ai-agent";
  const breaker = options.circuitBreaker ?? new CircuitBreaker();

  const recordResult = (
    vp: VercelPrepared,
    startMs: number,
    usageObj: unknown,
    providerMetadata: Record<string, unknown> | undefined,
    contentPreview: string,
    toolCalls: ToolCallDescriptor[]
  ) => {
    completeCall({
      pulse,
      agentId,
      providerLabel: "Vercel AI",
      prepared: vp.prepared,
      promptStr: vp.promptStr,
      contentPreview,
      usage: extractVercelUsage(usageObj, providerMetadata, vp.prepared.executedModel),
      latencyMs: Math.max(0, Date.now() - startMs),
      toolCalls,
    });
  };

  return {
    wrapGenerate: async ({
      doGenerate,
      params,
      model,
    }: {
      doGenerate: () => Promise<Record<string, any>>;
      params: Record<string, unknown>;
      model: VercelLanguageModelLike;
    }) => {
      let vp: VercelPrepared;
      try {
        vp = prepareVercelCall(pulse, agentId, options, breaker, model, params ?? {});
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
        return doGenerate();
      }

      const startMs = Date.now();
      const result = vp.fallbackTarget
        ? await vp.fallbackTarget.doGenerate(params)
        : await doGenerate();

      try {
        const textPreview =
          typeof result?.text === "string"
            ? result.text
            : Array.isArray(result?.content)
              ? result.content.map((c: Record<string, unknown>) => String(c?.text ?? "")).join(" ")
              : "";
        recordResult(
          vp,
          startMs,
          result?.usage,
          asRecord(result?.providerMetadata),
          textPreview,
          extractVercelToolCalls(result)
        );
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
      }
      return result;
    },

    wrapStream: async ({
      doStream,
      params,
      model,
    }: {
      doStream: () => Promise<Record<string, any>>;
      params: Record<string, unknown>;
      model: VercelLanguageModelLike;
    }) => {
      let vp: VercelPrepared;
      try {
        vp = prepareVercelCall(pulse, agentId, options, breaker, model, params ?? {});
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
        return doStream();
      }

      const startMs = Date.now();
      const result = vp.fallbackTarget
        ? await vp.fallbackTarget.doStream(params)
        : await doStream();

      const rawStream = result?.stream as ReadableStream<Record<string, unknown>> | undefined;
      if (!rawStream || typeof rawStream.pipeThrough !== "function") {
        return result;
      }

      let finalUsage: unknown = null;
      let providerMeta: Record<string, unknown> | undefined = undefined;
      const textChunks: string[] = [];
      const streamToolCalls: ToolCallDescriptor[] = [];
      const seenToolIds = new Set<string>();
      const inputBlocks = new Map<string, { name: string; args: string }>();

      const transform = new TransformStream<Record<string, unknown>, Record<string, unknown>>({
        transform(chunk, controller) {
          const obj = asRecord(chunk);
          if (obj) {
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
          }
          controller.enqueue(chunk);
        },
        flush() {
          for (const [id, blk] of inputBlocks.entries()) {
            if (!seenToolIds.has(id) && blk.name) {
              streamToolCalls.push({ name: blk.name, args: blk.args });
            }
          }
          try {
            recordResult(
              vp,
              startMs,
              finalUsage,
              providerMeta,
              textChunks.join("").slice(0, 300),
              streamToolCalls
            );
          } catch (err) {
            if (err instanceof CircuitBreakerError) throw err;
          }
        },
      });

      return { ...result, stream: rawStream.pipeThrough(transform) };
    },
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
