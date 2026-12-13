/**
 * Brenducate TypeScript SDK — Vercel AI SDK (`ai`) Middleware & Model Wrapper
 *
 * Drop-in support for Next.js App Router, Route Handlers, and Server Actions using
 * Vercel AI SDK (`generateText`, `streamText`, `wrapLanguageModel`).
 *
 * Works seamlessly across Vercel AI SDK v3, v4, v5, and v6 language model shapes
 * with zero runtime dependency on `ai`.
 */

import {
  CircuitBreaker,
  CircuitBreakerError,
  ExecutionState,
  TenantBudgetExceededError,
} from "../circuitBreaker.js";
import { Brenducate, TraceContext } from "../monitor.js";
import {
  calculateCost,
  calculateDegradationSavings,
  extractVercelUsage,
} from "../pricing.js";
import {
  formatToolCallSignature,
  ToolCallDescriptor,
} from "../toolFingerprint.js";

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
  /**
   * Optional cheaper same-family Vercel AI SDK language model instance to route to
   * when Smart Degradation triggers (e.g. `openai("gpt-5-mini")` or `anthropic("claude-haiku-4-5-20251001")`).
   */
  fallbackModel?: VercelLanguageModelLike;
  /**
   * Dynamic resolver returning a Vercel AI SDK language model for the degraded model ID
   * (e.g. `(modelId) => openai(modelId)` or `(modelId) => anthropic(modelId)`).
   */
  resolveFallbackModel?: (degradedModelId: string) => VercelLanguageModelLike | null | undefined;
}

function extractVercelPrompt(params: Record<string, unknown>): string {
  const prompt = params.prompt;
  if (typeof prompt === "string") return prompt.slice(0, 500);
  if (Array.isArray(prompt) && prompt.length > 0) {
    const last = prompt[prompt.length - 1] as Record<string, unknown> | undefined;
    const content = last?.content;
    if (Array.isArray(content)) {
      return content
        .map((c) => (typeof c === "object" && c ? String((c as Record<string, unknown>).text ?? "") : ""))
        .filter(Boolean)
        .join(" ")
        .slice(0, 500);
    }
    return String(content ?? "").slice(0, 500);
  }
  return "";
}

function extractVercelToolCalls(result: unknown): ToolCallDescriptor[] {
  if (!result || typeof result !== "object") return [];
  const r = result as Record<string, unknown>;
  const calls: ToolCallDescriptor[] = [];

  if (Array.isArray(r.toolCalls) && r.toolCalls.length > 0) {
    for (const tc of r.toolCalls) {
      if (!tc || typeof tc !== "object") continue;
      const obj = tc as Record<string, unknown>;
      const name = String(obj.toolName ?? obj.name ?? "").trim();
      if (name) {
        calls.push({
          name,
          args: obj.input !== undefined ? obj.input : (obj.args ?? {}),
        });
      }
    }
    return calls;
  }

  if (Array.isArray(r.content)) {
    for (const part of r.content) {
      if (!part || typeof part !== "object") continue;
      const obj = part as Record<string, unknown>;
      if (obj.type === "tool-call") {
        const name = String(obj.toolName ?? obj.name ?? "").trim();
        if (name) {
          calls.push({
            name,
            args: obj.input !== undefined ? obj.input : (obj.args ?? {}),
          });
        }
      }
    }
  }

  return calls;
}

interface VercelDecision {
  tenantId: string;
  requestedModel: string;
  executedModel: string;
  wasDegraded: boolean;
  fallbackTarget?: VercelLanguageModelLike | null;
  promptStr: string;
  ctx?: TraceContext;
  runState?: ExecutionState;
  effectiveBreaker: CircuitBreaker;
}

function evaluateVercelGuardrails(
  pulse: Brenducate,
  options: BrenducateVercelOptions,
  breaker: CircuitBreaker,
  model: VercelLanguageModelLike,
  params: Record<string, unknown>
): VercelDecision {
  const tenantId =
    Brenducate.getCurrentTenantId() ?? options.tenantId ?? "default";
  const requestedModel = model.modelId || "gpt-5";
  const promptStr = extractVercelPrompt(params);
  const ctx = Brenducate.getCurrentContext();
  const runState = ctx?.state ?? Brenducate.getCurrentTenantRunState();
  const effectiveBreaker = pulse._client.policyStore.resolveBreaker(
    ctx?.breaker ?? breaker
  );
  if (ctx) ctx.breaker = effectiveBreaker;

  const decision = pulse._client.policyStore.checkTenant(
    tenantId,
    requestedModel,
    effectiveBreaker.fallbackMap
  );
  if (decision.action === "block") {
    throw new TenantBudgetExceededError({
      reason: decision.reason ?? `Tenant '${tenantId}' exceeded daily cap.`,
      hops: runState?.hops ?? 0,
      costUsd: runState?.costUsd ?? 0,
      tokens: runState?.totalTokens ?? 0,
      tenantId,
    });
  }

  if (runState) {
    if (runState.hops >= effectiveBreaker.maxHops) {
      throw new CircuitBreakerError({
        reason: `Maximum hop limit reached (${runState.hops}/${effectiveBreaker.maxHops})`,
        hops: runState.hops,
        costUsd: runState.costUsd,
        tokens: runState.totalTokens,
        tenantId,
      });
    }
    if (runState.costUsd >= effectiveBreaker.maxCostUsd) {
      throw new CircuitBreakerError({
        reason: `Single-run hard cap reached ($${runState.costUsd.toFixed(4)} / $${effectiveBreaker.maxCostUsd.toFixed(2)})`,
        hops: runState.hops,
        costUsd: runState.costUsd,
        tokens: runState.totalTokens,
        tenantId,
      });
    }
  }

  let targetModelId = requestedModel;
  let shouldStepDown = false;

  if (runState?.degradedModel) {
    targetModelId = runState.degradedModel;
    shouldStepDown = targetModelId.toLowerCase() !== requestedModel.toLowerCase();
  } else if (runState) {
    const stepDown = runState.maybeActivateDegradation(requestedModel, effectiveBreaker);
    if (stepDown) {
      targetModelId = stepDown;
      shouldStepDown = true;
    }
  }

  if (!shouldStepDown && decision.action === "degrade" && decision.targetModel) {
    targetModelId = decision.targetModel;
    shouldStepDown = targetModelId.toLowerCase() !== requestedModel.toLowerCase();
    if (runState && shouldStepDown) {
      runState.degradedModel = targetModelId;
      runState.wasDegraded = true;
      runState.addStep(
        "degrade",
        "Tenant Soft Cap Degradation",
        decision.reason ?? `Stepping down ${requestedModel} -> ${targetModelId}`
      );
    }
  }

  let fallbackTarget: VercelLanguageModelLike | null = null;
  let executedModel = requestedModel;
  let wasDegraded = false;

  if (shouldStepDown) {
    if (options.resolveFallbackModel) {
      fallbackTarget = options.resolveFallbackModel(targetModelId) ?? null;
    } else if (options.fallbackModel) {
      fallbackTarget = options.fallbackModel;
    }
    if (fallbackTarget) {
      executedModel = fallbackTarget.modelId || targetModelId;
      wasDegraded = executedModel.toLowerCase() !== requestedModel.toLowerCase();
    }
  }

  return {
    tenantId,
    requestedModel,
    executedModel,
    wasDegraded,
    fallbackTarget,
    promptStr,
    ctx,
    runState: ctx ? undefined : runState,
    effectiveBreaker,
  };
}

function recordVercelResult(params: {
  pulse: Brenducate;
  agentId: string;
  tenantId: string;
  requestedModel: string;
  executedModel: string;
  wasDegraded: boolean;
  promptStr: string;
  contentPreview: string;
  usageObj: unknown;
  providerMetadata?: Record<string, unknown>;
  latencyMs: number;
  ctx?: TraceContext;
  runState?: ExecutionState;
  effectiveBreaker: CircuitBreaker;
  toolCalls?: ToolCallDescriptor[];
}): void {
  const usage = extractVercelUsage(
    params.usageObj,
    params.providerMetadata,
    params.executedModel
  );
  const cost = calculateCost(params.executedModel, usage);
  const savings = params.wasDegraded
    ? calculateDegradationSavings(params.requestedModel, params.executedModel, usage)
    : 0;

  params.pulse._client.policyStore.recordLocalSpend(params.tenantId, cost);

  const safePrompt = params.pulse.redactText(params.promptStr).slice(0, 500) || "(no prompt captured)";
  const safeContent = params.pulse.redactText(params.contentPreview, "[redacted]").slice(0, 300);
  const stepDetail = !params.pulse.capturePrompts
    ? "[redacted: metadata-only mode]"
    : `Prompt: ${safePrompt.slice(0, 120)}\nResponse: ${safeContent.slice(0, 120)}`;
  const toolCallStr = formatToolCallSignature(
    params.toolCalls ?? [],
    params.pulse.capturePrompts
  );

  if (params.ctx) {
    const { ctx } = params;
    if (!ctx.state.originalModel) ctx.state.originalModel = params.requestedModel;
    ctx.state.executedModel = params.executedModel;
    if (params.wasDegraded) ctx.state.wasDegraded = true;

    ctx.state.recordHop({
      breaker: ctx.breaker,
      inputTokens: usage.inputTokens,
      cachedInputTokens: usage.cachedInputTokens,
      cacheCreationTokens: usage.cacheCreationTokens,
      outputTokens: usage.outputTokens,
      reasoningTokens: usage.reasoningTokens,
      costUsd: cost,
      savedCostUsd: savings,
      toolCallStr,
      stepType: params.wasDegraded ? "degrade" : "tool",
      title: `Vercel AI (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
      content: stepDetail,
      tenantId: params.tenantId,
    });
    ctx.state.maybeActivateDegradation(params.requestedModel, ctx.breaker);
  } else {
    const state = new ExecutionState({
      hops: 1,
      inputTokens: usage.inputTokens,
      cachedInputTokens: usage.cachedInputTokens,
      cacheCreationTokens: usage.cacheCreationTokens,
      outputTokens: usage.outputTokens,
      reasoningTokens: usage.reasoningTokens,
      costUsd: cost,
      savedCostUsd: savings,
      originalModel: params.requestedModel,
      executedModel: params.executedModel,
      wasDegraded: params.wasDegraded,
    });
    state.addStep("thought", "User Prompt", safePrompt);
    state.addStep(
      params.wasDegraded ? "degrade" : "final",
      `Vercel AI Response (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
      safeContent
    );

    if (params.runState) {
      try {
        params.runState.recordHop({
          breaker: params.effectiveBreaker,
          inputTokens: usage.inputTokens,
          cachedInputTokens: usage.cachedInputTokens,
          cacheCreationTokens: usage.cacheCreationTokens,
          outputTokens: usage.outputTokens,
          reasoningTokens: usage.reasoningTokens,
          costUsd: cost,
          savedCostUsd: savings,
          toolCallStr,
          stepType: params.wasDegraded ? "degrade" : "tool",
          title: `Vercel AI (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
          content: stepDetail,
          tenantId: params.tenantId,
        });
        params.runState.maybeActivateDegradation(
          params.requestedModel,
          params.effectiveBreaker
        );
      } catch (err) {
        if (err instanceof CircuitBreakerError) {
          state.addStep("guardrail", "Guardrail Halted Run", err.reason);
          params.pulse._shipTrace({
            agentId: params.agentId,
            tenantId: params.tenantId,
            originalModel: params.requestedModel,
            executedModel: params.executedModel,
            wasDegraded: params.wasDegraded,
            prompt: safePrompt,
            state,
            status: "CIRCUIT_KILLED",
            latencyMs: params.latencyMs,
            guardrailReason: err.reason,
            circuitTripped: true,
          });
          throw err;
        }
      }
    }

    params.pulse._shipTrace({
      agentId: params.agentId,
      tenantId: params.tenantId,
      originalModel: params.requestedModel,
      executedModel: params.executedModel,
      wasDegraded: params.wasDegraded,
      prompt: safePrompt,
      state,
      status: params.wasDegraded ? "DEGRADED" : "COMPLETED",
      latencyMs: params.latencyMs,
      guardrailReason: null,
      circuitTripped: false,
    });
  }
}

function shipBlockedIfStandalone(
  pulse: Brenducate,
  agentId: string,
  err: CircuitBreakerError,
  modelId: string,
  params: Record<string, unknown>
): void {
  if (Brenducate.getCurrentContext()) return;
  const state = new ExecutionState({
    hops: 0,
    originalModel: modelId,
    executedModel: modelId,
  });
  state.addStep("guardrail", "Guardrail Blocked Request", err.reason);
  pulse._shipTrace({
    agentId,
    tenantId: err.tenantId,
    originalModel: modelId,
    executedModel: modelId,
    wasDegraded: false,
    prompt: pulse.redactText(extractVercelPrompt(params)),
    state,
    status:
      err instanceof TenantBudgetExceededError ? "BUDGET_BLOCKED" : "CIRCUIT_KILLED",
    latencyMs: 0,
    guardrailReason: err.reason,
    circuitTripped: true,
  });
}

/**
 * Create a Vercel AI SDK `LanguageModelMiddleware` compatible with `wrapLanguageModel(...)`.
 *
 * Example (Next.js App Router):
 * ```ts
 * import { streamText, wrapLanguageModel } from "ai";
 * import { openai } from "@ai-sdk/openai";
 * import { Brenducate, brenducateMiddleware } from "brenducate";
 *
 * const brenducate = new Brenducate({ apiKey: process.env.BRENDUCATE_API_KEY });
 * const model = wrapLanguageModel({
 *   model: openai("gpt-5"),
 *   middleware: brenducateMiddleware({
 *     client: brenducate,
 *     resolveFallbackModel: (id) => openai(id),
 *   }),
 * });
 * ```
 */
export function brenducateMiddleware(options: BrenducateVercelOptions = {}) {
  const pulse = options.client ?? options.pulse ?? new Brenducate();
  const agentId = options.agentId ?? "vercel-ai-agent";
  const breaker = options.circuitBreaker ?? new CircuitBreaker();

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
      let decision: VercelDecision;
      try {
        decision = evaluateVercelGuardrails(pulse, options, breaker, model, params ?? {});
      } catch (err) {
        if (err instanceof CircuitBreakerError) {
          shipBlockedIfStandalone(pulse, agentId, err, model.modelId, params ?? {});
          throw err;
        }
        return doGenerate();
      }

      const startMs = Date.now();
      const result = decision.fallbackTarget
        ? await decision.fallbackTarget.doGenerate(params)
        : await doGenerate();

      try {
        const textPreview =
          typeof result?.text === "string"
            ? result.text
            : Array.isArray(result?.content)
              ? result.content
                  .map((c: Record<string, unknown>) => String(c?.text ?? ""))
                  .join(" ")
              : "";
        recordVercelResult({
          pulse,
          agentId,
          tenantId: decision.tenantId,
          requestedModel: decision.requestedModel,
          executedModel: decision.executedModel,
          wasDegraded: decision.wasDegraded,
          promptStr: decision.promptStr,
          contentPreview: textPreview,
          usageObj: result?.usage,
          providerMetadata: result?.providerMetadata,
          latencyMs: Math.max(0, Date.now() - startMs),
          ctx: decision.ctx,
          runState: decision.runState,
          effectiveBreaker: decision.effectiveBreaker,
          toolCalls: extractVercelToolCalls(result),
        });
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
      let decision: VercelDecision;
      try {
        decision = evaluateVercelGuardrails(pulse, options, breaker, model, params ?? {});
      } catch (err) {
        if (err instanceof CircuitBreakerError) {
          shipBlockedIfStandalone(pulse, agentId, err, model.modelId, params ?? {});
          throw err;
        }
        return doStream();
      }

      const startMs = Date.now();
      const result = decision.fallbackTarget
        ? await decision.fallbackTarget.doStream(params)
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
          if (chunk && typeof chunk === "object") {
            if (chunk.type === "text-delta") {
              const t = chunk.textDelta ?? chunk.delta;
              if (typeof t === "string" && textChunks.length < 40) {
                textChunks.push(t);
              }
            } else if (chunk.type === "tool-call") {
              const name = String(chunk.toolName ?? chunk.name ?? "").trim();
              const id = String(chunk.toolCallId ?? chunk.id ?? "");
              if (id) seenToolIds.add(id);
              if (name) {
                streamToolCalls.push({
                  name,
                  args: chunk.input !== undefined ? chunk.input : (chunk.args ?? {}),
                });
              }
            } else if (chunk.type === "tool-input-start") {
              const id = String(chunk.id ?? chunk.toolCallId ?? "");
              const name = String(chunk.toolName ?? chunk.name ?? "").trim();
              if (id && name) {
                inputBlocks.set(id, { name, args: "" });
              }
            } else if (chunk.type === "tool-input-delta") {
              const id = String(chunk.id ?? chunk.toolCallId ?? "");
              const blk = inputBlocks.get(id);
              if (blk && typeof chunk.delta === "string") {
                blk.args += chunk.delta;
              }
            } else if (chunk.type === "finish") {
              if (chunk.usage) finalUsage = chunk.usage;
              if (chunk.providerMetadata && typeof chunk.providerMetadata === "object") {
                providerMeta = chunk.providerMetadata as Record<string, unknown>;
              }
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
            recordVercelResult({
              pulse,
              agentId,
              tenantId: decision.tenantId,
              requestedModel: decision.requestedModel,
              executedModel: decision.executedModel,
              wasDegraded: decision.wasDegraded,
              promptStr: decision.promptStr,
              contentPreview: textChunks.join("").slice(0, 300),
              usageObj: finalUsage,
              providerMetadata: providerMeta,
              latencyMs: Math.max(0, Date.now() - startMs),
              ctx: decision.ctx,
              runState: decision.runState,
              effectiveBreaker: decision.effectiveBreaker,
              toolCalls: streamToolCalls,
            });
          } catch (err) {
            if (err instanceof CircuitBreakerError) throw err;
            // Streams must not crash consumer teardown on non-breaker telemetry errors
          }
        },
      });

      return {
        ...result,
        stream: rawStream.pipeThrough(transform),
      };
    },
  };
}

/**
 * Convenience 1-line wrapper around any Vercel AI SDK language model (no `wrapLanguageModel` import required).
 */
export function wrapVercelModel<T extends VercelLanguageModelLike>(
  model: T,
  options: BrenducateVercelOptions = {}
): T {
  const mw = brenducateMiddleware(options);
  return {
    ...model,
    doGenerate: (params: Record<string, unknown>) =>
      mw.wrapGenerate({
        doGenerate: () => model.doGenerate(params),
        params,
        model,
      }),
    doStream: (params: Record<string, unknown>) =>
      mw.wrapStream({
        doStream: () => model.doStream(params),
        params,
        model,
      }),
  };
}
