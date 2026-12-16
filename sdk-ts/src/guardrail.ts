/**
 * Brenducate TypeScript SDK — Canonical Call Guardrail Lifecycle
 *
 * Single source of truth shared across OpenAI, Anthropic, Vercel AI SDK, and
 * `Brenducate.resolveModel()`. Eliminates duplicated pre-call/post-call state
 * machines and guarantees identical guardrail semantics across every provider.
 */

import {
  CircuitBreaker,
  CircuitBreakerError,
  ExecutionState,
  TenantBudgetExceededError,
} from "./circuitBreaker.js";
import type { Brenducate, RunScope } from "./monitor.js";
import {
  calculateCost,
  calculateDegradationSavings,
  TokenUsage,
} from "./pricing.js";
import {
  formatToolCallSignature,
  ToolCallDescriptor,
} from "./toolFingerprint.js";

const WRAPPED_MARKER = Symbol.for("brenducate.wrapped");

export function isAlreadyWrapped(target: unknown): boolean {
  return Boolean(
    target &&
      typeof target === "object" &&
      (target as Record<symbol, unknown>)[WRAPPED_MARKER] === true
  );
}

export function markWrapped(target: unknown): void {
  if (!target || typeof target !== "object") return;
  try {
    Object.defineProperty(target, WRAPPED_MARKER, {
      value: true,
      enumerable: false,
      configurable: false,
    });
  } catch {
    // Frozen or non-extensible client object — skip marker without breaking wrap
  }
}

export function asRecord(val: unknown): Record<string, unknown> | undefined {
  return val && typeof val === "object" ? (val as Record<string, unknown>) : undefined;
}

export function extractTenantHeader(
  params: Record<string, unknown>,
  requestOptions: Record<string, unknown> | undefined,
  activeTenantId: string | undefined,
  defaultTenant?: string
): { tenantId: string; cleanedOptions?: Record<string, unknown> } {
  let cleanedOptions = requestOptions;

  const stripHeader = (
    container: Record<string, unknown> | undefined,
    onStripped: (cleaned: Record<string, unknown>) => void
  ): string | null => {
    if (!container) return null;
    const hdrs = { ...container };
    for (const k of Object.keys(hdrs)) {
      if (k.toLowerCase() === "x-brenducate-tenant") {
        const val = String(hdrs[k] ?? "").trim();
        delete hdrs[k];
        onStripped(hdrs);
        if (val) return val;
      }
    }
    return null;
  };

  const fromReqOpts = stripHeader(asRecord(requestOptions?.headers), (hdrs) => {
    cleanedOptions = { ...requestOptions, headers: hdrs };
  });
  if (fromReqOpts) return { tenantId: fromReqOpts, cleanedOptions };

  const fromExtra = stripHeader(asRecord(params.extra_headers), (hdrs) => {
    params.extra_headers = hdrs;
  });
  if (fromExtra) return { tenantId: fromExtra, cleanedOptions };

  return {
    tenantId: activeTenantId ?? defaultTenant ?? "default",
    cleanedOptions,
  };
}

export function extractMessagesPrompt(messages: unknown): string {
  if (!Array.isArray(messages) || messages.length === 0) return "";
  const last = asRecord(messages[messages.length - 1]);
  const content = last?.content;
  if (Array.isArray(content)) {
    return content
      .map((p) => String(asRecord(p)?.text ?? ""))
      .filter(Boolean)
      .join(" ")
      .slice(0, 500);
  }
  return String(content ?? "").slice(0, 500);
}

export interface PreparedGuardrailCall {
  tenantId: string;
  requestedModel: string;
  executedModel: string;
  wasDegraded: boolean;
  reason: string | null;
  scope?: RunScope;
  effectiveBreaker: CircuitBreaker;
}

/**
 * Evaluate pre-call tenant caps, run-level hop/cost breakers, and sticky Smart Degradation.
 * Single canonical path for all adapters and `Brenducate.resolveModel()`.
 */
export function evaluatePreCallGuardrails(opts: {
  pulse: Brenducate;
  scope?: RunScope;
  tenantId: string;
  requestedModel: string;
  breaker?: CircuitBreaker;
  applyStateMutation?: boolean;
}): PreparedGuardrailCall {
  const { pulse, scope, tenantId, requestedModel } = opts;
  const mutate = opts.applyStateMutation !== false;
  const runState = scope?.state;
  const effectiveBreaker = pulse._client.policyStore.resolveBreaker(
    scope?.traceContext?.breaker ?? opts.breaker
  );
  if (mutate && scope?.traceContext) {
    scope.traceContext.breaker = effectiveBreaker;
  }

  // 1. Synced per-tenant daily cap / manual block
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

  // 2. Active run hard limits (works identically for trace() and withTenant())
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

  // 3. Sticky same-family Smart Degradation
  let executedModel = requestedModel;
  let wasDegraded = false;
  let reason: string | null = null;

  if (runState?.degradedModel) {
    executedModel = runState.degradedModel;
    wasDegraded = executedModel.toLowerCase() !== requestedModel.toLowerCase();
    reason = wasDegraded ? "Run-level sticky Smart Degradation active." : null;
  } else if (runState) {
    const stepDown = runState.maybeActivateDegradation(requestedModel, effectiveBreaker);
    if (stepDown) {
      executedModel = stepDown;
      wasDegraded = true;
      reason = `Run soft cap reached; stepping down ${requestedModel} -> ${stepDown}.`;
    }
  }

  if (!wasDegraded && decision.action === "degrade" && decision.targetModel) {
    executedModel = decision.targetModel;
    wasDegraded = executedModel.toLowerCase() !== requestedModel.toLowerCase();
    reason = decision.reason;
    if (mutate && runState && wasDegraded) {
      runState.degradedModel = executedModel;
      runState.wasDegraded = true;
      runState.addStep(
        "degrade",
        "Tenant Soft Cap Degradation",
        decision.reason ?? `Stepping down ${requestedModel} -> ${executedModel}`
      );
    }
  }

  return {
    tenantId,
    requestedModel,
    executedModel,
    wasDegraded,
    reason,
    scope,
    effectiveBreaker,
  };
}

export function shipBlockedCall(opts: {
  pulse: Brenducate;
  agentId: string;
  scope?: RunScope;
  err: CircuitBreakerError;
  model: string;
  promptStr: string;
}): void {
  if (opts.scope?.aggregateTrace) return;
  const state = new ExecutionState({
    hops: 0,
    originalModel: opts.model,
    executedModel: opts.model,
  });
  state.addStep("guardrail", "Guardrail Blocked Request", opts.err.reason);
  opts.pulse._shipTrace({
    agentId: opts.agentId,
    tenantId: opts.err.tenantId,
    originalModel: opts.model,
    executedModel: opts.model,
    wasDegraded: false,
    prompt: opts.pulse.redactText(opts.promptStr),
    state,
    status:
      opts.err instanceof TenantBudgetExceededError
        ? "BUDGET_BLOCKED"
        : "CIRCUIT_KILLED",
    latencyMs: 0,
    guardrailReason: opts.err.reason,
    circuitTripped: true,
  });
}

/**
 * Record usage, local optimistic spend, run-level hop/loop enforcement, and
 * trace shipping after a provider call finishes (streaming or non-streaming).
 */
export function completeCall(opts: {
  pulse: Brenducate;
  agentId: string;
  providerLabel: string;
  prepared: PreparedGuardrailCall;
  promptStr: string;
  contentPreview: string;
  usage: TokenUsage;
  latencyMs: number;
  toolCalls?: ToolCallDescriptor[];
}): void {
  const { pulse, agentId, providerLabel, prepared, usage } = opts;
  const cost = calculateCost(prepared.executedModel, usage);
  const savings = prepared.wasDegraded
    ? calculateDegradationSavings(prepared.requestedModel, prepared.executedModel, usage)
    : 0;

  pulse._client.policyStore.recordLocalSpend(prepared.tenantId, cost);

  const safePrompt =
    pulse.redactText(opts.promptStr).slice(0, 500) || "(no prompt captured)";
  const safeContent = pulse
    .redactText(opts.contentPreview, "[redacted]")
    .slice(0, 300);
  const stepDetail = !pulse.capturePrompts
    ? "[redacted: metadata-only mode]"
    : `Prompt: ${safePrompt.slice(0, 120)}\nResponse: ${safeContent.slice(0, 120)}`;
  const toolCallStr = formatToolCallSignature(
    opts.toolCalls ?? [],
    pulse.capturePrompts
  );
  const degradedTag = prepared.wasDegraded ? " [Degraded]" : "";
  const hopInput = {
    breaker: prepared.scope?.traceContext?.breaker ?? prepared.effectiveBreaker,
    inputTokens: usage.inputTokens,
    cachedInputTokens: usage.cachedInputTokens,
    cacheCreationTokens: usage.cacheCreationTokens,
    outputTokens: usage.outputTokens,
    reasoningTokens: usage.reasoningTokens,
    costUsd: cost,
    savedCostUsd: savings,
    toolCallStr,
    stepType: prepared.wasDegraded ? "degrade" : "tool",
    title: `${providerLabel} (${prepared.executedModel})${degradedTag}`,
    content: stepDetail,
    tenantId: prepared.tenantId,
  };

  // Unified trace() scope: accumulate onto the parent trace and let trace() ship on exit
  if (prepared.scope?.aggregateTrace) {
    const parentState = prepared.scope.state;
    if (!parentState.originalModel) parentState.originalModel = prepared.requestedModel;
    parentState.executedModel = prepared.executedModel;
    if (prepared.wasDegraded) parentState.wasDegraded = true;

    parentState.recordHop(hopInput);
    parentState.maybeActivateDegradation(prepared.requestedModel, hopInput.breaker);
    return;
  }

  // Standalone or withTenant() scope: build 1-hop trace, enforce scoped breakers, and ship
  const traceState = new ExecutionState({
    hops: 1,
    inputTokens: usage.inputTokens,
    cachedInputTokens: usage.cachedInputTokens,
    cacheCreationTokens: usage.cacheCreationTokens,
    outputTokens: usage.outputTokens,
    reasoningTokens: usage.reasoningTokens,
    costUsd: cost,
    savedCostUsd: savings,
    originalModel: prepared.requestedModel,
    executedModel: prepared.executedModel,
    wasDegraded: prepared.wasDegraded,
  });
  traceState.addStep("thought", "User Prompt", safePrompt);
  traceState.addStep(
    prepared.wasDegraded ? "degrade" : "final",
    `${providerLabel} Response (${prepared.executedModel})${degradedTag}`,
    safeContent
  );

  let trippedReason: string | null = null;
  let breakerErr: CircuitBreakerError | null = null;
  if (prepared.scope) {
    try {
      prepared.scope.state.recordHop(hopInput);
      prepared.scope.state.maybeActivateDegradation(
        prepared.requestedModel,
        prepared.effectiveBreaker
      );
    } catch (err) {
      if (err instanceof CircuitBreakerError) {
        trippedReason = err.reason;
        breakerErr = err;
        traceState.addStep("guardrail", "Guardrail Halted Run", err.reason);
      }
    }
  }

  pulse._shipTrace({
    agentId,
    tenantId: prepared.tenantId,
    originalModel: prepared.requestedModel,
    executedModel: prepared.executedModel,
    wasDegraded: prepared.wasDegraded,
    prompt: safePrompt,
    state: traceState,
    status: trippedReason
      ? "CIRCUIT_KILLED"
      : prepared.wasDegraded
        ? "DEGRADED"
        : "COMPLETED",
    latencyMs: opts.latencyMs,
    guardrailReason: trippedReason,
    circuitTripped: trippedReason !== null,
  });

  if (breakerErr) {
    throw breakerErr;
  }
}
