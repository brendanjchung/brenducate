/**
 * Brenducate TypeScript SDK — Deep Call-Guardrail Execution Module
 *
 * Single in-process owner of the guarded LLM call lifecycle across OpenAI,
 * Anthropic, Vercel AI SDK, and `Brenducate.resolveModel()`:
 *   - Tenant header extraction & run-scope binding
 *   - Pre-call tenant/run cap evaluation & two-phase Smart Degradation commit
 *   - Canonical, privacy-safe tool-call fingerprinting (<1ms loop detection)
 *   - Blocked-call telemetry shipping & fail-open orchestration
 *   - Idempotent AsyncIterable & Web TransformStream finalization
 *   - Post-call usage, optimistic spend, and run-state recording
 *
 * Zero imports from `./monitor.js` (strict one-way dependency DAG).
 */

import {
  CircuitBreaker,
  CircuitBreakerError,
  DegradationPlan,
  ExecutionState,
  TenantBudgetExceededError,
} from "./circuitBreaker.js";
import type { IngestTracePayload, PolicyStore } from "./client.js";
import {
  calculateCost,
  calculateDegradationSavings,
  TokenUsage,
} from "./pricing.js";

// ---------------------------------------------------------------------------
// Internal Host & Scope Seams (keeps guardrail.ts acyclic from monitor.ts)
// ---------------------------------------------------------------------------

export interface GuardrailTraceContext {
  agentId: string;
  tenantId: string;
  model: string;
  breaker: CircuitBreaker;
  state: ExecutionState;
}

export interface GuardrailRunScope {
  tenantId: string;
  state: ExecutionState;
  aggregateTrace: boolean;
  traceContext?: GuardrailTraceContext;
}

export interface ShipTraceInput {
  agentId: string;
  tenantId: string;
  originalModel: string;
  executedModel: string;
  wasDegraded: boolean;
  prompt: string;
  state: ExecutionState;
  status: IngestTracePayload["status"];
  latencyMs: number;
  guardrailReason: string | null;
  circuitTripped: boolean;
}

export interface GuardrailHost {
  getPolicyStore(): PolicyStore;
  getCurrentScope(): GuardrailRunScope | undefined;
  isCapturingPrompts(): boolean;
  redactText(text?: string | null, placeholder?: string): string;
  shipTrace(params: ShipTraceInput): void;
}

export interface CallGuardrailConfig {
  agentId: string;
  providerLabel: string;
  defaultTenant?: string;
  breaker: CircuitBreaker;
}

export interface ToolCallDescriptor {
  name: string;
  args: unknown;
}

export interface CompletedCallData {
  usage: TokenUsage;
  contentPreview: string;
  toolCalls?: ToolCallDescriptor[];
}

export interface StreamInspector<TChunk = Record<string, unknown>> {
  inspectChunk(chunk: TChunk): void;
  finish(): CompletedCallData;
}

export interface ResolvedDegradation<TState = unknown> {
  executedModel: string;
  state?: TState;
}

export interface GuardedCallContext<TDegradeState = unknown> {
  callParams: Record<string, unknown>;
  cleanedOptions?: Record<string, unknown>;
  requestedModel: string;
  executedModel: string;
  wasDegraded: boolean;
  degradeState?: TDegradeState;
}

export interface GuardedAsyncCallSpec<TResult, TDegradeState = unknown> {
  rawParams?: Record<string, unknown>;
  requestOptions?: Record<string, unknown>;
  defaultModel: string;
  extractPrompt(params: Record<string, unknown>): string;
  /**
   * Optional two-phase confirmation hook for adapters that cannot rewrite
   * `params.model` directly (e.g. Vercel AI SDK). Return `null` to decline
   * degradation without mutating ExecutionState.
   */
  resolveDegradedModel?: (
    targetModel: string,
    requestedModel: string
  ) => ResolvedDegradation<TDegradeState> | null;
  prepareRequest?: (ctx: GuardedCallContext<TDegradeState>) => void;
  invoke(ctx: GuardedCallContext<TDegradeState>): Promise<TResult>;
  invokeRaw(): Promise<TResult>;
  handleResponse(
    response: TResult,
    ctx: GuardedCallContext<TDegradeState>,
    complete: (data: CompletedCallData) => void
  ): TResult;
}

export interface GuardedSyncCallSpec<TResult, TDegradeState = unknown> {
  rawParams?: Record<string, unknown>;
  requestOptions?: Record<string, unknown>;
  defaultModel: string;
  extractPrompt(params: Record<string, unknown>): string;
  resolveDegradedModel?: (
    targetModel: string,
    requestedModel: string
  ) => ResolvedDegradation<TDegradeState> | null;
  prepareRequest?: (ctx: GuardedCallContext<TDegradeState>) => void;
  invoke(ctx: GuardedCallContext<TDegradeState>): TResult;
  invokeRaw(): TResult;
  handleResponse(
    response: TResult,
    ctx: GuardedCallContext<TDegradeState>,
    complete: (data: CompletedCallData) => void
  ): TResult;
}

export interface ModelResolution {
  action: "allow" | "degrade" | "block";
  model: string;
  wasDegraded: boolean;
  reason: string | null;
}

interface PreparedExecution {
  tenantId: string;
  requestedModel: string;
  executedModel: string;
  wasDegraded: boolean;
  reason: string | null;
  scope?: GuardrailRunScope;
  effectiveBreaker: CircuitBreaker;
}

// ---------------------------------------------------------------------------
// Idempotency Marker & Tiny Record Helpers
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Absorbed Tool-Call Fingerprinting (private to CallGuardrail)
// ---------------------------------------------------------------------------

function canonicalValue(val: unknown): unknown {
  if (val === null || val === undefined) return val;
  if (Array.isArray(val)) return val.map(canonicalValue);
  if (typeof val === "object") {
    const obj = val as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(obj).sort()) {
      const v = obj[key];
      if (v !== undefined) {
        sorted[key] = canonicalValue(v);
      }
    }
    return sorted;
  }
  return val;
}

function canonicalizeArgs(rawArgs: unknown): string {
  if (rawArgs === undefined || rawArgs === null) return "";
  if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    if (!trimmed) return "";
    try {
      const parsed = JSON.parse(trimmed);
      return JSON.stringify(canonicalValue(parsed));
    } catch {
      return trimmed;
    }
  }
  try {
    return JSON.stringify(canonicalValue(rawArgs));
  } catch {
    return String(rawArgs);
  }
}

function hashStringHex(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const code = input.charCodeAt(i);
    h1 ^= code & 0xff;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= (code ^ (i & 0xff)) & 0xff;
    h2 = Math.imul(h2, 0x85ebca6b);
    if (code > 0xff) {
      h1 ^= (code >>> 8) & 0xff;
      h1 = Math.imul(h1, 0x01000193);
      h2 ^= (code >>> 8) & 0xff;
      h2 = Math.imul(h2, 0x85ebca6b);
    }
  }
  return (h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0");
}

function formatToolCallSignature(
  calls: ToolCallDescriptor[],
  capturePrompts: boolean
): string | null {
  if (!calls || calls.length === 0) return null;

  const parts: string[] = [];
  for (const call of calls) {
    const name = String(call?.name ?? "").trim();
    if (!name) continue;
    const canonArgs = canonicalizeArgs(call.args);
    const argHash = hashStringHex(canonArgs);
    if (!capturePrompts) {
      parts.push(`${name}#${argHash}`);
    } else {
      const full = `${name}(${canonArgs})`;
      if (full.length <= 200) {
        parts.push(full);
      } else {
        parts.push(`${name}(${canonArgs.slice(0, 140)}...#${argHash})`);
      }
    }
  }

  return parts.length > 0 ? parts.join("; ") : null;
}

function stripTenantHeader(
  params: Record<string, unknown>,
  requestOptions: Record<string, unknown> | undefined,
  activeTenantId: string | undefined,
  defaultTenant?: string
): { tenantId: string; cleanedOptions?: Record<string, unknown> } {
  let cleanedOptions = requestOptions;

  const stripFrom = (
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

  const fromReqOpts = stripFrom(asRecord(requestOptions?.headers), (hdrs) => {
    cleanedOptions = { ...requestOptions, headers: hdrs };
  });
  if (fromReqOpts) return { tenantId: fromReqOpts, cleanedOptions };

  const fromExtra = stripFrom(asRecord(params.extra_headers), (hdrs) => {
    params.extra_headers = hdrs;
  });
  if (fromExtra) return { tenantId: fromExtra, cleanedOptions };

  return {
    tenantId: activeTenantId ?? defaultTenant ?? "default",
    cleanedOptions,
  };
}

// ---------------------------------------------------------------------------
// Deep CallGuardrail Module
// ---------------------------------------------------------------------------

export class CallGuardrail {
  private readonly host: GuardrailHost;
  private readonly agentId: string;
  private readonly providerLabel: string;
  private readonly defaultTenant?: string;
  private readonly breaker: CircuitBreaker;

  constructor(host: GuardrailHost, config: CallGuardrailConfig) {
    this.host = host;
    this.agentId = config.agentId;
    this.providerLabel = config.providerLabel;
    this.defaultTenant = config.defaultTenant;
    this.breaker = config.breaker;
  }

  /**
   * Sub-millisecond pre-call model resolver used by `Brenducate.resolveModel()`.
   */
  resolveModel(
    requestedModel: string,
    opts: { tenantId?: string; circuitBreaker?: CircuitBreaker } = {}
  ): ModelResolution {
    const scope = this.host.getCurrentScope();
    const tenantId = opts.tenantId ?? scope?.tenantId ?? this.defaultTenant ?? "default";
    const { prepared } = this.prepareExecution({
      scope,
      tenantId,
      requestedModel,
      breakerOverride: opts.circuitBreaker,
    });
    return {
      action: prepared.wasDegraded ? "degrade" : "allow",
      model: prepared.executedModel,
      wasDegraded: prepared.wasDegraded,
      reason: prepared.reason,
    };
  }

  /**
   * Canonical fail-open async call execution lifecycle shared by OpenAI,
   * Anthropic (`messages.create`), and Vercel AI SDK (`wrapGenerate` / `wrapStream`).
   */
  async executeAsync<TResult, TDegradeState = unknown>(
    spec: GuardedAsyncCallSpec<TResult, TDegradeState>
  ): Promise<TResult> {
    const setup = this.prepareCallOrFailOpen(spec);
    if (!setup) {
      return spec.invokeRaw();
    }

    const startMs = Date.now();
    const response = await spec.invoke(setup.ctx);
    const completeOnce = this.makeIdempotentCompleter(setup.prepared, setup.promptStr, startMs);

    try {
      return spec.handleResponse(response, setup.ctx, completeOnce);
    } catch (err) {
      if (err instanceof CircuitBreakerError) throw err;
      return response;
    }
  }

  /**
   * Canonical fail-open sync call execution lifecycle (e.g. `anthropic.messages.stream`).
   */
  executeSync<TResult, TDegradeState = unknown>(
    spec: GuardedSyncCallSpec<TResult, TDegradeState>
  ): TResult {
    const setup = this.prepareCallOrFailOpen(spec);
    if (!setup) {
      return spec.invokeRaw();
    }

    const startMs = Date.now();
    const response = spec.invoke(setup.ctx);
    const completeOnce = this.makeIdempotentCompleter(setup.prepared, setup.promptStr, startMs);

    try {
      return spec.handleResponse(response, setup.ctx, completeOnce);
    } catch (err) {
      if (err instanceof CircuitBreakerError) throw err;
      return response;
    }
  }

  /**
   * Wrap an `AsyncIterable` stream with idempotent finalization across
   * normal completion, early `return()`, and mid-stream `throw()`.
   */
  wrapAsyncIterable<TChunk = unknown>(
    rawStream: AsyncIterable<TChunk>,
    inspector: StreamInspector<Record<string, unknown>>,
    complete: (data: CompletedCallData) => void
  ): AsyncIterable<TChunk> {
    let finalized = false;
    const finalize = () => {
      if (finalized) return;
      finalized = true;
      let data: CompletedCallData;
      try {
        data = inspector.finish();
      } catch {
        return;
      }
      complete(data);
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
            const obj = asRecord(res.value);
            if (obj) {
              try {
                inspector.inspectChunk(obj);
              } catch {
                // Never break user stream consumption on chunk inspection error
              }
            }
            return res;
          },
          async return(val?: unknown) {
            finalize();
            return inner.return ? inner.return(val) : { value: val as TChunk, done: true };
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
   * Wrap a Web `ReadableStream` (Vercel AI SDK) with a pass-through `TransformStream`
   * that inspects chunks and finalizes guardrails on stream flush.
   */
  wrapReadableStream<TChunk = Record<string, unknown>>(
    rawStream: ReadableStream<TChunk>,
    inspector: StreamInspector<Record<string, unknown>>,
    complete: (data: CompletedCallData) => void
  ): ReadableStream<TChunk> {
    let finalized = false;
    const finalize = () => {
      if (finalized) return;
      finalized = true;
      let data: CompletedCallData;
      try {
        data = inspector.finish();
      } catch {
        return;
      }
      complete(data);
    };

    const transform = new TransformStream<TChunk, TChunk>({
      transform(chunk, controller) {
        const obj = asRecord(chunk);
        if (obj) {
          try {
            inspector.inspectChunk(obj);
          } catch {
            // Fail-open on chunk inspection error
          }
        }
        controller.enqueue(chunk);
      },
      flush() {
        finalize();
      },
    });

    return rawStream.pipeThrough(transform);
  }

  // -------------------------------------------------------------------------
  // Internal Guardrail State Machine
  // -------------------------------------------------------------------------

  private prepareCallOrFailOpen<TDegradeState>(spec: {
    rawParams?: Record<string, unknown>;
    requestOptions?: Record<string, unknown>;
    defaultModel: string;
    extractPrompt(params: Record<string, unknown>): string;
    resolveDegradedModel?: (
      targetModel: string,
      requestedModel: string
    ) => ResolvedDegradation<TDegradeState> | null;
    prepareRequest?: (ctx: GuardedCallContext<TDegradeState>) => void;
  }): {
    ctx: GuardedCallContext<TDegradeState>;
    prepared: PreparedExecution;
    promptStr: string;
  } | null {
    const callParams: Record<string, unknown> = { ...(spec.rawParams ?? {}) };
    const scope = this.host.getCurrentScope();
    const promptStr = spec.extractPrompt(callParams);
    const requestedModel = String(callParams.model ?? spec.defaultModel);

    try {
      const { tenantId, cleanedOptions } = stripTenantHeader(
        callParams,
        spec.requestOptions,
        scope?.tenantId,
        this.defaultTenant
      );
      const { prepared, degradeState } = this.prepareExecution({
        scope,
        tenantId,
        requestedModel,
        resolveDegradedModel: spec.resolveDegradedModel,
      });

      const ctx: GuardedCallContext<TDegradeState> = {
        callParams,
        cleanedOptions,
        requestedModel,
        executedModel: prepared.executedModel,
        wasDegraded: prepared.wasDegraded,
        degradeState,
      };
      spec.prepareRequest?.(ctx);
      return { ctx, prepared, promptStr };
    } catch (err) {
      if (err instanceof CircuitBreakerError) {
        this.shipBlockedCall(scope, err, requestedModel, promptStr);
        throw err;
      }
      return null;
    }
  }

  private prepareExecution<TDegradeState = unknown>(opts: {
    scope?: GuardrailRunScope;
    tenantId: string;
    requestedModel: string;
    breakerOverride?: CircuitBreaker;
    resolveDegradedModel?: (
      targetModel: string,
      requestedModel: string
    ) => ResolvedDegradation<TDegradeState> | null;
  }): { prepared: PreparedExecution; degradeState?: TDegradeState } {
    const { scope, tenantId, requestedModel } = opts;
    const runState = scope?.state;
    const policyStore = this.host.getPolicyStore();
    const effectiveBreaker = policyStore.resolveBreaker(
      scope?.traceContext?.breaker ?? opts.breakerOverride ?? this.breaker
    );
    if (scope?.traceContext) {
      scope.traceContext.breaker = effectiveBreaker;
    }

    // 1. Synced per-tenant daily cap / manual block
    const decision = policyStore.checkTenant(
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
      runState.assertCanContinue(effectiveBreaker, tenantId);
    }

    // 3. Two-phase Smart Degradation: plan first, commit ONLY when adapter confirms switch
    const plan: DegradationPlan | null = runState
      ? runState.planDegradation(requestedModel, effectiveBreaker, decision)
      : decision.action === "degrade" &&
          decision.targetModel &&
          decision.targetModel.toLowerCase() !== requestedModel.toLowerCase()
        ? {
            targetModel: decision.targetModel,
            source: "tenant_soft_cap",
            reason:
              decision.reason ??
              `Stepping down ${requestedModel} -> ${decision.targetModel}`,
          }
        : null;

    let executedModel = requestedModel;
    let wasDegraded = false;
    let reason: string | null = null;
    let degradeState: TDegradeState | undefined = undefined;

    if (plan) {
      const confirmed = opts.resolveDegradedModel
        ? opts.resolveDegradedModel(plan.targetModel, requestedModel)
        : { executedModel: plan.targetModel };

      if (
        confirmed &&
        confirmed.executedModel &&
        confirmed.executedModel.toLowerCase() !== requestedModel.toLowerCase()
      ) {
        executedModel = confirmed.executedModel;
        wasDegraded = true;
        reason = plan.reason;
        degradeState = confirmed.state;
        if (runState) {
          runState.commitDegradation(requestedModel, executedModel, plan);
        }
      }
    }

    return {
      prepared: {
        tenantId,
        requestedModel,
        executedModel,
        wasDegraded,
        reason,
        scope,
        effectiveBreaker,
      },
      degradeState,
    };
  }

  private makeIdempotentCompleter(
    prepared: PreparedExecution,
    promptStr: string,
    startMs: number
  ): (data: CompletedCallData) => void {
    let completed = false;
    return (data: CompletedCallData) => {
      if (completed) return;
      completed = true;
      try {
        this.completeCall(
          prepared,
          promptStr,
          data,
          Math.max(0, Date.now() - startMs)
        );
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
      }
    };
  }

  private shipBlockedCall(
    scope: GuardrailRunScope | undefined,
    err: CircuitBreakerError,
    model: string,
    promptStr: string
  ): void {
    if (scope?.aggregateTrace) return;
    const state = new ExecutionState({
      hops: 0,
      originalModel: model,
      executedModel: model,
    });
    state.addStep("guardrail", "Guardrail Blocked Request", err.reason);
    this.host.shipTrace({
      agentId: this.agentId,
      tenantId: err.tenantId,
      originalModel: model,
      executedModel: model,
      wasDegraded: false,
      prompt: this.host.redactText(promptStr),
      state,
      status:
        err instanceof TenantBudgetExceededError
          ? "BUDGET_BLOCKED"
          : "CIRCUIT_KILLED",
      latencyMs: 0,
      guardrailReason: err.reason,
      circuitTripped: true,
    });
  }

  private completeCall(
    prepared: PreparedExecution,
    promptStr: string,
    data: CompletedCallData,
    latencyMs: number
  ): void {
    const { usage } = data;
    const capturePrompts = this.host.isCapturingPrompts();
    const cost = calculateCost(prepared.executedModel, usage);
    const savings = prepared.wasDegraded
      ? calculateDegradationSavings(prepared.requestedModel, prepared.executedModel, usage)
      : 0;

    this.host.getPolicyStore().recordLocalSpend(prepared.tenantId, cost);

    const safePrompt =
      this.host.redactText(promptStr).slice(0, 500) || "(no prompt captured)";
    const safeContent = this.host
      .redactText(data.contentPreview, "[redacted]")
      .slice(0, 300);
    const stepDetail = !capturePrompts
      ? "[redacted: metadata-only mode]"
      : `Prompt: ${safePrompt.slice(0, 120)}\nResponse: ${safeContent.slice(0, 120)}`;
    const toolCallStr = formatToolCallSignature(
      data.toolCalls ?? [],
      capturePrompts
    );
    const degradedTag = prepared.wasDegraded ? " [Degraded]" : "";
    const activeBreaker =
      prepared.scope?.traceContext?.breaker ?? prepared.effectiveBreaker;

    const hopInput = {
      breaker: activeBreaker,
      inputTokens: usage.inputTokens,
      cachedInputTokens: usage.cachedInputTokens,
      cacheCreationTokens: usage.cacheCreationTokens,
      outputTokens: usage.outputTokens,
      reasoningTokens: usage.reasoningTokens,
      costUsd: cost,
      savedCostUsd: savings,
      toolCallStr,
      stepType: prepared.wasDegraded ? "degrade" : "tool",
      title: `${this.providerLabel} (${prepared.executedModel})${degradedTag}`,
      content: stepDetail,
      tenantId: prepared.tenantId,
    };

    // Unified trace() scope: accumulate onto parent trace and let trace() ship on exit
    if (prepared.scope?.aggregateTrace) {
      const parentState = prepared.scope.state;
      parentState.recordModelLineage(
        prepared.requestedModel,
        prepared.executedModel,
        prepared.wasDegraded
      );
      parentState.recordHop(hopInput);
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
      `${this.providerLabel} Response (${prepared.executedModel})${degradedTag}`,
      safeContent
    );

    let trippedReason: string | null = null;
    let breakerErr: CircuitBreakerError | null = null;
    if (prepared.scope) {
      try {
        prepared.scope.state.recordHop(hopInput);
      } catch (err) {
        if (err instanceof CircuitBreakerError) {
          trippedReason = err.reason;
          breakerErr = err;
          traceState.addStep("guardrail", "Guardrail Halted Run", err.reason);
        }
      }
    }

    this.host.shipTrace({
      agentId: this.agentId,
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
      latencyMs,
      guardrailReason: trippedReason,
      circuitTripped: trippedReason !== null,
    });

    if (breakerErr) {
      throw breakerErr;
    }
  }
}
