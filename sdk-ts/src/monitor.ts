/**
 * Brenducate TypeScript SDK — Core Monitor, Tenant Context, & Trace Runner
 *
 * Supports:
 *   - `await sentinel.withTenant("acme_corp", async () => ...)`
 *   - `await sentinel.trace({ agentId: "bot", tenantId: "acme_corp" }, async () => ...)`
 *   - `sentinel.resolveModel("gpt-5", { tenantId: "acme_corp" })`
 *   - `await sentinel.flush()` for Next.js `after()` and Vercel `waitUntil()`
 */

import {
  CircuitBreaker,
  CircuitBreakerError,
  ExecutionState,
  TenantBudgetExceededError,
} from "./circuitBreaker.js";
import { BrenducateClient, FetchLike, IngestTracePayload } from "./client.js";
import { createContextStore } from "./context.js";
import { calculateCost } from "./pricing.js";

export interface TraceContext {
  agentId: string;
  tenantId: string;
  model: string;
  breaker: CircuitBreaker;
  state: ExecutionState;
  pulse: Brenducate;
}

const traceContextStore = createContextStore<TraceContext>();
const tenantIdStore = createContextStore<string>();
const tenantRunStateStore = createContextStore<ExecutionState>();

function readEnv(key: string): string | undefined {
  try {
    const g = globalThis as Record<string, unknown>;
    const proc = g.process as { env?: Record<string, string | undefined> } | undefined;
    return proc?.env?.[key];
  } catch {
    return undefined;
  }
}

export interface BrenducateOptions {
  apiKey?: string;
  baseUrl?: string;
  environment?: string;
  verbose?: boolean;
  enableBackgroundSync?: boolean;
  syncIntervalMs?: number;
  flushIntervalMs?: number;
  /** Set `false` (or `BRENDUCATE_CAPTURE_PROMPTS=false`) for strict metadata-only telemetry. */
  capturePrompts?: boolean;
  fetch?: FetchLike;
}

export interface TraceRunOptions {
  agentId: string;
  model?: string;
  tenantId?: string;
  circuitBreaker?: CircuitBreaker;
  prompt?: string;
}

export interface RecordStepOptions {
  stepType?: string;
  title?: string;
  content?: string;
  toolCallStr?: string;
  inputTokens?: number;
  outputTokens?: number;
  cachedInputTokens?: number;
  cacheCreationTokens?: number;
  reasoningTokens?: number;
  costUsd?: number;
}

export interface ResolvedModelResult {
  action: "allow" | "degrade" | "block";
  model: string;
  wasDegraded: boolean;
  reason: string | null;
}

export class Brenducate {
  public readonly apiKey: string;
  public readonly baseUrl: string;
  public readonly environment: string;
  public readonly verbose: boolean;
  public readonly offline: boolean;
  public capturePrompts: boolean;
  /** @internal */
  public readonly _client: BrenducateClient;

  constructor(options: BrenducateOptions = {}) {
    this.apiKey = (
      options.apiKey ?? readEnv("BRENDUCATE_API_KEY") ?? ""
    ).trim();
    this.offline = !this.apiKey;
    this.baseUrl = (
      options.baseUrl ??
      readEnv("BRENDUCATE_BASE_URL") ??
      "https://www.brenducate.com"
    ).replace(/\/+$/, "");
    this.environment = options.environment ?? "production";
    this.verbose = Boolean(options.verbose);

    if (options.capturePrompts === undefined) {
      const envCap = (readEnv("BRENDUCATE_CAPTURE_PROMPTS") ?? "true").trim().toLowerCase();
      this.capturePrompts = !["0", "false", "no", "off"].includes(envCap);
    } else {
      this.capturePrompts = Boolean(options.capturePrompts);
    }

    this._client = new BrenducateClient({
      apiKey: this.apiKey,
      baseUrl: this.baseUrl,
      enableBackgroundSync: this.offline ? false : options.enableBackgroundSync,
      syncIntervalMs: options.syncIntervalMs,
      flushIntervalMs: options.flushIntervalMs,
      fetch: options.fetch,
    });
  }

  static getCurrentContext(): TraceContext | undefined {
    return traceContextStore.getStore();
  }

  static getCurrentTenantId(): string | undefined {
    const tid = tenantIdStore.getStore();
    if (tid) return tid;
    return traceContextStore.getStore()?.tenantId;
  }

  static getCurrentTenantRunState(): ExecutionState | undefined {
    return tenantRunStateStore.getStore();
  }

  redactText(
    text?: string | null,
    placeholder = "[redacted: metadata-only mode]"
  ): string {
    if (this.capturePrompts) {
      return text ?? "";
    }
    return placeholder;
  }

  /**
   * Bind an end-customer `tenantId` (plus an isolated run-level `ExecutionState` when
   * outside `trace(...)`) for all nested LLM calls inside `fn`.
   */
  withTenant<T>(tenantId: string, fn: () => T): T {
    const runState = new ExecutionState();
    return tenantIdStore.run(tenantId, () =>
      tenantRunStateStore.run(runState, fn)
    );
  }

  /**
   * Wrap a multi-step agent execution with shared run-level Smart Degradation,
   * hop/cost caps, duplicate tool-loop interception, and unified trace shipping.
   */
  async trace<T>(
    options: TraceRunOptions,
    fn: (ctx: TraceContext) => Promise<T> | T
  ): Promise<T> {
    const effectiveTenant =
      options.tenantId ?? Brenducate.getCurrentTenantId() ?? "default";
    const resolvedBreaker = this._client.policyStore.resolveBreaker(
      options.circuitBreaker
    );
    const model = options.model ?? "gpt-5";
    const state = new ExecutionState({
      originalModel: model,
      executedModel: model,
    });
    const ctx: TraceContext = {
      agentId: options.agentId,
      tenantId: effectiveTenant,
      model,
      breaker: resolvedBreaker,
      state,
      pulse: this,
    };

    const startMs = Date.now();
    let status: IngestTracePayload["status"] = "COMPLETED";
    let circuitTripped = false;
    let guardrailReason: string | null = null;

    try {
      const result = await tenantIdStore.run(effectiveTenant, () =>
        traceContextStore.run(ctx, () => fn(ctx))
      );
      status = state.wasDegraded ? "DEGRADED" : "COMPLETED";
      return result;
    } catch (err) {
      if (err instanceof CircuitBreakerError) {
        const lower = (err.reason || "").toLowerCase();
        status =
          err instanceof TenantBudgetExceededError ||
          lower.includes("daily") ||
          lower.includes("blocked")
            ? "BUDGET_BLOCKED"
            : "CIRCUIT_KILLED";
        circuitTripped = true;
        guardrailReason = err.reason;
      } else {
        status = "ERROR";
        guardrailReason = err instanceof Error ? err.message.slice(0, 300) : String(err).slice(0, 300);
      }
      throw err;
    } finally {
      const latencyMs = Math.max(0, Date.now() - startMs);
      this._shipTrace({
        agentId: options.agentId,
        tenantId: effectiveTenant,
        originalModel: state.originalModel ?? model,
        executedModel: state.executedModel ?? state.degradedModel ?? model,
        wasDegraded: state.wasDegraded,
        prompt: this.redactText(options.prompt ?? "Trace execution"),
        state,
        status,
        latencyMs,
        guardrailReason,
        circuitTripped,
      });
    }
  }

  /**
   * Manually record a custom tool or reasoning step inside an active `trace(...)` block.
   * Throws CircuitBreakerError immediately if a loop, hop limit, or hard spend cap trips.
   */
  recordStep(options: RecordStepOptions): void {
    const ctx = Brenducate.getCurrentContext();
    if (!ctx) return;

    const cost =
      options.costUsd !== undefined
        ? options.costUsd
        : calculateCost(ctx.state.executedModel ?? ctx.model, {
            inputTokens: options.inputTokens ?? 0,
            cachedInputTokens: options.cachedInputTokens ?? 0,
            cacheCreationTokens: options.cacheCreationTokens ?? 0,
            outputTokens: options.outputTokens ?? 0,
            reasoningTokens: options.reasoningTokens ?? 0,
          });

    const prevCost = ctx.state.costUsd;
    try {
      ctx.state.recordHop({
        breaker: ctx.breaker,
        inputTokens: options.inputTokens ?? 0,
        cachedInputTokens: options.cachedInputTokens ?? 0,
        cacheCreationTokens: options.cacheCreationTokens ?? 0,
        outputTokens: options.outputTokens ?? 0,
        reasoningTokens: options.reasoningTokens ?? 0,
        costUsd: cost,
        toolCallStr: options.toolCallStr ?? null,
        stepType: options.stepType ?? "tool",
        title: options.title,
        content: options.content,
        tenantId: ctx.tenantId,
      });
    } finally {
      const delta = ctx.state.costUsd - prevCost;
      if (delta > 0) {
        this._client.policyStore.recordLocalSpend(ctx.tenantId, delta);
      }
    }
  }

  /**
   * Sub-millisecond pre-call helper for dynamic model selection (great with Vercel AI SDK).
   * Throws `TenantBudgetExceededError` if the tenant is blocked or over daily hard cap.
   */
  resolveModel(
    requestedModel: string,
    options: { tenantId?: string; circuitBreaker?: CircuitBreaker } = {}
  ): ResolvedModelResult {
    const tenantId =
      options.tenantId ?? Brenducate.getCurrentTenantId() ?? "default";
    const ctx = Brenducate.getCurrentContext();
    const runState = ctx?.state ?? Brenducate.getCurrentTenantRunState();
    const effectiveBreaker = this._client.policyStore.resolveBreaker(
      ctx?.breaker ?? options.circuitBreaker
    );

    const decision = this._client.policyStore.checkTenant(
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

    if (runState?.degradedModel) {
      return {
        action: "degrade",
        model: runState.degradedModel,
        wasDegraded:
          runState.degradedModel.toLowerCase() !== requestedModel.toLowerCase(),
        reason: "Run-level sticky Smart Degradation active.",
      };
    }

    if (runState) {
      const stepDown = runState.maybeActivateDegradation(
        requestedModel,
        effectiveBreaker
      );
      if (stepDown) {
        return {
          action: "degrade",
          model: stepDown,
          wasDegraded: true,
          reason: `Run soft cap reached; stepping down ${requestedModel} -> ${stepDown}.`,
        };
      }
    }

    if (decision.action === "degrade") {
      return {
        action: "degrade",
        model: decision.targetModel,
        wasDegraded:
          decision.targetModel.toLowerCase() !== requestedModel.toLowerCase(),
        reason: decision.reason,
      };
    }

    return {
      action: "allow",
      model: requestedModel,
      wasDegraded: false,
      reason: null,
    };
  }

  async syncPoliciesNow(timeoutMs = 2_000): Promise<boolean> {
    return this._client.syncPoliciesNow(timeoutMs);
  }

  /**
   * Flush all queued traces. Use inside Next.js `after(() => sentinel.flush())`
   * or Vercel `waitUntil(sentinel.flush())`.
   */
  async flush(timeoutMs = 3_000): Promise<number> {
    return this._client.flush(timeoutMs);
  }

  async close(): Promise<void> {
    await this._client.flush(2_000);
    this._client.stop();
  }

  /** @internal */
  _shipTrace(params: {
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
  }): void {
    const payload: IngestTracePayload = {
      tenant_id: params.tenantId,
      agent_id: params.agentId,
      original_model: params.originalModel,
      executed_model: params.executedModel,
      was_degraded: params.wasDegraded,
      prompt: (params.prompt || "(no prompt captured)").slice(0, 500),
      status: params.status,
      input_tokens: params.state.inputTokens,
      cached_input_tokens: params.state.cachedInputTokens,
      cache_creation_tokens: params.state.cacheCreationTokens,
      output_tokens: params.state.outputTokens,
      reasoning_tokens: params.state.reasoningTokens,
      cost_usd: Number(params.state.costUsd.toFixed(6)),
      estimated_savings_usd: Number(params.state.savedCostUsd.toFixed(6)),
      latency_ms: params.latencyMs,
      hops: Math.max(1, params.state.hops),
      circuit_tripped: params.circuitTripped,
      guardrail_reason: params.guardrailReason,
      steps: params.state.steps,
      environment: this.environment,
    };

    if (this.verbose) {
      console.log(
        `[Brenducate] tenant='${params.tenantId}' | agent='${params.agentId}' | ` +
          `model=${params.executedModel} | cost=$${payload.cost_usd.toFixed(4)} | ` +
          `saved=$${payload.estimated_savings_usd.toFixed(4)} | status=${params.status}`
      );
    }

    this._client.sendTrace(payload);
  }
}
