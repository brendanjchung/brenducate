/**
 * Brenducate TypeScript SDK — In-Process Circuit Breaker & Smart Degradation State
 *
 * Runs strictly in memory (<1ms) with zero network latency on the critical path.
 * Throws CircuitBreakerError (or TenantBudgetExceededError) immediately if a
 * hard limit or infinite tool loop threshold is breached.
 */

import { calculateCost, resolveStepDownModel, TokenUsage } from "./pricing.js";

export interface TraceStepPayload {
  step_index: number;
  step_type: string;
  title: string;
  content: string;
  tool_call: string | null;
}

export class CircuitBreakerError extends Error {
  public readonly reason: string;
  public readonly hops: number;
  public readonly costUsd: number;
  public readonly tokens: number;
  public readonly tenantId: string;

  constructor(opts: {
    reason: string;
    hops?: number;
    costUsd?: number;
    tokens?: number;
    tenantId?: string;
  }) {
    const tenantId = opts.tenantId ?? "default";
    super(`[Brenducate] Guardrail tripped (tenant=${tenantId}): ${opts.reason}`);
    this.name = "CircuitBreakerError";
    this.reason = opts.reason;
    this.hops = opts.hops ?? 0;
    this.costUsd = opts.costUsd ?? 0;
    this.tokens = opts.tokens ?? 0;
    this.tenantId = tenantId;
  }
}

export class TenantBudgetExceededError extends CircuitBreakerError {
  constructor(opts: {
    reason: string;
    hops?: number;
    costUsd?: number;
    tokens?: number;
    tenantId?: string;
  }) {
    super(opts);
    this.name = "TenantBudgetExceededError";
  }
}

// Parity aliases matching the Python SDK exception names
export const CircuitBreakerException = CircuitBreakerError;
export const TenantBudgetExceeded = TenantBudgetExceededError;

export interface CircuitBreakerOptions {
  maxHops?: number;
  maxCostUsd?: number;
  degradeAfterCostUsd?: number | null;
  killOnInfiniteLoop?: boolean;
  maxDuplicateCalls?: number;
  fallbackMap?: Record<string, string> | null;
}

export class CircuitBreaker {
  public readonly maxHops: number;
  public readonly maxCostUsd: number;
  public readonly degradeAfterCostUsd: number | null;
  public readonly killOnInfiniteLoop: boolean;
  public readonly maxDuplicateCalls: number;
  public readonly fallbackMap: Record<string, string> | null;
  /** @internal Tracks explicitly passed fields so unset fields adopt synced dashboard policies */
  public readonly _explicit: Set<string>;

  constructor(options: CircuitBreakerOptions = {}) {
    this._explicit = new Set<string>();

    if (options.maxHops !== undefined) {
      this.maxHops = Math.trunc(options.maxHops);
      this._explicit.add("maxHops");
    } else {
      this.maxHops = 12;
    }

    if (options.maxCostUsd !== undefined) {
      this.maxCostUsd = Number(options.maxCostUsd);
      this._explicit.add("maxCostUsd");
    } else {
      this.maxCostUsd = 1.5;
    }

    if (options.degradeAfterCostUsd !== undefined) {
      this.degradeAfterCostUsd =
        options.degradeAfterCostUsd === null ? null : Number(options.degradeAfterCostUsd);
      this._explicit.add("degradeAfterCostUsd");
    } else {
      this.degradeAfterCostUsd = 0.25;
    }

    if (options.killOnInfiniteLoop !== undefined) {
      this.killOnInfiniteLoop = Boolean(options.killOnInfiniteLoop);
      this._explicit.add("killOnInfiniteLoop");
    } else {
      this.killOnInfiniteLoop = true;
    }

    if (options.maxDuplicateCalls !== undefined) {
      this.maxDuplicateCalls = Math.trunc(options.maxDuplicateCalls);
      this._explicit.add("maxDuplicateCalls");
    } else {
      this.maxDuplicateCalls = 2;
    }

    if (options.fallbackMap !== undefined) {
      this.fallbackMap = options.fallbackMap ? { ...options.fallbackMap } : null;
      this._explicit.add("fallbackMap");
    } else {
      this.fallbackMap = null;
    }
  }
}

export interface DegradationPlan {
  targetModel: string;
  source: "sticky" | "run_soft_cap" | "tenant_soft_cap";
  reason: string;
}

export interface RecordHopInput {
  breaker: CircuitBreaker;
  inputTokens?: number;
  cachedInputTokens?: number;
  cacheCreationTokens?: number;
  outputTokens?: number;
  reasoningTokens?: number;
  costUsd?: number;
  savedCostUsd?: number;
  toolCallStr?: string | null;
  stepType?: string;
  title?: string;
  content?: string;
  modelForCost?: string;
  tenantId?: string;
}

export class ExecutionState {
  public hops = 0;
  public inputTokens = 0;
  public cachedInputTokens = 0;
  public cacheCreationTokens = 0;
  public outputTokens = 0;
  public reasoningTokens = 0;
  public costUsd = 0;
  public savedCostUsd = 0;
  public originalModel: string | null = null;
  public executedModel: string | null = null;
  public degradedModel: string | null = null; // Sticky same-family fallback for this run
  public wasDegraded = false;
  public steps: TraceStepPayload[] = [];
  private readonly toolCallHistory: string[] = [];

  constructor(initial?: Partial<Pick<
    ExecutionState,
    | "hops"
    | "inputTokens"
    | "cachedInputTokens"
    | "cacheCreationTokens"
    | "outputTokens"
    | "reasoningTokens"
    | "costUsd"
    | "savedCostUsd"
    | "originalModel"
    | "executedModel"
    | "degradedModel"
    | "wasDegraded"
  >>) {
    if (initial) {
      Object.assign(this, initial);
    }
  }

  get totalTokens(): number {
    return (
      this.inputTokens +
      this.cachedInputTokens +
      this.cacheCreationTokens +
      this.outputTokens
    );
  }

  addStep(
    stepType: string,
    title: string,
    content: string,
    toolCall: string | null = null
  ): void {
    this.steps.push({
      step_index: this.steps.length + 1,
      step_type: stepType,
      title,
      content,
      tool_call: toolCall,
    });
  }

  /**
   * Enforce pre-call per-run hard limits before dispatching an LLM request.
   */
  assertCanContinue(breaker: CircuitBreaker, tenantId = "default"): void {
    if (this.hops >= breaker.maxHops) {
      throw new CircuitBreakerError({
        reason: `Maximum hop limit reached (${this.hops}/${breaker.maxHops})`,
        hops: this.hops,
        costUsd: this.costUsd,
        tokens: this.totalTokens,
        tenantId,
      });
    }
    if (this.costUsd >= breaker.maxCostUsd) {
      throw new CircuitBreakerError({
        reason: `Single-run hard cap reached ($${this.costUsd.toFixed(4)} / $${breaker.maxCostUsd.toFixed(2)})`,
        hops: this.hops,
        costUsd: this.costUsd,
        tokens: this.totalTokens,
        tenantId,
      });
    }
  }

  /**
   * Pure read-only degradation planner. Returns the target model and source
   * without mutating ExecutionState until the adapter confirms the switch.
   */
  planDegradation(
    requestedModel: string,
    breaker: CircuitBreaker,
    tenantDecision?: { action: string; targetModel?: string | null; reason?: string | null }
  ): DegradationPlan | null {
    const reqLower = requestedModel.toLowerCase();

    if (this.degradedModel) {
      if (this.degradedModel.toLowerCase() !== reqLower) {
        return {
          targetModel: this.degradedModel,
          source: "sticky",
          reason: "Run-level sticky Smart Degradation active.",
        };
      }
      return null;
    }

    if (
      breaker.degradeAfterCostUsd !== null &&
      this.costUsd >= breaker.degradeAfterCostUsd
    ) {
      const fallback = resolveStepDownModel(requestedModel, breaker.fallbackMap);
      if (fallback && fallback.toLowerCase() !== reqLower) {
        return {
          targetModel: fallback,
          source: "run_soft_cap",
          reason: `Run cost $${this.costUsd.toFixed(4)} reached soft cap $${breaker.degradeAfterCostUsd.toFixed(2)}. Stepping down ${requestedModel} -> ${fallback} for remaining turns.`,
        };
      }
    }

    if (tenantDecision?.action === "degrade" && tenantDecision.targetModel) {
      if (tenantDecision.targetModel.toLowerCase() !== reqLower) {
        return {
          targetModel: tenantDecision.targetModel,
          source: "tenant_soft_cap",
          reason:
            tenantDecision.reason ??
            `Stepping down ${requestedModel} -> ${tenantDecision.targetModel}`,
        };
      }
    }

    return null;
  }

  /**
   * Commit sticky Smart Degradation onto this run once the provider adapter
   * confirms it will actually execute `executedModel`.
   */
  commitDegradation(
    requestedModel: string,
    executedModel: string,
    plan: DegradationPlan
  ): boolean {
    if (!executedModel || executedModel.toLowerCase() === requestedModel.toLowerCase()) {
      return false;
    }
    this.degradedModel = executedModel;
    this.wasDegraded = true;
    if (plan.source === "run_soft_cap") {
      this.addStep("degrade", "Smart Degradation Activated", plan.reason);
    } else if (plan.source === "tenant_soft_cap") {
      this.addStep("degrade", "Tenant Soft Cap Degradation", plan.reason);
    }
    return true;
  }

  /**
   * Record original/executed model lineage for a hop inside an aggregated run.
   */
  recordModelLineage(
    requestedModel: string,
    executedModel: string,
    wasDegraded: boolean
  ): void {
    if (!this.originalModel) this.originalModel = requestedModel;
    this.executedModel = executedModel;
    if (wasDegraded) this.wasDegraded = true;
  }

  maybeActivateDegradation(
    requestedModel: string,
    breaker: CircuitBreaker
  ): string | null {
    if (this.degradedModel) return this.degradedModel;
    const plan = this.planDegradation(requestedModel, breaker);
    if (plan && plan.source === "run_soft_cap") {
      this.commitDegradation(requestedModel, plan.targetModel, plan);
      return plan.targetModel;
    }
    return null;
  }

  recordHop(opts: RecordHopInput): void {
    const tenantId = opts.tenantId ?? "default";
    const inputTokens = opts.inputTokens ?? 0;
    const cachedInputTokens = opts.cachedInputTokens ?? 0;
    const cacheCreationTokens = opts.cacheCreationTokens ?? 0;
    const outputTokens = opts.outputTokens ?? 0;
    const reasoningTokens = opts.reasoningTokens ?? 0;

    this.hops += 1;
    this.inputTokens += inputTokens;
    this.cachedInputTokens += cachedInputTokens;
    this.cacheCreationTokens += cacheCreationTokens;
    this.outputTokens += outputTokens;
    this.reasoningTokens += reasoningTokens;

    const usage: TokenUsage = {
      inputTokens,
      cachedInputTokens,
      cacheCreationTokens,
      outputTokens,
      reasoningTokens,
    };

    const hopCost =
      opts.costUsd !== undefined
        ? opts.costUsd
        : opts.modelForCost
          ? calculateCost(opts.modelForCost, usage)
          : 0;

    this.costUsd += hopCost;
    this.savedCostUsd += opts.savedCostUsd ?? 0;

    const toolCall = opts.toolCallStr ?? null;
    const stepTitle =
      opts.title ??
      (toolCall ? `Tool Call: ${toolCall.slice(0, 40)}...` : `Step ${this.hops}`);
    const stepContent = opts.content ?? (toolCall || `Completed hop ${this.hops}`);

    this.addStep(opts.stepType ?? "tool", stepTitle, stepContent, toolCall);

    // Guardrail 1: Maximum hop limit
    if (this.hops > opts.breaker.maxHops) {
      throw new CircuitBreakerError({
        reason: `Maximum hop limit exceeded (${this.hops} > ${opts.breaker.maxHops})`,
        hops: this.hops,
        costUsd: this.costUsd,
        tokens: this.totalTokens,
        tenantId,
      });
    }

    // Guardrail 2: Single-run hard cost ceiling
    if (this.costUsd > opts.breaker.maxCostUsd) {
      throw new CircuitBreakerError({
        reason: `Single-run hard cap exceeded ($${this.costUsd.toFixed(4)} > $${opts.breaker.maxCostUsd.toFixed(2)})`,
        hops: this.hops,
        costUsd: this.costUsd,
        tokens: this.totalTokens,
        tenantId,
      });
    }

    // Guardrail 3: Repetitive tool loop detection (<1ms in-memory)
    if (opts.breaker.killOnInfiniteLoop) {
      if (toolCall) {
        this.toolCallHistory.push(toolCall);
        const windowSize = opts.breaker.maxDuplicateCalls + 1;
        if (this.toolCallHistory.length >= windowSize) {
          const tail = this.toolCallHistory.slice(-windowSize);
          if (tail.every((item) => item === tail[0])) {
            throw new CircuitBreakerError({
              reason: `Repetitive tool loop detected (${windowSize}x identical calls): '${toolCall.slice(0, 80)}'`,
              hops: this.hops,
              costUsd: this.costUsd,
              tokens: this.totalTokens,
              tenantId,
            });
          }
        }
      } else {
        // Non-tool turn resets consecutive identical tool-call streak
        this.toolCallHistory.length = 0;
      }
    }
  }
}
