/**
 * Brenducate TypeScript SDK — Non-Blocking Background Queue, Policy Sync, & Serverless Flush
 *
 * Zero runtime dependencies: uses native `fetch` (Node 18+, Next.js, Vercel Serverless, Edge).
 * Guarantees zero network latency on LLM calls by queuing traces in memory and flushing
 * via background intervals (with `.unref()` so Node never hangs) + explicit `flush()` for
 * Next.js `after()` and Vercel `waitUntil()`.
 */

import { CircuitBreaker, TraceStepPayload } from "./circuitBreaker.js";
import { resolveStepDownModel } from "./pricing.js";

export interface SyncedGuardrailPolicy {
  degrade_after_run_cost_usd?: number | null;
  max_run_cost_usd?: number;
  tenant_daily_degrade_usd?: number;
  tenant_daily_cap_usd?: number;
  max_hops?: number;
  kill_on_infinite_loop?: boolean;
  max_duplicate_calls?: number;
  model_fallback_map?: Record<string, string>;
}

export interface SyncedTenantState {
  spent_today_usd: number;
  status: string;
  override_mode: string;
}

export interface PolicySyncPayload {
  policy?: SyncedGuardrailPolicy;
  period_date?: string;
  tenants?: Record<string, SyncedTenantState>;
}

export interface IngestTracePayload {
  tenant_id: string;
  agent_id: string;
  original_model: string;
  executed_model: string;
  was_degraded: boolean;
  prompt: string;
  status: "COMPLETED" | "DEGRADED" | "CIRCUIT_KILLED" | "BUDGET_BLOCKED" | "ERROR";
  input_tokens: number;
  cached_input_tokens: number;
  cache_creation_tokens: number;
  output_tokens: number;
  reasoning_tokens: number;
  cost_usd: number;
  estimated_savings_usd: number;
  latency_ms: number;
  hops: number;
  circuit_tripped: boolean;
  guardrail_reason: string | null;
  steps: TraceStepPayload[];
  environment: string;
}

export interface TenantDecision {
  action: "allow" | "degrade" | "block";
  targetModel: string;
  reason: string | null;
}

export class PolicyStore {
  public policy: SyncedGuardrailPolicy = {};
  public tenants: Record<string, SyncedTenantState> = {};
  public localSpendDelta: Record<string, number> = {};
  public lastSyncAt = 0;

  applySyncPayload(data: PolicySyncPayload): void {
    if (data.policy && typeof data.policy === "object") {
      this.policy = { ...data.policy };
    }
    if (data.tenants && typeof data.tenants === "object") {
      this.tenants = { ...data.tenants };
      this.localSpendDelta = {};
    }
    this.lastSyncAt = Date.now();
  }

  recordLocalSpend(tenantId: string, costUsd: number): void {
    if (!tenantId || costUsd <= 0) return;
    this.localSpendDelta[tenantId] = (this.localSpendDelta[tenantId] ?? 0) + costUsd;
  }

  applyIngestSync(
    data: PolicySyncPayload,
    flushedSpendByTenant: Record<string, number>
  ): void {
    if (data.policy && typeof data.policy === "object") {
      this.policy = { ...data.policy };
    }
    if (data.tenants && typeof data.tenants === "object") {
      for (const [tid, state] of Object.entries(data.tenants)) {
        this.tenants[tid] = state;
        const flushed = flushedSpendByTenant[tid] ?? 0;
        if (flushed > 0) {
          this.localSpendDelta[tid] = Math.max(
            0,
            (this.localSpendDelta[tid] ?? 0) - flushed
          );
        }
      }
      this.lastSyncAt = Date.now();
    }
  }

  checkTenant(
    tenantId: string,
    requestedModel: string,
    customFallbackMap?: Record<string, string> | null
  ): TenantDecision {
    const info = this.tenants[tenantId];
    const override = info?.override_mode ?? "auto";
    const spentToday =
      Number(info?.spent_today_usd ?? 0) + Number(this.localSpendDelta[tenantId] ?? 0);
    const dailyCap = Number(this.policy.tenant_daily_cap_usd ?? 0);
    const dailyDegrade = Number(this.policy.tenant_daily_degrade_usd ?? 0);
    const syncedMap = this.policy.model_fallback_map ?? {};

    if (override === "blocked") {
      return {
        action: "block",
        targetModel: requestedModel,
        reason: `Tenant '${tenantId}' manually blocked via Brenducate dashboard.`,
      };
    }

    if (dailyCap > 0 && spentToday >= dailyCap) {
      return {
        action: "block",
        targetModel: requestedModel,
        reason: `Tenant '${tenantId}' reached daily hard cap ($${spentToday.toFixed(2)} / $${dailyCap.toFixed(2)}).`,
      };
    }

    const mergedMap: Record<string, string> = {
      ...syncedMap,
      ...(customFallbackMap ?? {}),
    };
    const shouldDegrade =
      override === "force_degrade" || (dailyDegrade > 0 && spentToday >= dailyDegrade);

    if (shouldDegrade) {
      const fallback = resolveStepDownModel(requestedModel, mergedMap);
      if (fallback && fallback.toLowerCase() !== requestedModel.toLowerCase()) {
        return {
          action: "degrade",
          targetModel: fallback,
          reason: `Tenant '${tenantId}' auto-degraded (${requestedModel} -> ${fallback}; daily spend $${spentToday.toFixed(2)}).`,
        };
      }
    }

    return { action: "allow", targetModel: requestedModel, reason: null };
  }

  resolveBreaker(base?: CircuitBreaker | null): CircuitBreaker {
    const src = base ?? new CircuitBreaker();
    if (!this.policy || Object.keys(this.policy).length === 0) {
      return src;
    }

    const syncedMap = this.policy.model_fallback_map ?? null;
    const mergedMap =
      syncedMap || src.fallbackMap
        ? { ...(syncedMap ?? {}), ...(src.fallbackMap ?? {}) }
        : null;

    return new CircuitBreaker({
      maxHops: src._explicit.has("maxHops")
        ? src.maxHops
        : Number(this.policy.max_hops ?? src.maxHops),
      maxCostUsd: src._explicit.has("maxCostUsd")
        ? src.maxCostUsd
        : Number(this.policy.max_run_cost_usd ?? src.maxCostUsd),
      degradeAfterCostUsd: src._explicit.has("degradeAfterCostUsd")
        ? src.degradeAfterCostUsd
        : this.policy.degrade_after_run_cost_usd !== undefined
          ? this.policy.degrade_after_run_cost_usd
          : src.degradeAfterCostUsd,
      killOnInfiniteLoop: src._explicit.has("killOnInfiniteLoop")
        ? src.killOnInfiniteLoop
        : Boolean(this.policy.kill_on_infinite_loop ?? src.killOnInfiniteLoop),
      maxDuplicateCalls: src._explicit.has("maxDuplicateCalls")
        ? src.maxDuplicateCalls
        : Number(this.policy.max_duplicate_calls ?? src.maxDuplicateCalls),
      fallbackMap: mergedMap,
    });
  }
}

export type FetchLike = typeof fetch;

export interface BrenducateClientOptions {
  apiKey: string;
  baseUrl: string;
  enableBackgroundSync?: boolean;
  syncIntervalMs?: number;
  flushIntervalMs?: number;
  maxQueueSize?: number;
  fetch?: FetchLike;
}

export class BrenducateClient {
  public readonly apiKey: string;
  public readonly baseUrl: string;
  public readonly offline: boolean;
  public readonly policyStore: PolicyStore;

  private readonly headers: Record<string, string>;
  private readonly fetchImpl: FetchLike;
  private readonly maxQueueSize: number;
  private readonly queue: IngestTracePayload[] = [];
  private readonly warnedRejectionCodes = new Set<number>();
  private syncTimer: ReturnType<typeof setInterval> | null = null;
  private flushTimer: ReturnType<typeof setInterval> | null = null;
  private inFlightFlush: Promise<number> | null = null;

  constructor(options: BrenducateClientOptions) {
    this.apiKey = (options.apiKey ?? "").trim();
    this.offline = !this.apiKey;
    let cleaned = options.baseUrl.replace(/\/+$/, "");
    if (cleaned === "https://brenducate.com") {
      cleaned = "https://www.brenducate.com";
    }
    this.baseUrl = cleaned;
    this.policyStore = new PolicyStore();
    this.maxQueueSize = options.maxQueueSize ?? 2000;
    this.fetchImpl = options.fetch ?? globalThis.fetch.bind(globalThis);
    this.headers = {
      Authorization: `Bearer ${this.apiKey}`,
      "Content-Type": "application/json",
      "User-Agent": "brenducate-ts/0.2.4",
    };

    if (!this.offline && options.enableBackgroundSync !== false) {
      const syncMs = Math.max(5_000, options.syncIntervalMs ?? 20_000);
      const flushMs = Math.max(500, options.flushIntervalMs ?? 2_000);

      // Fire an immediate non-blocking initial sync
      void this.syncPoliciesNow(2_000);

      this.syncTimer = setInterval(() => {
        void this.syncPoliciesNow(2_000);
      }, syncMs);
      this.unrefTimer(this.syncTimer);

      this.flushTimer = setInterval(() => {
        if (this.queue.length > 0) {
          void this.flush(3_000);
        }
      }, flushMs);
      this.unrefTimer(this.flushTimer);
    }
  }

  private unrefTimer(t: ReturnType<typeof setInterval> | null): void {
    if (t && typeof (t as unknown as { unref?: () => void }).unref === "function") {
      (t as unknown as { unref: () => void }).unref();
    }
  }

  sendTrace(payload: IngestTracePayload): void {
    if (this.offline) return;
    if (this.queue.length >= this.maxQueueSize) {
      this.queue.shift(); // Fail-open drop oldest
    }
    this.queue.push(payload);
  }

  get queuedCount(): number {
    return this.queue.length;
  }

  async syncPoliciesNow(timeoutMs = 2_000): Promise<boolean> {
    if (this.offline) return false;
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
    try {
      const res = await this.fetchImpl(`${this.baseUrl}/v1/policies/sync`, {
        method: "GET",
        headers: this.headers,
        signal: controller?.signal,
      });
      if (res.ok) {
        const data = (await res.json()) as PolicySyncPayload;
        this.policyStore.applySyncPayload(data);
        return true;
      }
    } catch {
      // Fail-open: never crash customer process on sync failure
    } finally {
      if (timer) clearTimeout(timer);
    }
    return false;
  }

  private drainBatch(maxItems = 50): IngestTracePayload[] {
    if (this.queue.length === 0) return [];
    return this.queue.splice(0, maxItems);
  }

  private requeueFront(batch: IngestTracePayload[]): void {
    if (batch.length === 0) return;
    this.queue.unshift(...batch);
    if (this.queue.length > this.maxQueueSize) {
      this.queue.length = this.maxQueueSize;
    }
  }

  private async postBatch(
    batch: IngestTracePayload[],
    timeoutMs = 3_000
  ): Promise<"accepted" | "retry" | "dropped"> {
    if (batch.length === 0) return "accepted";
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
    try {
      const url =
        batch.length === 1
          ? `${this.baseUrl}/v1/telemetry/traces`
          : `${this.baseUrl}/v1/telemetry/traces/batch`;
      const body = batch.length === 1 ? batch[0] : { traces: batch };
      const res = await this.fetchImpl(url, {
        method: "POST",
        headers: this.headers,
        body: JSON.stringify(body),
        signal: controller?.signal,
      });

      if (res.ok) {
        const flushedSpendByTenant: Record<string, number> = {};
        for (const item of batch) {
          const tid = item.tenant_id || "default";
          flushedSpendByTenant[tid] =
            (flushedSpendByTenant[tid] ?? 0) + Number(item.cost_usd ?? 0);
        }
        try {
          const data = (await res.json()) as PolicySyncPayload | null;
          if (data && typeof data === "object") {
            this.policyStore.applyIngestSync(data, flushedSpendByTenant);
          }
        } catch {
          // Empty or non-JSON 2xx body is still accepted
        }
        return "accepted";
      }

      if (res.status === 408 || res.status === 429 || res.status >= 500) {
        this.requeueFront(batch);
        return "retry";
      }

      // Permanent 4xx rejection (e.g. 401/402/403): drop batch & warn once per status code
      if (!this.warnedRejectionCodes.has(res.status)) {
        this.warnedRejectionCodes.add(res.status);
        console.warn(
          `[Brenducate] Telemetry batch rejected (HTTP ${res.status}). Check workspace plan limits or API key.`
        );
      }
      return "dropped";
    } catch {
      // Transient network / timeout error: preserve batch for retry while failing open
      this.requeueFront(batch);
      return "retry";
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  /**
   * Flush all queued traces asynchronously.
   * Recommended inside Next.js `after(() => sentinel.flush())` or Vercel `waitUntil(sentinel.flush())`.
   */
  async flush(timeoutMs = 3_000): Promise<number> {
    if (this.offline) return 0;
    if (this.inFlightFlush) {
      await this.inFlightFlush;
    }
    const run = (async () => {
      let flushed = 0;
      const deadline = Date.now() + Math.max(100, timeoutMs);
      while (Date.now() < deadline && this.queue.length > 0) {
        const batch = this.drainBatch(50);
        if (batch.length === 0) break;
        const remaining = Math.max(200, deadline - Date.now());
        const outcome = await this.postBatch(batch, remaining);
        if (outcome === "accepted") {
          flushed += batch.length;
        } else if (outcome === "retry") {
          break;
        }
      }
      return flushed;
    })();
    this.inFlightFlush = run;
    try {
      return await run;
    } finally {
      if (this.inFlightFlush === run) {
        this.inFlightFlush = null;
      }
    }
  }

  stop(): void {
    if (this.syncTimer) {
      clearInterval(this.syncTimer);
      this.syncTimer = null;
    }
    if (this.flushTimer) {
      clearInterval(this.flushTimer);
      this.flushTimer = null;
    }
  }
}
