import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

import {
  Brenducate,
  CircuitBreaker,
  CircuitBreakerError,
  ExecutionState,
  GuardedFallbackContextStore,
  TenantBudgetExceededError,
  UnsupportedRuntimeError,
  brenducateMiddleware,
  calculateCost,
  calculateDegradationSavings,
  extractAnthropicUsage,
  extractOpenAIUsage,
  extractVercelUsage,
  hasNativeAsyncContext,
  resolveStepDownModel,
  wrapAnthropic,
  wrapOpenAI,
  wrapVercelModel,
} from "../dist/esm/index.node.js";
import { createMockFetch } from "./helpers.mjs";

test("10. Node 18/20 ESM AsyncLocalStorage, fail-loud concurrent fallback, unacked spend sync, & stable event_id", async () => {
  // 10a. Node entrypoint must keep native AsyncLocalStorage even without process.getBuiltinModule (Node 18 / early Node 20 ESM)
  const origGetBuiltin = process.getBuiltinModule;
  try {
    Object.defineProperty(process, "getBuiltinModule", {
      value: undefined,
      configurable: true,
      writable: true,
    });
    assert.equal(hasNativeAsyncContext(), true);

    const sdk = new Brenducate();
    const seen = [];
    await Promise.all([
      sdk.withTenant("tenant_one", async () => {
        await new Promise((r) => setTimeout(r, 20));
        seen.push(["one", Brenducate.getCurrentTenantId()]);
      }),
      sdk.withTenant("tenant_two", async () => {
        await new Promise((r) => setTimeout(r, 5));
        seen.push(["two", Brenducate.getCurrentTenantId()]);
      }),
    ]);
    assert.deepEqual(
      Object.fromEntries(seen),
      { one: "tenant_one", two: "tenant_two" }
    );
  } finally {
    Object.defineProperty(process, "getBuiltinModule", {
      value: origGetBuiltin,
      configurable: true,
      writable: true,
    });
  }

  // Verify CJS Node entrypoint loads cleanly too
  const req = createRequire(import.meta.url);
  const cjsNode = req("../dist/cjs/index.node.js");
  assert.equal(cjsNode.hasNativeAsyncContext(), true);

  // Verify Edge-style globalThis.AsyncLocalStorage resolution (when node:async_hooks is absent)
  const { resolveAsyncLocalStorageCtor, registerAsyncLocalStorage } = await import(
    "../dist/esm/context.js"
  );
  const savedRegistered = resolveAsyncLocalStorageCtor();
  class FakeEdgeALS {
    getStore() {
      return undefined;
    }
    run(_v, fn) {
      return fn();
    }
  }
  const origGlobalALS = globalThis.AsyncLocalStorage;
  try {
    registerAsyncLocalStorage(null);
    globalThis.AsyncLocalStorage = FakeEdgeALS;
    assert.equal(resolveAsyncLocalStorageCtor(), FakeEdgeALS);
  } finally {
    if (origGlobalALS === undefined) {
      delete globalThis.AsyncLocalStorage;
    } else {
      globalThis.AsyncLocalStorage = origGlobalALS;
    }
    registerAsyncLocalStorage(savedRegistered);
  }

  // 10b. GuardedFallbackContextStore allows sequential async calls, rejects overlapping concurrent async calls loudly
  const fallback = new GuardedFallbackContextStore();
  const seq1 = await fallback.run("seq_a", async () => {
    await new Promise((r) => setTimeout(r, 5));
    return fallback.getStore();
  });
  assert.equal(seq1, "seq_a");
  assert.equal(fallback.getStore(), undefined);

  let releaseA;
  const gateA = new Promise((r) => {
    releaseA = r;
  });
  const reqA = fallback.run("customer_A", async () => {
    await gateA;
    return fallback.getStore();
  });
  // Overlapping concurrent Request B must throw UnsupportedRuntimeError and NOT corrupt Request A
  assert.throws(
    () =>
      fallback.run("customer_B", async () => {
        return fallback.getStore();
      }),
    UnsupportedRuntimeError
  );
  releaseA();
  assert.equal(await reqA, "customer_A");
  assert.equal(fallback.getStore(), undefined);

  // 10c. Unacknowledged local spend must NOT be wiped by GET /v1/policies/sync, and retries must reuse exact event_id
  let ingestMode = "503";
  const seenEventIds = [];
  let serverTodaySpend = 0;
  let syncDate = "2026-12-12";

  const mockFetch = async (url, init = {}) => {
    if (String(url).endsWith("/v1/policies/sync")) {
      return new Response(
        JSON.stringify({
          policy: {
            tenant_daily_degrade_usd: 0.1,
            tenant_daily_cap_usd: 0.25,
          },
          period_date: syncDate,
          tenants: serverTodaySpend > 0
            ? {
                sticky_tenant: {
                  spent_today_usd: serverTodaySpend,
                  status: serverTodaySpend >= 0.25 ? "blocked" : "ok",
                  override_mode: "auto",
                },
              }
            : {},
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    }
    const payload = JSON.parse(init.body);
    const items = Array.isArray(payload.traces) ? payload.traces : [payload];
    for (const item of items) seenEventIds.push(item.event_id);
    if (ingestMode === "503") {
      return new Response("temporary outage", { status: 503 });
    }
    for (const item of items) serverTodaySpend += Number(item.cost_usd || 0);
    return new Response(
      JSON.stringify({
        status: "accepted",
        accepted: items.length,
        period_date: syncDate,
        policy: {
          tenant_daily_degrade_usd: 0.1,
          tenant_daily_cap_usd: 0.25,
        },
        tenants: {
          sticky_tenant: {
            spent_today_usd: Number(serverTodaySpend.toFixed(6)),
            status: serverTodaySpend >= 0.25 ? "blocked" : "ok",
            override_mode: "auto",
          },
        },
      }),
      { status: 202, headers: { "content-type": "application/json" } }
    );
  };

  const sentinel = new Brenducate({
    apiKey: "br_live_sync_test",
    enableBackgroundSync: false,
    fetch: mockFetch,
  });
  await sentinel.syncPoliciesNow();

  const client = wrapOpenAI(
    {
      chat: {
        completions: {
          async create() {
            return {
              choices: [{ message: { content: "expensive turn" } }],
              usage: { prompt_tokens: 100_000, completion_tokens: 20_000 }, // ~$0.325 on gpt-5 (> $0.25 daily cap)
            };
          },
        },
      },
    },
    { client: sentinel }
  );

  // Turn 1 incurs ~$0.325 locally
  await sentinel.withTenant("sticky_tenant", () =>
    client.chat.completions.create({
      model: "gpt-5",
      messages: [{ role: "user", content: "burn budget" }],
    })
  );

  // Flush fails with 503 -> trace stays queued, server still has $0
  assert.equal(await sentinel.flush(500), 0);
  assert.equal(sentinel._client.queuedCount, 1);
  assert.equal(seenEventIds.length, 1);
  assert.ok(seenEventIds[0] && seenEventIds[0].length >= 16);

  // Periodic GET /v1/policies/sync runs and returns $0 from server -> MUST NOT forget unacked $0.325!
  assert.equal(await sentinel.syncPoliciesNow(), true);
  assert.ok((sentinel._client.policyStore.localSpendDelta.sticky_tenant ?? 0) >= 0.3);

  // Next call for sticky_tenant MUST STILL be blocked!
  await assert.rejects(
    () =>
      sentinel.withTenant("sticky_tenant", () =>
        client.chat.completions.create({
          model: "gpt-5",
          messages: [{ role: "user", content: "must stay blocked" }],
        })
      ),
    TenantBudgetExceededError
  );

  // Note: BUDGET_BLOCKED trace ($0) was also queued behind the original trace; flush both now!
  ingestMode = "202";
  assert.equal(await sentinel.flush(500), 2);
  // Retried trace #1 MUST carry the exact same event_id as the failed 503 attempt!
  assert.equal(seenEventIds[1], seenEventIds[0]);
  assert.equal(sentinel._client.policyStore.localSpendDelta.sticky_tenant, undefined);
  assert.ok(sentinel._client.policyStore.tenants.sticky_tenant.spent_today_usd >= 0.3);

  // UTC day rollover resets yesterday's spend cleanly
  syncDate = "2026-12-13";
  serverTodaySpend = 0;
  sentinel._client.policyStore.recordLocalSpend("sticky_tenant", 0.5);
  assert.equal(await sentinel.syncPoliciesNow(), true);
  assert.equal(sentinel._client.policyStore.localSpendDelta.sticky_tenant, undefined);
});

test("11. Invariant Suite: (1) Interleaved tenant isolation, (2) Dropped-202 accounting integrity, (3) Streaming withTenant() enforcement", async () => {
  // ── Invariant 1: Interleaved concurrent Tenant A & Tenant B isolation (spend, degradation, loop state) ──
  const isoSdk = new Brenducate();
  const isoBreaker = new CircuitBreaker({
    degradeAfterCostUsd: 0.1,
    maxCostUsd: 5.0,
    maxHops: 10,
    killOnInfiniteLoop: true,
    maxDuplicateCalls: 2,
  });

  const modelsByTenant = { tenant_A: [], tenant_B: [] };
  let stepA = 0;
  let stepB = 0;

  const sharedOai = wrapOpenAI(
    {
      chat: {
        completions: {
          async create(params) {
            const prompt = params.messages[0].content;
            const isA = prompt.startsWith("A:");
            if (isA) {
              stepA += 1;
              modelsByTenant.tenant_A.push(params.model);
              await new Promise((r) => setTimeout(r, 12));
              return {
                choices: [
                  {
                    message: {
                      content: null,
                      tool_calls: [
                        {
                          type: "function",
                          function: { name: "fetch_invoice", arguments: '{"id":"same"}' },
                        },
                      ],
                    },
                  },
                ],
                usage: { prompt_tokens: 100_000, completion_tokens: 20_000 }, // ~$0.325 on gpt-5 (> $0.10 soft cap)
              };
            }
            stepB += 1;
            modelsByTenant.tenant_B.push(params.model);
            await new Promise((r) => setTimeout(r, 8));
            return {
              choices: [
                {
                  message: {
                    content: null,
                    tool_calls: [
                      {
                        type: "function",
                        function: { name: "search_docs", arguments: JSON.stringify({ q: `b_${stepB}` }) },
                      },
                    ],
                  },
                },
              ],
              usage: { prompt_tokens: 200, completion_tokens: 50 },
            };
          },
        },
      },
    },
    { client: isoSdk, circuitBreaker: isoBreaker }
  );

  let tenantAErr = null;
  await Promise.all([
    isoSdk.withTenant("tenant_A", async () => {
      try {
        for (let i = 0; i < 4; i++) {
          await sharedOai.chat.completions.create({
            model: "gpt-5",
            messages: [{ role: "user", content: `A: step ${i}` }],
          });
        }
      } catch (err) {
        tenantAErr = err;
      }
    }),
    isoSdk.withTenant("tenant_B", async () => {
      for (let i = 0; i < 3; i++) {
        await sharedOai.chat.completions.create({
          model: "gpt-5",
          messages: [{ role: "user", content: `B: step ${i}` }],
        });
      }
    }),
  ]);

  assert.ok(tenantAErr instanceof CircuitBreakerError, "Tenant A must trip 3x duplicate tool loop");
  assert.deepEqual(modelsByTenant.tenant_A, ["gpt-5", "gpt-5-mini", "gpt-5-mini"]);
  // Tenant B must never degrade or trip because of Tenant A's spend or loop
  assert.deepEqual(modelsByTenant.tenant_B, ["gpt-5", "gpt-5", "gpt-5"]);
  assert.ok(
    (isoSdk._client.policyStore.localSpendDelta.tenant_B ?? 0) < 0.01,
    "Tenant A spend must never leak into Tenant B"
  );

  // ── Invariant 2: Spend accounting integrity (server commits -> response dropped -> policy sync -> retry -> exact 1x) ──
  const committedEventIds = new Set();
  let committedServerSpend = 0;
  let dropFirstPostResponse = true;

  const acctFetch = async (url, init = {}) => {
    if (String(url).endsWith("/v1/policies/sync")) {
      return new Response(
        JSON.stringify({
          policy: { tenant_daily_degrade_usd: 1.0, tenant_daily_cap_usd: 10.0 },
          period_date: "2026-12-12",
          tenants: committedServerSpend > 0
            ? {
                tenant_acct: {
                  spent_today_usd: Number(committedServerSpend.toFixed(6)),
                  status: "ok",
                  override_mode: "auto",
                },
              }
            : {},
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    }
    const body = JSON.parse(init.body);
    const items = Array.isArray(body.traces) ? body.traces : [body];
    for (const item of items) {
      if (!committedEventIds.has(item.event_id)) {
        committedEventIds.add(item.event_id);
        committedServerSpend += Number(item.cost_usd || 0);
      }
    }
    if (dropFirstPostResponse) {
      dropFirstPostResponse = false;
      throw new TypeError("Simulated TCP reset after server commit");
    }
    return new Response(
      JSON.stringify({
        status: "accepted",
        period_date: "2026-12-12",
        policy: { tenant_daily_degrade_usd: 1.0, tenant_daily_cap_usd: 10.0 },
        tenants: {
          tenant_acct: {
            spent_today_usd: Number(committedServerSpend.toFixed(6)),
            status: "ok",
            override_mode: "auto",
          },
        },
      }),
      { status: 202, headers: { "content-type": "application/json" } }
    );
  };

  const acctSdk = new Brenducate({
    apiKey: "br_live_acct",
    enableBackgroundSync: false,
    fetch: acctFetch,
  });
  const acctClient = wrapOpenAI(
    {
      chat: {
        completions: {
          async create() {
            return {
              choices: [{ message: { content: "done" } }],
              usage: { prompt_tokens: 100_000, completion_tokens: 20_000 }, // exact $0.325 on gpt-5
            };
          },
        },
      },
    },
    { client: acctSdk }
  );

  await acctSdk.withTenant("tenant_acct", () =>
    acctClient.chat.completions.create({
      model: "gpt-5",
      messages: [{ role: "user", content: "single billed turn" }],
    })
  );

  // First flush: server commits $0.325, then TCP connection drops before SDK gets 202
  assert.equal(await acctSdk.flush(500), 0);
  assert.equal(acctSdk._client.queuedCount, 1);
  assert.equal(Number(committedServerSpend.toFixed(6)), 0.325);

  // Mid-retry policy sync runs while event is still queued -> unacked delta must remain intact
  assert.equal(await acctSdk.syncPoliciesNow(), true);
  assert.equal(Number((acctSdk._client.policyStore.localSpendDelta.tenant_acct ?? 0).toFixed(6)), 0.325);

  // Retry succeeds -> server deduplicates event_id; BOTH server and SDK converge to exact 1x ($0.325)
  assert.equal(await acctSdk.flush(500), 1);
  assert.equal(acctSdk._client.queuedCount, 0);
  assert.equal(committedEventIds.size, 1);
  assert.equal(Number(committedServerSpend.toFixed(6)), 0.325);
  assert.equal(acctSdk._client.policyStore.localSpendDelta.tenant_acct, undefined);
  assert.equal(acctSdk._client.policyStore.ackedPendingSync.tenant_acct, undefined);
  assert.equal(acctSdk._client.policyStore.tenants.tenant_acct.spent_today_usd, 0.325);

  // ── Invariant 3: Streaming + non-streaming enforcement inside withTenant() (no trace()) across all 3 adapters ──
  const enfSdk = new Brenducate();

  // 3a. OpenAI streaming maxHops=2 inside withTenant()
  let oaiStreamCalls = 0;
  const oaiStreamClient = wrapOpenAI(
    {
      chat: {
        completions: {
          async create() {
            oaiStreamCalls += 1;
            async function* gen() {
              yield { choices: [{ delta: { content: "ok" } }] };
              yield { choices: [], usage: { prompt_tokens: 100, completion_tokens: 20 } };
            }
            return gen();
          },
        },
      },
    },
    { client: enfSdk, circuitBreaker: new CircuitBreaker({ maxHops: 2, maxCostUsd: 5.0 }) }
  );

  await assert.rejects(
    () =>
      enfSdk.withTenant("t_oai_stream", async () => {
        for (let i = 0; i < 3; i++) {
          const s = await oaiStreamClient.chat.completions.create({
            model: "gpt-5",
            messages: [{ role: "user", content: `hop ${i}` }],
            stream: true,
          });
          for await (const _c of s) {
            // drain
          }
        }
      }),
    CircuitBreakerError
  );
  assert.equal(oaiStreamCalls, 2);

  // 3b. Anthropic .stream() maxCostUsd inside withTenant()
  let antStreamCalls = 0;
  const antStreamClient = wrapAnthropic(
    {
      messages: {
        create: async () => ({ content: [], usage: { input_tokens: 10, output_tokens: 10 } }),
        stream() {
          antStreamCalls += 1;
          return {
            async finalMessage() {
              return {
                content: [{ type: "text", text: "streamed" }],
                usage: {
                  input_tokens: 20_000,
                  cache_read_input_tokens: 0,
                  cache_creation_input_tokens: 0,
                  output_tokens: 5_000, // ~$0.135 on claude-sonnet-4-5 (> $0.12 hard cap)
                },
              };
            },
          };
        },
      },
    },
    {
      client: enfSdk,
      circuitBreaker: new CircuitBreaker({ degradeAfterCostUsd: 0.05, maxCostUsd: 0.12, maxHops: 10 }),
    }
  );

  await assert.rejects(
    () =>
      enfSdk.withTenant("t_ant_stream", async () => {
        const s1 = antStreamClient.messages.stream({
          model: "claude-sonnet-4-5-20250929",
          max_tokens: 256,
          messages: [{ role: "user", content: "stream 1" }],
        });
        await s1.finalMessage();
        // 2nd stream must be blocked BEFORE calling Anthropic
        antStreamClient.messages.stream({
          model: "claude-sonnet-4-5-20250929",
          max_tokens: 256,
          messages: [{ role: "user", content: "stream 2" }],
        });
      }),
    CircuitBreakerError
  );
  assert.equal(antStreamCalls, 1);

  // 3c. Vercel AI SDK doStream degrade + maxCostUsd inside withTenant()
  const vercelStreamModels = [];
  const makeStreamModel = (modelId) => ({
    modelId,
    async doGenerate() {
      return { text: "ok", usage: { inputTokens: 10, outputTokens: 10 } };
    },
    async doStream() {
      vercelStreamModels.push(modelId);
      const stream = new ReadableStream({
        start(c) {
          c.enqueue({ type: "text-delta", textDelta: "hi" });
          c.enqueue({
            type: "finish",
            usage: { inputTokens: 100_000, outputTokens: 20_000 }, // $0.325 on gpt-5, $0.065 on gpt-5-mini
          });
          c.close();
        },
      });
      return { stream };
    },
  });

  const wrappedStreamModel = wrapVercelModel(makeStreamModel("gpt-5"), {
    client: enfSdk,
    circuitBreaker: new CircuitBreaker({
      degradeAfterCostUsd: 0.1,
      maxCostUsd: 0.38,
      maxHops: 10,
    }),
    resolveFallbackModel: (id) => makeStreamModel(id),
  });

  await assert.rejects(
    () =>
      enfSdk.withTenant("t_vercel_stream", async () => {
        for (let i = 0; i < 3; i++) {
          const res = await wrappedStreamModel.doStream({ prompt: `stream ${i}` });
          const reader = res.stream.getReader();
          while (!(await reader.read()).done) {
            // drain
          }
        }
      }),
    CircuitBreakerError
  );
  assert.deepEqual(vercelStreamModels, ["gpt-5", "gpt-5-mini"]);
});

test("12. Code-Judo Regressions: double-wrap idempotency, queue-overflow delta reconciliation, & resolveModel parity", async () => {
  const { mockFetch, getShippedTraces } = createMockFetch();
  const sdk = new Brenducate({
    apiKey: "br_live_judo",
    enableBackgroundSync: false,
    fetch: mockFetch,
  });

  // 12a. Calling wrapOpenAI / wrapAnthropic / wrapVercelModel twice must NOT double-count or double-ship
  const rawOai = {
    chat: {
      completions: {
        async create() {
          return {
            choices: [{ message: { content: "once" } }],
            usage: { prompt_tokens: 1000, completion_tokens: 100 },
          };
        },
      },
    },
  };
  const oai1 = wrapOpenAI(rawOai, { client: sdk });
  const oai2 = wrapOpenAI(oai1, { client: sdk });
  assert.equal(oai1, oai2);

  const rawAnt = {
    messages: {
      async create() {
        return {
          content: [{ type: "text", text: "once" }],
          usage: { input_tokens: 1000, output_tokens: 100 },
        };
      },
    },
  };
  const ant1 = wrapAnthropic(rawAnt, { client: sdk });
  const ant2 = wrapAnthropic(ant1, { client: sdk });
  assert.equal(ant1, ant2);

  const rawModel = {
    modelId: "gpt-5",
    async doGenerate() {
      return { text: "once", usage: { inputTokens: 1000, outputTokens: 100 } };
    },
    async doStream() {
      return { stream: new ReadableStream({ start(c) { c.close(); } }) };
    },
  };
  const vm1 = wrapVercelModel(rawModel, { client: sdk });
  const vm2 = wrapVercelModel(vm1, { client: sdk });
  assert.equal(vm1, vm2);

  await sdk.withTenant("hmr_tenant", async () => {
    await oai2.chat.completions.create({ model: "gpt-5", messages: [{ role: "user", content: "hi" }] });
    await ant2.messages.create({ model: "claude-sonnet-4-5", max_tokens: 64, messages: [{ role: "user", content: "hi" }] });
    await vm2.doGenerate({ prompt: "hi" });
  });
  assert.equal(await sdk.flush(), 3);
  assert.equal(getShippedTraces().length, 3);

  // 12b. Queue overflow evicting oldest trace must reconcile its localSpendDelta cleanly
  const { BrenducateClient } = await import("../dist/esm/client.js");
  const bounded = new BrenducateClient({
    apiKey: "br_live_bounded",
    baseUrl: "https://www.brenducate.com",
    enableBackgroundSync: false,
    maxQueueSize: 2,
    fetch: mockFetch,
  });
  for (const cost of [1.0, 2.0, 3.0]) {
    bounded.policyStore.recordLocalSpend("overflow_t", cost);
    bounded.sendTrace({
      tenant_id: "overflow_t",
      agent_id: "bot",
      original_model: "gpt-5",
      executed_model: "gpt-5",
      was_degraded: false,
      prompt: "p",
      status: "COMPLETED",
      input_tokens: 10,
      cached_input_tokens: 0,
      cache_creation_tokens: 0,
      output_tokens: 10,
      reasoning_tokens: 0,
      cost_usd: cost,
      estimated_savings_usd: 0,
      latency_ms: 1,
      hops: 1,
      circuit_tripped: false,
      guardrail_reason: null,
      steps: [],
      environment: "test",
    });
  }
  assert.equal(bounded.queuedCount, 2);
  // First $1.00 trace was evicted, leaving exactly $2.00 + $3.00 = $5.00 in localSpendDelta
  assert.equal(Number((bounded.policyStore.localSpendDelta.overflow_t ?? 0).toFixed(4)), 5.0);

  // 12c. resolveModel() now enforces active run maxHops & maxCostUsd identically to adapters
  const hopBreaker = new CircuitBreaker({ maxHops: 1, maxCostUsd: 5.0 });
  await sdk.withTenant("resolve_tenant", async () => {
    const first = sdk.resolveModel("gpt-5", { circuitBreaker: hopBreaker });
    assert.equal(first.action, "allow");
    const runState = Brenducate.getCurrentTenantRunState();
    runState.hops = 1;
    assert.throws(
      () => sdk.resolveModel("gpt-5", { circuitBreaker: hopBreaker }),
      CircuitBreakerError
    );
  });
});

test("13. CallGuardrail Deepening: Vercel two-phase degradation commit & early stream return finalization", async () => {
  const { existsSync } = await import("node:fs");
  const jsonResponse = (body, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "content-type": "application/json" },
    });

  // Confirm absorbed toolFingerprint module is deleted from build artifacts
  assert.equal(existsSync(new URL("../dist/esm/toolFingerprint.js", import.meta.url)), false);
  assert.equal(existsSync(new URL("../dist/cjs/toolFingerprint.js", import.meta.url)), false);

  // 13a. Vercel without fallbackModel MUST NOT corrupt ExecutionState as degraded
  const noFallbackTraces = [];
  const sdkNoFb = new Brenducate({
    apiKey: "br_live_vfb",
    baseUrl: "http://mock.local",
    enableBackgroundSync: false,
    fetch: async (url, init) => {
      if (String(url).includes("/v1/policies/sync")) {
        return jsonResponse({
          policy: { tenant_daily_degrade_usd: 0.05, tenant_daily_cap_usd: 5.0 },
          period_date: "2026-12-16",
          tenants: {
            v_tenant: { spent_today_usd: 0.1, status: "degraded", override_mode: "auto" },
          },
        });
      }
      const parsed = JSON.parse(String(init?.body ?? "{}"));
      const items = Array.isArray(parsed.traces) ? parsed.traces : [parsed];
      noFallbackTraces.push(...items);
      return jsonResponse({ status: "accepted" }, 202);
    },
  });
  await sdkNoFb.syncPoliciesNow();

  const expensiveModel = {
    modelId: "gpt-5",
    provider: "openai",
    async doGenerate() {
      return {
        text: "still expensive",
        usage: { promptTokens: 1000, completionTokens: 200 },
      };
    },
    async doStream() {
      throw new Error("not used");
    },
  };
  const wrappedNoFb = wrapVercelModel(expensiveModel, { client: sdkNoFb });

  let observedRunState = null;
  await sdkNoFb.withTenant("v_tenant", async () => {
    await wrappedNoFb.doGenerate({ prompt: "hello" });
    observedRunState = Brenducate.getCurrentTenantRunState();
  });
  assert.equal(observedRunState.degradedModel, null);
  assert.equal(observedRunState.wasDegraded, false);
  assert.equal(
    observedRunState.steps.some((s) => s.step_type === "degrade"),
    false
  );
  await sdkNoFb.flush(500);
  assert.equal(noFallbackTraces.length, 1);
  assert.equal(noFallbackTraces[0].status, "COMPLETED");
  assert.equal(noFallbackTraces[0].was_degraded, false);
  assert.equal(noFallbackTraces[0].executed_model, "gpt-5");

  // 13b. Vercel WITH fallbackModel commits degradation cleanly onto ExecutionState
  const withFbTraces = [];
  const sdkWithFb = new Brenducate({
    apiKey: "br_live_vfb2",
    baseUrl: "http://mock.local",
    enableBackgroundSync: false,
    fetch: async (url, init) => {
      if (String(url).includes("/v1/policies/sync")) {
        return jsonResponse({
          policy: { tenant_daily_degrade_usd: 0.05, tenant_daily_cap_usd: 5.0 },
          period_date: "2026-12-16",
          tenants: {
            v_tenant: { spent_today_usd: 0.1, status: "degraded", override_mode: "auto" },
          },
        });
      }
      const parsed = JSON.parse(String(init?.body ?? "{}"));
      const items = Array.isArray(parsed.traces) ? parsed.traces : [parsed];
      withFbTraces.push(...items);
      return jsonResponse({ status: "accepted" }, 202);
    },
  });
  await sdkWithFb.syncPoliciesNow();

  const cheapModel = {
    modelId: "gpt-5-mini",
    provider: "openai",
    async doGenerate() {
      return {
        text: "degraded ok",
        usage: { promptTokens: 1000, completionTokens: 200 },
      };
    },
    async doStream() {
      throw new Error("not used");
    },
  };
  const wrappedWithFb = wrapVercelModel(expensiveModel, {
    client: sdkWithFb,
    fallbackModel: cheapModel,
  });

  let degradedRunState = null;
  await sdkWithFb.withTenant("v_tenant", async () => {
    await wrappedWithFb.doGenerate({ prompt: "hello" });
    degradedRunState = Brenducate.getCurrentTenantRunState();
  });
  assert.equal(degradedRunState.degradedModel, "gpt-5-mini");
  assert.equal(degradedRunState.wasDegraded, true);
  await sdkWithFb.flush(500);
  assert.equal(withFbTraces.length, 1);
  assert.equal(withFbTraces[0].status, "DEGRADED");
  assert.equal(withFbTraces[0].was_degraded, true);
  assert.equal(withFbTraces[0].executed_model, "gpt-5-mini");

  // 13c. Early `break` on wrapped Anthropic AsyncIterable finalizes exactly once
  const earlyTraces = [];
  const sdkEarly = new Brenducate({
    apiKey: "br_live_early",
    baseUrl: "http://mock.local",
    enableBackgroundSync: false,
    fetch: async (_url, init) => {
      const parsed = JSON.parse(String(init?.body ?? "{}"));
      const items = Array.isArray(parsed.traces) ? parsed.traces : [parsed];
      earlyTraces.push(...items);
      return jsonResponse({ status: "accepted" }, 202);
    },
  });
  const mockAnthropic = wrapAnthropic(
    {
      messages: {
        async create() {
          return {
            async *[Symbol.asyncIterator]() {
              yield {
                type: "message_start",
                message: { usage: { input_tokens: 500, output_tokens: 10 } },
              };
              yield { type: "content_block_delta", delta: { text: "chunk-1" } };
              yield { type: "content_block_delta", delta: { text: "chunk-2" } };
            },
          };
        },
      },
    },
    { client: sdkEarly }
  );
  const stream = await sdkEarly.withTenant("early_t", () =>
    mockAnthropic.messages.create({
      model: "claude-sonnet-4-5-20250929",
      stream: true,
      messages: [{ role: "user", content: "hi" }],
    })
  );
  for await (const ev of stream) {
    if (ev.type === "content_block_delta") break;
  }
  await sdkEarly.flush(500);
  assert.equal(earlyTraces.length, 1);
  assert.equal(earlyTraces[0].input_tokens, 500);
});
