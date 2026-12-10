import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

import {
  Brenducate,
  CircuitBreaker,
  CircuitBreakerError,
  ExecutionState,
  TenantBudgetExceededError,
  brenducateMiddleware,
  calculateCost,
  calculateDegradationSavings,
  extractAnthropicUsage,
  extractOpenAIUsage,
  extractVercelUsage,
  resolveStepDownModel,
  wrapAnthropic,
  wrapOpenAI,
  wrapVercelModel,
} from "../dist/esm/index.js";

function createMockFetch() {
  const requests = [];
  let syncPayload = {
    policy: {
      degrade_after_run_cost_usd: 0.25,
      max_run_cost_usd: 1.5,
      tenant_daily_degrade_usd: 5.0,
      tenant_daily_cap_usd: 25.0,
      max_hops: 12,
      kill_on_infinite_loop: true,
      max_duplicate_calls: 2,
      model_fallback_map: {
        "gpt-5": "gpt-5-mini",
        "claude-sonnet-4-5": "claude-haiku-4-5-20251001",
      },
    },
    period_date: "2026-12-01",
    tenants: {},
  };

  const mockFetch = async (url, init = {}) => {
    const body = init.body ? JSON.parse(init.body) : null;
    requests.push({ url: String(url), method: init.method || "GET", headers: init.headers, body });
    if (String(url).endsWith("/v1/policies/sync")) {
      return new Response(JSON.stringify(syncPayload), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    return new Response(JSON.stringify({ status: "accepted" }), {
      status: 202,
      headers: { "content-type": "application/json" },
    });
  };

  return {
    mockFetch,
    requests,
    setSyncPayload(p) {
      syncPayload = p;
    },
    getShippedTraces() {
      const out = [];
      for (const req of requests) {
        if (req.url.endsWith("/v1/telemetry/traces") && req.body) out.push(req.body);
        if (req.url.endsWith("/v1/telemetry/traces/batch") && req.body?.traces) {
          out.push(...req.body.traces);
        }
      }
      return out;
    },
  };
}

test("1. Pricing, prompt-cache semantics, and same-family step-down mapping", () => {
  // Longest-prefix match: gpt-4o-mini must NOT match gpt-4o
  const miniCost = calculateCost("gpt-4o-mini", {
    inputTokens: 1_000_000,
    cachedInputTokens: 0,
    cacheCreationTokens: 0,
    outputTokens: 0,
    reasoningTokens: 0,
  });
  assert.equal(miniCost, 0.15);

  // OpenAI: prompt_tokens=10,000 includes cached_tokens=4,000 -> 6,000 uncached + 4,000 cached
  const oaiUsage = extractOpenAIUsage({
    prompt_tokens: 10_000,
    completion_tokens: 1_000,
    prompt_tokens_details: { cached_tokens: 4_000 },
    completion_tokens_details: { reasoning_tokens: 200 },
  });
  assert.equal(oaiUsage.inputTokens, 6_000);
  assert.equal(oaiUsage.cachedInputTokens, 4_000);
  assert.equal(oaiUsage.reasoningTokens, 200);
  assert.equal(calculateCost("gpt-4o", oaiUsage), 0.03);

  // Anthropic: additive buckets
  const antUsage = extractAnthropicUsage({
    input_tokens: 1_000,
    cache_read_input_tokens: 10_000,
    cache_creation_input_tokens: 2_000,
    output_tokens: 500,
  });
  assert.equal(calculateCost("claude-sonnet-4-5-20250929", antUsage), 0.021);

  // Vercel AI SDK usage (v5 shape + Anthropic cache metadata)
  const vercelUsage = extractVercelUsage(
    { inputTokens: 1_000, outputTokens: 500 },
    { anthropic: { cacheReadInputTokens: 10_000, cacheCreationInputTokens: 2_000 } },
    "claude-sonnet-4-5"
  );
  assert.equal(calculateCost("claude-sonnet-4-5", vercelUsage), 0.021);

  // Same-family step-downs
  assert.equal(resolveStepDownModel("gpt-5"), "gpt-5-mini");
  assert.equal(resolveStepDownModel("claude-sonnet-4-5-20250929"), "claude-haiku-4-5-20251001");
  assert.equal(resolveStepDownModel("gpt-5-nano"), null);
  assert.equal(resolveStepDownModel("claude-haiku-4-5"), null);

  const saved = calculateDegradationSavings("gpt-5", "gpt-5-mini", oaiUsage);
  assert.ok(saved > 0);
});

test("2. wrapOpenAI: streaming include_usage, Responses API, header stripping, & concurrent tenant isolation", async () => {
  const { mockFetch, getShippedTraces } = createMockFetch();
  const sentinel = new Brenducate({
    apiKey: "br_live_test",
    baseUrl: "https://brenducate.com", // verifies auto-normalization to www.brenducate.com
    enableBackgroundSync: false,
    fetch: mockFetch,
  });
  assert.equal(sentinel._client.baseUrl, "https://www.brenducate.com");

  const chatCalls = [];
  const respCalls = [];
  const mockOpenAI = {
    chat: {
      completions: {
        async create(params, opts) {
          chatCalls.push({ params, opts });
          if (params.stream) {
            async function* gen() {
              yield { choices: [{ delta: { content: "Hello " } }] };
              yield { choices: [{ delta: { content: "Next.js" } }] };
              yield {
                choices: [],
                usage: params.stream_options?.include_usage
                  ? {
                      prompt_tokens: 2000,
                      completion_tokens: 400,
                      prompt_tokens_details: { cached_tokens: 1000 },
                      completion_tokens_details: { reasoning_tokens: 50 },
                    }
                  : null,
              };
            }
            return gen();
          }
          await new Promise((r) => setTimeout(r, 15));
          return {
            choices: [{ message: { content: `OK from ${params.model}` } }],
            usage: { prompt_tokens: 4000, completion_tokens: 500 },
          };
        },
      },
    },
    responses: {
      async create(params, opts) {
        respCalls.push({ params, opts });
        return {
          output_text: "Responses summary",
          usage: {
            input_tokens: 3000,
            input_tokens_details: { cached_tokens: 1000 },
            output_tokens: 400,
            output_tokens_details: { reasoning_tokens: 80 },
          },
        };
      },
    },
  };

  const client = wrapOpenAI(mockOpenAI, { pulse: sentinel, agentId: "ts-oai" });

  // Concurrent requests for two tenants must stay isolated via AsyncLocalStorage
  await Promise.all([
    sentinel.withTenant("tenant_alpha", async () => {
      const stream = await client.chat.completions.create({
        model: "gpt-5",
        messages: [{ role: "user", content: "Stream test" }],
        stream: true,
      });
      const chunks = [];
      for await (const c of stream) chunks.push(c);
      assert.equal(chunks.length, 3);
    }),
    sentinel.withTenant("tenant_beta", async () => {
      await client.chat.completions.create({
        model: "gpt-5",
        messages: [{ role: "user", content: "Concurrent tenant beta" }],
      });
    }),
  ]);

  // Responses API + custom tenant header (must be stripped before hitting OpenAI)
  const respOut = await client.responses.create(
    { model: "gpt-5", input: "Summarize billing" },
    { headers: { "X-Brenducate-Tenant": "tenant_header_only", "X-Custom": "keep" } }
  );
  assert.equal(respOut.output_text, "Responses summary");
  assert.deepEqual(chatCalls[0].params.stream_options, { include_usage: true });
  assert.equal(respCalls[0].params.stream_options, undefined);
  assert.equal(respCalls[0].opts.headers["X-Brenducate-Tenant"], undefined);
  assert.equal(respCalls[0].opts.headers["X-Custom"], "keep");

  const flushed = await sentinel.flush();
  assert.equal(flushed, 3);

  const traces = getShippedTraces();
  const byTenant = Object.fromEntries(traces.map((t) => [t.tenant_id, t]));
  assert.equal(byTenant.tenant_alpha.input_tokens, 1000);
  assert.equal(byTenant.tenant_alpha.cached_input_tokens, 1000);
  assert.equal(byTenant.tenant_alpha.reasoning_tokens, 50);
  assert.equal(byTenant.tenant_beta.tenant_id, "tenant_beta");
  assert.equal(byTenant.tenant_header_only.input_tokens, 2000);
  assert.equal(byTenant.tenant_header_only.cached_input_tokens, 1000);
});

test("3. wrapAnthropic: sticky same-family Smart Degradation & .stream()/.create()", async () => {
  const { mockFetch, getShippedTraces } = createMockFetch();
  const sentinel = new Brenducate({
    apiKey: "br_live_test",
    enableBackgroundSync: false,
    fetch: mockFetch,
  });

  const antCalls = [];
  const mockAnthropic = {
    messages: {
      async create(params) {
        antCalls.push(params.model);
        return {
          content: [{ type: "text", text: `Reply from ${params.model}` }],
          usage: {
            input_tokens: 20_000,
            cache_read_input_tokens: 10_000,
            cache_creation_input_tokens: 0,
            output_tokens: 5_000,
          },
        };
      },
      stream(params) {
        antCalls.push(params.model);
        return {
          async finalMessage() {
            return {
              content: [{ type: "text", text: `Streamed from ${params.model}` }],
              usage: {
                input_tokens: 1_000,
                cache_read_input_tokens: 5_000,
                cache_creation_input_tokens: 500,
                output_tokens: 800,
              },
            };
          },
        };
      },
    },
  };

  const client = wrapAnthropic(mockAnthropic, {
    pulse: sentinel,
    agentId: "claude-copilot",
    circuitBreaker: new CircuitBreaker({ degradeAfterCostUsd: 0.05, maxCostUsd: 2.0 }),
  });

  await sentinel.trace(
    {
      agentId: "claude-copilot",
      model: "claude-sonnet-4-5-20250929",
      tenantId: "acme_corp",
      circuitBreaker: new CircuitBreaker({ degradeAfterCostUsd: 0.05, maxCostUsd: 2.0 }),
    },
    async () => {
      // Step 1: runs on Sonnet 4.5 ($0.138 > $0.05 soft cap)
      await client.messages.create({
        model: "claude-sonnet-4-5-20250929",
        max_tokens: 1024,
        messages: [{ role: "user", content: "Step 1" }],
      });
      // Step 2: must auto-step down to claude-haiku-4-5-20251001
      await client.messages.create({
        model: "claude-sonnet-4-5-20250929",
        max_tokens: 1024,
        messages: [{ role: "user", content: "Step 2" }],
      });
      // Step 3 (.stream): sticky Haiku persists
      const s = client.messages.stream({
        model: "claude-sonnet-4-5-20250929",
        max_tokens: 1024,
        messages: [{ role: "user", content: "Step 3" }],
      });
      await s.finalMessage();
    }
  );

  assert.deepEqual(antCalls, [
    "claude-sonnet-4-5-20250929",
    "claude-haiku-4-5-20251001",
    "claude-haiku-4-5-20251001",
  ]);

  await sentinel.flush();
  const traces = getShippedTraces();
  assert.equal(traces.length, 1);
  assert.equal(traces[0].status, "DEGRADED");
  assert.equal(traces[0].was_degraded, true);
  assert.ok(traces[0].estimated_savings_usd > 0);
});

test("4. Vercel AI SDK middleware & wrapVercelModel: generateText, streamText, degradation, & tenant block", async () => {
  const { mockFetch, setSyncPayload, getShippedTraces } = createMockFetch();
  setSyncPayload({
    policy: {
      degrade_after_run_cost_usd: 0.25,
      max_run_cost_usd: 1.5,
      tenant_daily_degrade_usd: 1.0,
      tenant_daily_cap_usd: 5.0,
      max_hops: 10,
      kill_on_infinite_loop: true,
      max_duplicate_calls: 2,
      model_fallback_map: { "gpt-5": "gpt-5-mini" },
    },
    period_date: "2026-12-01",
    tenants: {
      heavy_saas: { spent_today_usd: 2.5, status: "degrade", override_mode: "auto" },
      blocked_saas: { spent_today_usd: 6.0, status: "blocked", override_mode: "blocked" },
    },
  });

  const sentinel = new Brenducate({
    apiKey: "br_live_test",
    enableBackgroundSync: false,
    capturePrompts: false, // also verify metadata-only privacy redaction!
    fetch: mockFetch,
  });
  assert.equal(await sentinel.syncPoliciesNow(), true);

  const invokedModels = [];
  const makeFakeVercelModel = (modelId) => ({
    modelId,
    provider: "openai.chat",
    specificationVersion: "v2",
    async doGenerate() {
      invokedModels.push(modelId);
      return {
        text: "Secret customer invoice reply",
        usage: { inputTokens: 2000, outputTokens: 500, cachedInputTokens: 500 },
      };
    },
    async doStream() {
      invokedModels.push(modelId);
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue({ type: "text-delta", textDelta: "Hello " });
          controller.enqueue({ type: "text-delta", textDelta: "stream" });
          controller.enqueue({
            type: "finish",
            usage: { inputTokens: 3000, outputTokens: 600, cachedInputTokens: 1000 },
          });
          controller.close();
        },
      });
      return { stream };
    },
  });

  const wrappedModel = wrapVercelModel(makeFakeVercelModel("gpt-5"), {
    pulse: sentinel,
    agentId: "nextjs-copilot",
    resolveFallbackModel: (id) => makeFakeVercelModel(id),
  });

  // heavy_saas must automatically step down from gpt-5 -> gpt-5-mini on BOTH generate and stream
  await sentinel.withTenant("heavy_saas", async () => {
    const genRes = await wrappedModel.doGenerate({ prompt: "SECRET SSN 123-45-6789" });
    assert.equal(genRes.text, "Secret customer invoice reply");

    const streamRes = await wrappedModel.doStream({ prompt: "SECRET streaming prompt" });
    const reader = streamRes.stream.getReader();
    const parts = [];
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
    }
    assert.equal(parts.length, 3);
  });

  assert.deepEqual(invokedModels, ["gpt-5-mini", "gpt-5-mini"]);

  // blocked_saas must throw TenantBudgetExceededError BEFORE invoking any model
  const callsBefore = invokedModels.length;
  await assert.rejects(
    () =>
      sentinel.withTenant("blocked_saas", () =>
        wrappedModel.doGenerate({ prompt: "Should be blocked" })
      ),
    TenantBudgetExceededError
  );
  assert.equal(invokedModels.length, callsBefore);

  // Also ensure brenducateMiddleware exports cleanly for direct `wrapLanguageModel` usage
  const mw = brenducateMiddleware({ pulse: sentinel });
  assert.equal(typeof mw.wrapGenerate, "function");
  assert.equal(typeof mw.wrapStream, "function");

  await sentinel.flush();
  const traces = getShippedTraces();
  assert.equal(traces.length, 3);
  assert.equal(traces[0].status, "DEGRADED");
  assert.equal(traces[0].executed_model, "gpt-5-mini");
  assert.ok(!traces[0].prompt.includes("123-45-6789"));
  assert.ok(traces[0].prompt.toLowerCase().includes("redacted"));
  assert.equal(traces[2].status, "BUDGET_BLOCKED");
});

test("5. Duplicate tool loop breaker (<1ms), fail-open resilience, and CommonJS require parity", async () => {
  const breaker = new CircuitBreaker({
    maxHops: 10,
    killOnInfiniteLoop: true,
    maxDuplicateCalls: 2,
  });
  const state = new ExecutionState();
  state.recordHop({ breaker, toolCallStr: "sql('SELECT 1')" });
  state.recordHop({ breaker, toolCallStr: "sql('SELECT 1')" });
  assert.throws(
    () => state.recordHop({ breaker, toolCallStr: "sql('SELECT 1')" }),
    CircuitBreakerError
  );

  // Strict fail-open when backend throws network errors
  const brokenFetch = async () => {
    throw new Error("ECONNREFUSED");
  };
  const sentinel = new Brenducate({
    apiKey: "br_live_dead",
    enableBackgroundSync: false,
    fetch: brokenFetch,
  });
  assert.equal(await sentinel.syncPoliciesNow(200), false);

  const client = wrapOpenAI(
    {
      chat: {
        completions: {
          async create() {
            return {
              choices: [{ message: { content: "Still works offline" } }],
              usage: { prompt_tokens: 100, completion_tokens: 20 },
            };
          },
        },
      },
    },
    { pulse: sentinel }
  );
  const res = await client.chat.completions.create({
    model: "gpt-5",
    messages: [{ role: "user", content: "Ping" }],
  });
  assert.equal(res.choices[0].message.content, "Still works offline");
  assert.equal(await sentinel.flush(200), 1);

  // Verify CJS bundle loads cleanly via require()
  const req = createRequire(import.meta.url);
  const cjs = req("../dist/cjs/index.js");
  assert.equal(typeof cjs.Brenducate, "function");
  assert.equal(typeof cjs.wrapOpenAI, "function");
  assert.equal(typeof cjs.wrapAnthropic, "function");
  assert.equal(typeof cjs.brenducateMiddleware, "function");
});

test("6. Standalone offline mode (no apiKey): zero network calls, local step-down & client alias", async () => {
  let networkCalls = 0;
  const spyFetch = async () => {
    networkCalls += 1;
    throw new Error("Offline mode must never touch the network");
  };

  const prevEnvKey = process.env.BRENDUCATE_API_KEY;
  delete process.env.BRENDUCATE_API_KEY;
  try {
    const brenducate = new Brenducate({ fetch: spyFetch });
    assert.equal(brenducate.offline, true);
    assert.equal(brenducate.apiKey, "");
    assert.equal(await brenducate.syncPoliciesNow(), false);

    const seenModels = [];
    const openai = wrapOpenAI(
      {
        chat: {
          completions: {
            async create(params) {
              seenModels.push(params.model);
              return {
                choices: [{ message: { content: "ok" } }],
                usage: { prompt_tokens: 100000, completion_tokens: 20000 }, // ~$0.325 on gpt-5
              };
            },
          },
        },
      },
      {
        client: brenducate,
        circuitBreaker: new CircuitBreaker({
          degradeAfterCostUsd: 0.1,
          maxCostUsd: 0.4,
          maxHops: 2,
        }),
      }
    );

    await brenducate.trace(
      {
        agentId: "local-agent",
        tenantId: "local_tenant",
        circuitBreaker: new CircuitBreaker({ degradeAfterCostUsd: 0.1, maxCostUsd: 0.4, maxHops: 2 }),
      },
      async () => {
        // Step 1 uses gpt-5 (~$0.325) -> crosses $0.10 soft cap -> steps down sticky
        await openai.chat.completions.create({
          model: "gpt-5",
          messages: [{ role: "user", content: "step 1" }],
        });
        // Step 2 automatically steps down to gpt-5-mini locally
        await openai.chat.completions.create({
          model: "gpt-5",
          messages: [{ role: "user", content: "step 2" }],
        });
        // Step 3 breaches $0.40 hard cap locally
        await assert.rejects(
          () =>
            openai.chat.completions.create({
              model: "gpt-5",
              messages: [{ role: "user", content: "step 3" }],
            }),
          CircuitBreakerError
        );
      }
    );

    assert.deepEqual(seenModels, ["gpt-5", "gpt-5-mini"]);
    assert.equal(await brenducate.flush(), 0);
    assert.equal(networkCalls, 0);
  } finally {
    if (prevEnvKey !== undefined) process.env.BRENDUCATE_API_KEY = prevEnvKey;
  }
});
