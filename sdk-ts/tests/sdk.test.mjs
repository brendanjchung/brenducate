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
  assert.equal(await sentinel.flush(200), 0);
  assert.equal(sentinel._client.queuedCount, 1);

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

test("7. Loop detector: zero false positives on legitimate multi-step same-model runs (OpenAI, Anthropic, Vercel)", async () => {
  const brenducate = new Brenducate();
  const breaker = new CircuitBreaker({
    maxHops: 10,
    maxCostUsd: 5.0,
    degradeAfterCostUsd: null,
    killOnInfiniteLoop: true,
    maxDuplicateCalls: 2,
  });

  // 7a. OpenAI: 5 consecutive calls on gpt-5 (2 plain text + 3 distinct tool-call args) must NOT trip
  let oaiStep = 0;
  const oaiClient = wrapOpenAI(
    {
      chat: {
        completions: {
          async create() {
            oaiStep += 1;
            if (oaiStep <= 2) {
              return {
                choices: [{ message: { content: `Reasoning step ${oaiStep}` } }],
                usage: { prompt_tokens: 200, completion_tokens: 50 },
              };
            }
            return {
              choices: [
                {
                  message: {
                    content: null,
                    tool_calls: [
                      {
                        type: "function",
                        function: {
                          name: "query_db",
                          arguments: JSON.stringify({ row_id: oaiStep }),
                        },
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
    { client: brenducate, circuitBreaker: breaker }
  );

  await brenducate.trace({ agentId: "oai-multi", circuitBreaker: breaker }, async () => {
    for (let i = 0; i < 5; i++) {
      await oaiClient.chat.completions.create({
        model: "gpt-5",
        messages: [{ role: "user", content: `Task ${i}` }],
      });
    }
  });
  assert.equal(oaiStep, 5);

  // 7b. Anthropic: 5 consecutive calls on claude-sonnet-4-5 (including non-consecutive repeated tool calls separated by text)
  let antStep = 0;
  const antClient = wrapAnthropic(
    {
      messages: {
        async create() {
          antStep += 1;
          if (antStep === 3) {
            // Plain text progress turn breaks consecutive tool-call streak
            return {
              content: [{ type: "text", text: "Summarizing intermediate findings" }],
              usage: { input_tokens: 200, output_tokens: 50 },
            };
          }
          return {
            content: [{ type: "tool_use", name: "fetch_doc", input: { id: "same_doc" } }],
            usage: { input_tokens: 200, output_tokens: 50 },
          };
        },
      },
    },
    { client: brenducate, circuitBreaker: breaker }
  );

  await brenducate.trace({ agentId: "ant-multi", circuitBreaker: breaker }, async () => {
    // Steps 1 & 2: fetch_doc("same_doc"), Step 3: text (resets streak), Steps 4 & 5: fetch_doc("same_doc")
    for (let i = 0; i < 5; i++) {
      await antClient.messages.create({
        model: "claude-sonnet-4-5-20250929",
        max_tokens: 256,
        messages: [{ role: "user", content: `Step ${i}` }],
      });
    }
  });
  assert.equal(antStep, 5);

  // 7c. Vercel AI SDK: 5 consecutive generate calls on gpt-5 with different tool args
  let vercelStep = 0;
  const vercelModel = wrapVercelModel(
    {
      modelId: "gpt-5",
      async doGenerate() {
        vercelStep += 1;
        return {
          text: "",
          toolCalls: [{ toolName: "search_web", args: { q: `query_${vercelStep}` } }],
          usage: { inputTokens: 150, outputTokens: 40 },
        };
      },
      async doStream() {
        return { stream: new ReadableStream({ start(c) { c.close(); } }) };
      },
    },
    { client: brenducate, circuitBreaker: breaker }
  );

  await brenducate.trace({ agentId: "vercel-multi", circuitBreaker: breaker }, async () => {
    for (let i = 0; i < 5; i++) {
      await vercelModel.doGenerate({ prompt: `Step ${i}` });
    }
  });
  assert.equal(vercelStep, 5);
});

test("8. Loop detector: catches real 3x identical tool-call loops across non-stream, stream, key order, and metadata-only mode", async () => {
  const { mockFetch, getShippedTraces } = createMockFetch();
  const brenducate = new Brenducate({
    apiKey: "br_live_test",
    enableBackgroundSync: false,
    capturePrompts: false, // metadata-only: must catch loop AND never leak raw arg values
    fetch: mockFetch,
  });
  const breaker = new CircuitBreaker({
    maxHops: 10,
    maxCostUsd: 5.0,
    degradeAfterCostUsd: null,
    killOnInfiniteLoop: true,
    maxDuplicateCalls: 2,
  });

  // 8a. OpenAI non-streaming with reordered JSON keys + secret value (must match & redact)
  let oaiTurn = 0;
  const oaiClient = wrapOpenAI(
    {
      chat: {
        completions: {
          async create(params) {
            oaiTurn += 1;
            if (params.stream) {
              async function* streamGen() {
                yield {
                  choices: [
                    {
                      delta: {
                        tool_calls: [{ index: 0, function: { name: "sql_query", arguments: '{"sql":' } }],
                      },
                    },
                  ],
                };
                yield {
                  choices: [
                    {
                      delta: {
                        tool_calls: [{ index: 0, function: { arguments: '"SELECT 1"}' } }],
                      },
                    },
                  ],
                };
                yield { choices: [], usage: { prompt_tokens: 100, completion_tokens: 20 } };
              }
              return streamGen();
            }
            const args =
              oaiTurn % 2 === 0
                ? '{"b":"TOP_SECRET_SSN","a":42}'
                : '{"a":42,"b":"TOP_SECRET_SSN"}';
            return {
              choices: [
                {
                  message: {
                    content: null,
                    tool_calls: [{ type: "function", function: { name: "lookup_user", arguments: args } }],
                  },
                },
              ],
              usage: { prompt_tokens: 100, completion_tokens: 20 },
            };
          },
        },
      },
    },
    { client: brenducate, circuitBreaker: breaker }
  );

  await assert.rejects(
    () =>
      brenducate.trace({ agentId: "oai-loop", circuitBreaker: breaker }, async () => {
        for (let i = 0; i < 4; i++) {
          await oaiClient.chat.completions.create({
            model: "gpt-5",
            messages: [{ role: "user", content: `Try ${i}` }],
          });
        }
      }),
    CircuitBreakerError
  );
  assert.equal(oaiTurn, 3);

  // 8b. OpenAI streaming tool-call loop
  oaiTurn = 0;
  await assert.rejects(
    () =>
      brenducate.trace({ agentId: "oai-stream-loop", circuitBreaker: breaker }, async () => {
        for (let i = 0; i < 4; i++) {
          const stream = await oaiClient.chat.completions.create({
            model: "gpt-5",
            messages: [{ role: "user", content: `Stream try ${i}` }],
            stream: true,
          });
          for await (const _chunk of stream) {
            // drain
          }
        }
      }),
    CircuitBreakerError
  );
  assert.equal(oaiTurn, 3);

  // 8c. Anthropic SSE streaming tool_use loop
  let antTurn = 0;
  const antClient = wrapAnthropic(
    {
      messages: {
        async create() {
          antTurn += 1;
          async function* antStream() {
            yield { type: "message_start", message: { usage: { input_tokens: 100, output_tokens: 1 } } };
            yield {
              type: "content_block_start",
              index: 0,
              content_block: { type: "tool_use", name: "run_sql", input: {} },
            };
            yield {
              type: "content_block_delta",
              index: 0,
              delta: { type: "input_json_delta", partial_json: '{"q":"SELECT ' },
            };
            yield {
              type: "content_block_delta",
              index: 0,
              delta: { type: "input_json_delta", partial_json: '1"}' },
            };
            yield { type: "message_delta", usage: { output_tokens: 25 } };
          }
          return antStream();
        },
      },
    },
    { client: brenducate, circuitBreaker: breaker }
  );

  await assert.rejects(
    () =>
      brenducate.trace({ agentId: "ant-stream-loop", circuitBreaker: breaker }, async () => {
        for (let i = 0; i < 4; i++) {
          const s = await antClient.messages.create({
            model: "claude-sonnet-4-5-20250929",
            max_tokens: 256,
            messages: [{ role: "user", content: `Try ${i}` }],
            stream: true,
          });
          for await (const _ev of s) {
            // drain
          }
        }
      }),
    CircuitBreakerError
  );
  assert.equal(antTurn, 3);

  // 8d. Vercel AI SDK wrapStream tool-call loop
  let vercelTurn = 0;
  const vercelModel = wrapVercelModel(
    {
      modelId: "gpt-5",
      async doGenerate() {
        return { text: "", usage: { inputTokens: 10, outputTokens: 5 } };
      },
      async doStream() {
        vercelTurn += 1;
        const stream = new ReadableStream({
          start(controller) {
            controller.enqueue({
              type: "tool-call",
              toolCallId: `tc_${vercelTurn}`,
              toolName: "read_file",
              args: { path: "/etc/hosts" },
            });
            controller.enqueue({
              type: "finish",
              usage: { inputTokens: 100, outputTokens: 20 },
            });
            controller.close();
          },
        });
        return { stream };
      },
    },
    { client: brenducate, circuitBreaker: breaker }
  );

  await assert.rejects(
    () =>
      brenducate.trace({ agentId: "vercel-stream-loop", circuitBreaker: breaker }, async () => {
        for (let i = 0; i < 4; i++) {
          const { stream } = await vercelModel.doStream({ prompt: `Try ${i}` });
          const reader = stream.getReader();
          while (true) {
            const { done } = await reader.read();
            if (done) break;
          }
        }
      }),
    CircuitBreakerError
  );
  assert.equal(vercelTurn, 3);

  // Verify zero secret argument leakage in shipped metadata-only traces
  await brenducate.flush();
  const serialized = JSON.stringify(getShippedTraces());
  assert.ok(!serialized.includes("TOP_SECRET_SSN"), "Raw tool arguments leaked in metadata-only mode");
});

test("9. Quickstart withTenant() per-run breakers, reliable HTTP flush/retry, & piggybacked cross-worker sync", async () => {
  // 9a. Offline Quickstart using ONLY withTenant() (NO trace() wrapper) must enforce
  // Smart Degradation, duplicate tool loop interception, and maxCostUsd caps.
  const localSdk = new Brenducate();
  const seenModels = [];
  const breaker = new CircuitBreaker({
    degradeAfterCostUsd: 0.1,
    maxCostUsd: 0.38,
    maxHops: 6,
    killOnInfiniteLoop: true,
    maxDuplicateCalls: 2,
  });

  const oai = wrapOpenAI(
    {
      chat: {
        completions: {
          async create(params) {
            seenModels.push(params.model);
            return {
              choices: [
                {
                  message: {
                    content: null,
                    tool_calls: [
                      {
                        type: "function",
                        function: {
                          name: "query_db",
                          arguments: JSON.stringify({ step: seenModels.length }),
                        },
                      },
                    ],
                  },
                },
              ],
              usage: { prompt_tokens: 100_000, completion_tokens: 20_000 }, // ~$0.325 on gpt-5
            };
          },
        },
      },
    },
    { client: localSdk, circuitBreaker: breaker }
  );

  // Degrade + hard cost cap inside withTenant()
  await assert.rejects(
    () =>
      localSdk.withTenant("acme_quickstart", async () => {
        await oai.chat.completions.create({
          model: "gpt-5",
          messages: [{ role: "user", content: "step 1" }],
        });
        await oai.chat.completions.create({
          model: "gpt-5",
          messages: [{ role: "user", content: "step 2" }],
        });
        await oai.chat.completions.create({
          model: "gpt-5",
          messages: [{ role: "user", content: "step 3" }],
        });
      }),
    CircuitBreakerError
  );
  assert.deepEqual(seenModels, ["gpt-5", "gpt-5-mini"]);

  // Duplicate tool loop inside Vercel wrapVercelModel + withTenant() (without trace())
  let stuckCalls = 0;
  const stuckVercel = wrapVercelModel(
    {
      modelId: "gpt-5",
      async doGenerate() {
        stuckCalls += 1;
        return {
          text: "",
          toolCalls: [{ toolName: "fetch_row", args: { id: 99 } }],
          usage: { inputTokens: 100, outputTokens: 20 },
        };
      },
      async doStream() {
        return { stream: new ReadableStream({ start(c) { c.close(); } }) };
      },
    },
    {
      client: localSdk,
      circuitBreaker: new CircuitBreaker({
        degradeAfterCostUsd: null,
        maxCostUsd: 5.0,
        maxHops: 10,
        killOnInfiniteLoop: true,
        maxDuplicateCalls: 2,
      }),
    }
  );

  await assert.rejects(
    () =>
      localSdk.withTenant("acme_loop", async () => {
        for (let i = 0; i < 4; i++) {
          await stuckVercel.doGenerate({ prompt: `Try ${i}` });
        }
      }),
    CircuitBreakerError
  );
  assert.equal(stuckCalls, 3);

  // 9b. Reliable flush() retries on 503, drops/warns on 402, & applies piggybacked tenant sync on 202
  let mode = "503";
  const mockFetch = async (url) => {
    if (String(url).endsWith("/v1/policies/sync")) {
      return new Response(
        JSON.stringify({
          policy: {
            tenant_daily_degrade_usd: 5.0,
            tenant_daily_cap_usd: 25.0,
          },
          tenants: {},
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    }
    if (mode === "503") {
      return new Response("upstream down", { status: 503 });
    }
    if (mode === "402") {
      return new Response(JSON.stringify({ detail: "Plan tenant limit" }), {
        status: 402,
        headers: { "content-type": "application/json" },
      });
    }
    return new Response(
      JSON.stringify({
        status: "accepted",
        policy: {
          tenant_daily_degrade_usd: 5.0,
          tenant_daily_cap_usd: 25.0,
        },
        tenants: {
          shared_tenant: {
            spent_today_usd: 30.0,
            status: "blocked",
            override_mode: "auto",
          },
        },
      }),
      { status: 202, headers: { "content-type": "application/json" } }
    );
  };

  const worker = new Brenducate({
    apiKey: "br_live_worker",
    enableBackgroundSync: false,
    fetch: mockFetch,
  });
  await worker.syncPoliciesNow();

  const wClient = wrapOpenAI(
    {
      chat: {
        completions: {
          async create() {
            return {
              choices: [{ message: { content: "ok" } }],
              usage: { prompt_tokens: 100, completion_tokens: 20 },
            };
          },
        },
      },
    },
    { client: worker }
  );

  await worker.withTenant("shared_tenant", () =>
    wClient.chat.completions.create({
      model: "gpt-5",
      messages: [{ role: "user", content: "hi" }],
    })
  );

  // 503 must NOT drop queue or count as flushed
  assert.equal(await worker.flush(500), 0);
  assert.equal(worker._client.queuedCount, 1);

  // 202 succeeds, drains queue, and piggybacked tenants state blocks next call immediately
  mode = "202";
  assert.equal(await worker.flush(500), 1);
  assert.equal(worker._client.queuedCount, 0);

  await assert.rejects(
    () =>
      worker.withTenant("shared_tenant", () =>
        wClient.chat.completions.create({
          model: "gpt-5",
          messages: [{ role: "user", content: "should block via piggyback" }],
        })
      ),
    TenantBudgetExceededError
  );

  // 402 returns 0 flushed and does not leave unsendable payload stuck in queue
  await worker.withTenant("other_tenant", () =>
    wClient.chat.completions.create({
      model: "gpt-5",
      messages: [{ role: "user", content: "plan capped" }],
    })
  );
  mode = "402";
  const origWarn = console.warn;
  const warnings = [];
  console.warn = (...args) => warnings.push(args.join(" "));
  try {
    assert.equal(await worker.flush(500), 0);
  } finally {
    console.warn = origWarn;
  }
  assert.equal(worker._client.queuedCount, 0);
  assert.ok(warnings.some((w) => w.includes("HTTP 402")));
});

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
    seenEventIds.push(payload.event_id);
    if (ingestMode === "503") {
      return new Response("temporary outage", { status: 503 });
    }
    serverTodaySpend += Number(payload.cost_usd || 0);
    return new Response(
      JSON.stringify({
        status: "accepted",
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
  // Drain one at a time or batch: wait, 2 traces queued -> batch endpoint!
  // Let's verify both single-retry and batch-retry preserve exact original event_id
  // First pop the $0 BUDGET_BLOCKED trace? No, let's check both in batch payload!
  const batchSeen = [];
  const origMock = sentinel._client["fetchImpl"];
  sentinel._client["fetchImpl"] = async (url, init = {}) => {
    if (String(url).endsWith("/v1/telemetry/traces/batch")) {
      const b = JSON.parse(init.body);
      for (const t of b.traces) batchSeen.push(t.event_id);
      for (const t of b.traces) serverTodaySpend += Number(t.cost_usd || 0);
      return new Response(
        JSON.stringify({
          accepted: b.traces.length,
          period_date: syncDate,
          policy: { tenant_daily_degrade_usd: 0.1, tenant_daily_cap_usd: 0.25 },
          tenants: {
            sticky_tenant: {
              spent_today_usd: Number(serverTodaySpend.toFixed(6)),
              status: "blocked",
              override_mode: "auto",
            },
          },
        }),
        { status: 202, headers: { "content-type": "application/json" } }
      );
    }
    return origMock(url, init);
  };

  assert.equal(await sentinel.flush(500), 2);
  // Retried trace #1 MUST carry the exact same event_id as the failed 503 attempt!
  assert.equal(batchSeen[0], seenEventIds[0]);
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
