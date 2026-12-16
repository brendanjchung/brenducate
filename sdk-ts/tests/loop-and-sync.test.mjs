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

