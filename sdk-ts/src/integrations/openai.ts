/**
 * Brenducate TypeScript SDK — OpenAI JS/TS Client Auto-Instrumentation
 *
 * Wraps `openai` SDK v4/v5 clients across:
 *   - `client.chat.completions.create(...)` (non-streaming & streaming)
 *   - `client.responses.create(...)` (non-streaming & streaming)
 *
 * Automatically injects `stream_options: { include_usage: true }` on Chat Completions
 * streams, calculates exact cached & reasoning tokens, enforces same-family Smart Degradation
 * and per-tenant caps in <1ms, and strictly fails open on internal errors.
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
  extractOpenAIUsage,
} from "../pricing.js";
import {
  formatToolCallSignature,
  ToolCallDescriptor,
} from "../toolFingerprint.js";

export interface WrapOpenAIOptions {
  /** Brenducate instance. Omit to run 100% locally/offline with zero network calls. */
  client?: Brenducate;
  /** @deprecated Backward-compatible alias for `client`. */
  pulse?: Brenducate;
  agentId?: string;
  tenantId?: string;
  circuitBreaker?: CircuitBreaker;
}

function extractTenantHeader(
  params: Record<string, unknown>,
  requestOptions: Record<string, unknown> | undefined,
  defaultTenant?: string
): { tenantId: string; cleanedOptions?: Record<string, unknown> } {
  let cleanedOptions = requestOptions;

  // Check requestOptions.headers (standard OpenAI JS v4/v5 second argument)
  if (requestOptions && typeof requestOptions.headers === "object" && requestOptions.headers) {
    const hdrs = { ...(requestOptions.headers as Record<string, unknown>) };
    for (const k of Object.keys(hdrs)) {
      if (k.toLowerCase() === "x-brenducate-tenant") {
        const val = String(hdrs[k] ?? "").trim();
        delete hdrs[k];
        cleanedOptions = { ...requestOptions, headers: hdrs };
        if (val) return { tenantId: val, cleanedOptions };
      }
    }
  }

  // Also check params.extra_headers for parity with Python
  if (params.extra_headers && typeof params.extra_headers === "object") {
    const hdrs = { ...(params.extra_headers as Record<string, unknown>) };
    for (const k of Object.keys(hdrs)) {
      if (k.toLowerCase() === "x-brenducate-tenant") {
        const val = String(hdrs[k] ?? "").trim();
        delete hdrs[k];
        params.extra_headers = hdrs;
        if (val) return { tenantId: val, cleanedOptions };
      }
    }
  }

  return {
    tenantId: Brenducate.getCurrentTenantId() ?? defaultTenant ?? "default",
    cleanedOptions,
  };
}

function extractPromptPreview(params: Record<string, unknown>): string {
  const messages = params.messages;
  if (Array.isArray(messages) && messages.length > 0) {
    const last = messages[messages.length - 1] as Record<string, unknown> | undefined;
    const content = last?.content;
    if (Array.isArray(content)) {
      return content
        .map((p) => (typeof p === "object" && p ? String((p as Record<string, unknown>).text ?? "") : ""))
        .filter(Boolean)
        .join(" ")
        .slice(0, 500);
    }
    return String(content ?? "").slice(0, 500);
  }
  const input = params.input;
  if (typeof input === "string") return input.slice(0, 500);
  if (Array.isArray(input) && input.length > 0) {
    const last = input[input.length - 1];
    if (typeof last === "object" && last) {
      return String((last as Record<string, unknown>).content ?? JSON.stringify(last)).slice(0, 500);
    }
    return String(last ?? "").slice(0, 500);
  }
  return "";
}

function extractResponsePreview(response: unknown): string {
  if (!response || typeof response !== "object") return "";
  const r = response as Record<string, unknown>;
  if (Array.isArray(r.choices) && r.choices.length > 0) {
    const msg = (r.choices[0] as Record<string, unknown>)?.message as
      | Record<string, unknown>
      | undefined;
    return String(msg?.content ?? "").slice(0, 300);
  }
  if (typeof r.output_text === "string") {
    return r.output_text.slice(0, 300);
  }
  return "";
}

function extractOpenAIToolCalls(response: unknown): ToolCallDescriptor[] {
  if (!response || typeof response !== "object") return [];
  const r = response as Record<string, unknown>;
  const calls: ToolCallDescriptor[] = [];

  // Chat Completions: choices[0].message.tool_calls / legacy function_call
  if (Array.isArray(r.choices) && r.choices.length > 0) {
    const msg = (r.choices[0] as Record<string, unknown>)?.message as
      | Record<string, unknown>
      | undefined;
    if (msg && Array.isArray(msg.tool_calls)) {
      for (const tc of msg.tool_calls) {
        if (!tc || typeof tc !== "object") continue;
        const item = tc as Record<string, unknown>;
        const fn = item.function as Record<string, unknown> | undefined;
        if (fn && typeof fn.name === "string") {
          calls.push({ name: fn.name, args: fn.arguments ?? "" });
          continue;
        }
        const custom = item.custom as Record<string, unknown> | undefined;
        if (custom && typeof custom.name === "string") {
          calls.push({ name: custom.name, args: custom.input ?? "" });
        }
      }
    } else if (msg && msg.function_call && typeof msg.function_call === "object") {
      const fn = msg.function_call as Record<string, unknown>;
      if (typeof fn.name === "string") {
        calls.push({ name: fn.name, args: fn.arguments ?? "" });
      }
    }
  }

  // Responses API: output items with type === "function_call" or "custom_tool_call"
  if (Array.isArray(r.output)) {
    for (const item of r.output) {
      if (!item || typeof item !== "object") continue;
      const obj = item as Record<string, unknown>;
      if (obj.type === "function_call" && typeof obj.name === "string") {
        calls.push({ name: obj.name, args: obj.arguments ?? "" });
      } else if (obj.type === "custom_tool_call" && typeof obj.name === "string") {
        calls.push({ name: obj.name, args: obj.input ?? "" });
      }
    }
  }

  return calls;
}

interface PreparedOpenAICall {
  callParams: Record<string, unknown>;
  cleanedOptions?: Record<string, unknown>;
  tenantId: string;
  requestedModel: string;
  executedModel: string;
  wasDegraded: boolean;
  promptStr: string;
  ctx?: TraceContext;
  runState?: ExecutionState;
  effectiveBreaker: CircuitBreaker;
}

function prepareOpenAICall(
  pulse: Brenducate,
  breaker: CircuitBreaker,
  defaultTenant: string | undefined,
  rawParams: Record<string, unknown>,
  requestOptions: Record<string, unknown> | undefined,
  injectStreamUsage: boolean
): PreparedOpenAICall {
  const callParams: Record<string, unknown> = { ...rawParams };
  const { tenantId, cleanedOptions } = extractTenantHeader(
    callParams,
    requestOptions,
    defaultTenant
  );
  const requestedModel = String(callParams.model ?? "gpt-5");
  const promptStr = extractPromptPreview(callParams);
  const ctx = Brenducate.getCurrentContext();
  const runState = ctx?.state ?? Brenducate.getCurrentTenantRunState();
  const effectiveBreaker = pulse._client.policyStore.resolveBreaker(
    ctx?.breaker ?? breaker
  );
  if (ctx) ctx.breaker = effectiveBreaker;

  // 1. Check synced per-tenant daily cap / manual block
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

  // 2. Check active run hard limits (supports both trace() and withTenant())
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

  // 3. Determine executedModel via sticky same-family Smart Degradation
  let executedModel = requestedModel;
  let wasDegraded = false;

  if (runState?.degradedModel) {
    executedModel = runState.degradedModel;
    wasDegraded = executedModel.toLowerCase() !== requestedModel.toLowerCase();
  } else if (runState) {
    const stepDown = runState.maybeActivateDegradation(requestedModel, effectiveBreaker);
    if (stepDown) {
      executedModel = stepDown;
      wasDegraded = true;
    }
  }

  if (!wasDegraded && decision.action === "degrade" && decision.targetModel) {
    executedModel = decision.targetModel;
    wasDegraded = executedModel.toLowerCase() !== requestedModel.toLowerCase();
    if (runState && wasDegraded) {
      runState.degradedModel = executedModel;
      runState.wasDegraded = true;
      runState.addStep(
        "degrade",
        "Tenant Soft Cap Degradation",
        decision.reason ?? `Stepping down ${requestedModel} -> ${executedModel}`
      );
    }
  }

  if (wasDegraded) {
    callParams.model = executedModel;
  }

  // 4. Auto-inject stream_options: { include_usage: true } for chat.completions streams
  if (injectStreamUsage && callParams.stream === true) {
    const existing =
      callParams.stream_options && typeof callParams.stream_options === "object"
        ? (callParams.stream_options as Record<string, unknown>)
        : {};
    callParams.stream_options = { ...existing, include_usage: true };
  }

  return {
    callParams,
    cleanedOptions,
    tenantId,
    requestedModel,
    executedModel,
    wasDegraded,
    promptStr,
    ctx,
    runState: ctx ? undefined : runState,
    effectiveBreaker,
  };
}

function recordOpenAIResult(params: {
  pulse: Brenducate;
  agentId: string;
  tenantId: string;
  requestedModel: string;
  executedModel: string;
  wasDegraded: boolean;
  promptStr: string;
  contentPreview: string;
  usageObj: unknown;
  latencyMs: number;
  ctx?: TraceContext;
  runState?: ExecutionState;
  effectiveBreaker: CircuitBreaker;
  apiLabel: string;
  toolCalls?: ToolCallDescriptor[];
}): void {
  const usage = extractOpenAIUsage(params.usageObj);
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
      title: `OpenAI (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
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
      `OpenAI Response (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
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
          title: `OpenAI (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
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

function wrapAsyncStream(
  rawStream: AsyncIterable<unknown>,
  onComplete: (
    usageObj: unknown,
    preview: string,
    toolCalls: ToolCallDescriptor[]
  ) => void
): AsyncIterable<unknown> {
  let capturedUsage: unknown = null;
  const textChunks: string[] = [];
  const deltaToolCalls = new Map<number, { name: string; args: string }>();
  let responseToolCalls: ToolCallDescriptor[] = [];
  const itemDoneToolCalls: ToolCallDescriptor[] = [];
  let recorded = false;

  const finalize = () => {
    if (recorded) return;
    recorded = true;
    const collected: ToolCallDescriptor[] = [];
    if (deltaToolCalls.size > 0) {
      const sortedKeys = Array.from(deltaToolCalls.keys()).sort((a, b) => a - b);
      for (const idx of sortedKeys) {
        const entry = deltaToolCalls.get(idx);
        if (entry && entry.name) {
          collected.push({ name: entry.name, args: entry.args });
        }
      }
    } else if (responseToolCalls.length > 0) {
      collected.push(...responseToolCalls);
    } else if (itemDoneToolCalls.length > 0) {
      collected.push(...itemDoneToolCalls);
    }
    try {
      onComplete(capturedUsage, textChunks.join("").slice(0, 300), collected);
    } catch (err) {
      if (err instanceof CircuitBreakerError) throw err;
    }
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
          const chunk = res.value as Record<string, unknown> | null;
          if (chunk && typeof chunk === "object") {
            if (chunk.usage) capturedUsage = chunk.usage;
            if (chunk.response && typeof chunk.response === "object") {
              const respObj = chunk.response as Record<string, unknown>;
              if (respObj.usage) capturedUsage = respObj.usage;
              if (chunk.type === "response.completed") {
                const extracted = extractOpenAIToolCalls(respObj);
                if (extracted.length > 0) responseToolCalls = extracted;
              }
            }
            if (
              chunk.type === "response.output_item.done" &&
              chunk.item &&
              typeof chunk.item === "object"
            ) {
              const item = chunk.item as Record<string, unknown>;
              if (item.type === "function_call" && typeof item.name === "string") {
                itemDoneToolCalls.push({ name: item.name, args: item.arguments ?? "" });
              } else if (item.type === "custom_tool_call" && typeof item.name === "string") {
                itemDoneToolCalls.push({ name: item.name, args: item.input ?? "" });
              }
            }
            if (Array.isArray(chunk.choices) && chunk.choices.length > 0) {
              const delta = (chunk.choices[0] as Record<string, unknown>)?.delta as
                | Record<string, unknown>
                | undefined;
              if (typeof delta?.content === "string" && textChunks.length < 40) {
                textChunks.push(delta.content);
              }
              if (Array.isArray(delta?.tool_calls)) {
                for (const rawTc of delta.tool_calls) {
                  if (!rawTc || typeof rawTc !== "object") continue;
                  const tc = rawTc as Record<string, unknown>;
                  const idx = typeof tc.index === "number" ? tc.index : deltaToolCalls.size;
                  const existing = deltaToolCalls.get(idx) ?? { name: "", args: "" };
                  const fn = tc.function as Record<string, unknown> | undefined;
                  if (fn) {
                    if (typeof fn.name === "string") existing.name += fn.name;
                    if (typeof fn.arguments === "string") existing.args += fn.arguments;
                  }
                  deltaToolCalls.set(idx, existing);
                }
              }
            } else if (typeof chunk.delta === "string" && textChunks.length < 40) {
              textChunks.push(chunk.delta);
            }
          }
          return res;
        },
        async return(val?: unknown) {
          finalize();
          return inner.return ? inner.return(val) : { value: val, done: true };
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
 * Wrap an OpenAI JS/TS client (`new OpenAI()`) with in-process Brenducate guardrails.
 */
export function wrapOpenAI<T extends Record<string, any>>(
  client: T,
  options: WrapOpenAIOptions = {}
): T {
  const pulse = options.client ?? options.pulse ?? new Brenducate();
  const agentId = options.agentId ?? "openai-agent";
  const defaultTenant = options.tenantId;
  const breaker = options.circuitBreaker ?? new CircuitBreaker();

  const makeWrappedCreate = (
    targetObj: Record<string, any>,
    origCreate: (...args: any[]) => Promise<any>,
    apiLabel: string,
    injectStreamUsage: boolean
  ) => {
    return async function wrappedCreate(
      params: Record<string, unknown>,
      reqOptions?: Record<string, unknown>
    ): Promise<any> {
      let prepared: PreparedOpenAICall;
      try {
        prepared = prepareOpenAICall(
          pulse,
          breaker,
          defaultTenant,
          params ?? {},
          reqOptions,
          injectStreamUsage
        );
      } catch (err) {
        if (err instanceof CircuitBreakerError) {
          // Ship a blocked trace when outside an active trace() block
          if (!Brenducate.getCurrentContext()) {
            const state = new ExecutionState({
              hops: 0,
              originalModel: String(params?.model ?? "gpt-5"),
              executedModel: String(params?.model ?? "gpt-5"),
            });
            state.addStep("guardrail", "Guardrail Blocked Request", err.reason);
            pulse._shipTrace({
              agentId,
              tenantId: err.tenantId,
              originalModel: String(params?.model ?? "gpt-5"),
              executedModel: String(params?.model ?? "gpt-5"),
              wasDegraded: false,
              prompt: pulse.redactText(extractPromptPreview(params ?? {})),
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
          throw err;
        }
        // Strict fail-open on unexpected SDK internal error
        return reqOptions !== undefined
          ? origCreate.call(targetObj, params, reqOptions)
          : origCreate.call(targetObj, params);
      }

      const startMs = Date.now();
      const response =
        prepared.cleanedOptions !== undefined
          ? await origCreate.call(targetObj, prepared.callParams, prepared.cleanedOptions)
          : await origCreate.call(targetObj, prepared.callParams);

      if (
        prepared.callParams.stream === true &&
        response &&
        typeof response[Symbol.asyncIterator] === "function"
      ) {
        return wrapAsyncStream(response, (usageObj, preview, toolCalls) => {
          recordOpenAIResult({
            pulse,
            agentId,
            tenantId: prepared.tenantId,
            requestedModel: prepared.requestedModel,
            executedModel: prepared.executedModel,
            wasDegraded: prepared.wasDegraded,
            promptStr: prepared.promptStr,
            contentPreview: preview,
            usageObj,
            latencyMs: Math.max(0, Date.now() - startMs),
            ctx: prepared.ctx,
            runState: prepared.runState,
            effectiveBreaker: prepared.effectiveBreaker,
            apiLabel,
            toolCalls,
          });
        });
      }

      try {
        recordOpenAIResult({
          pulse,
          agentId,
          tenantId: prepared.tenantId,
          requestedModel: prepared.requestedModel,
          executedModel: prepared.executedModel,
          wasDegraded: prepared.wasDegraded,
          promptStr: prepared.promptStr,
          contentPreview: extractResponsePreview(response),
          usageObj: (response as Record<string, unknown>)?.usage,
          latencyMs: Math.max(0, Date.now() - startMs),
          ctx: prepared.ctx,
          runState: prepared.runState,
          effectiveBreaker: prepared.effectiveBreaker,
          apiLabel,
          toolCalls: extractOpenAIToolCalls(response),
        });
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
        // Fail-open on telemetry recording error
      }

      return response;
    };
  };

  if (client?.chat?.completions && typeof client.chat.completions.create === "function") {
    const orig = client.chat.completions.create;
    client.chat.completions.create = makeWrappedCreate(
      client.chat.completions,
      orig,
      "chat.completions.create",
      true
    );
  }

  if (client?.responses && typeof client.responses.create === "function") {
    const orig = client.responses.create;
    client.responses.create = makeWrappedCreate(
      client.responses,
      orig,
      "responses.create",
      false
    );
  }

  return client;
}
