/**
 * Brenducate TypeScript SDK — Anthropic JS/TS Client Auto-Instrumentation
 *
 * Wraps `@anthropic-ai/sdk` clients across:
 *   - `client.messages.create(...)` (non-streaming & `stream: true`)
 *   - `client.messages.stream(...)` (MessageStream helper with `.finalMessage()` & async iteration)
 *
 * Accurately tracks Anthropic additive prompt caching buckets
 * (`input_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`)
 * and performs same-family step-downs (`claude-sonnet-4-5` -> `claude-haiku-4-5-20251001`).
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
  extractAnthropicUsage,
} from "../pricing.js";
import {
  formatToolCallSignature,
  ToolCallDescriptor,
} from "../toolFingerprint.js";

export interface WrapAnthropicOptions {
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

  return {
    tenantId: Brenducate.getCurrentTenantId() ?? defaultTenant ?? "default",
    cleanedOptions,
  };
}

function extractAnthropicPrompt(params: Record<string, unknown>): string {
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
  return "";
}

function extractAnthropicPreview(response: unknown): string {
  if (!response || typeof response !== "object") return "";
  const content = (response as Record<string, unknown>).content;
  if (Array.isArray(content)) {
    return content
      .map((b) => (typeof b === "object" && b ? String((b as Record<string, unknown>).text ?? "") : ""))
      .filter(Boolean)
      .join(" ")
      .slice(0, 300);
  }
  return "";
}

function extractAnthropicToolCalls(response: unknown): ToolCallDescriptor[] {
  if (!response || typeof response !== "object") return [];
  const content = (response as Record<string, unknown>).content;
  if (!Array.isArray(content)) return [];
  const calls: ToolCallDescriptor[] = [];
  for (const block of content) {
    if (!block || typeof block !== "object") continue;
    const b = block as Record<string, unknown>;
    if (b.type === "tool_use" && typeof b.name === "string") {
      calls.push({ name: b.name, args: b.input ?? {} });
    }
  }
  return calls;
}

interface PreparedAnthropicCall {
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

function prepareAnthropicCall(
  pulse: Brenducate,
  breaker: CircuitBreaker,
  defaultTenant: string | undefined,
  rawParams: Record<string, unknown>,
  requestOptions: Record<string, unknown> | undefined
): PreparedAnthropicCall {
  const callParams: Record<string, unknown> = { ...rawParams };
  const { tenantId, cleanedOptions } = extractTenantHeader(
    callParams,
    requestOptions,
    defaultTenant
  );
  const requestedModel = String(callParams.model ?? "claude-sonnet-4-5-20250929");
  const promptStr = extractAnthropicPrompt(callParams);
  const ctx = Brenducate.getCurrentContext();
  const runState = ctx?.state ?? Brenducate.getCurrentTenantRunState();
  const effectiveBreaker = pulse._client.policyStore.resolveBreaker(
    ctx?.breaker ?? breaker
  );
  if (ctx) ctx.breaker = effectiveBreaker;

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

function recordAnthropicResult(params: {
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
  toolCalls?: ToolCallDescriptor[];
}): void {
  const usage = extractAnthropicUsage(params.usageObj);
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
      reasoningTokens: 0,
      costUsd: cost,
      savedCostUsd: savings,
      toolCallStr,
      stepType: params.wasDegraded ? "degrade" : "tool",
      title: `Anthropic (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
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
      costUsd: cost,
      savedCostUsd: savings,
      originalModel: params.requestedModel,
      executedModel: params.executedModel,
      wasDegraded: params.wasDegraded,
    });
    state.addStep("thought", "User Prompt", safePrompt);
    state.addStep(
      params.wasDegraded ? "degrade" : "final",
      `Anthropic Response (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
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
          reasoningTokens: 0,
          costUsd: cost,
          savedCostUsd: savings,
          toolCallStr,
          stepType: params.wasDegraded ? "degrade" : "tool",
          title: `Anthropic (${params.executedModel})${params.wasDegraded ? " [Degraded]" : ""}`,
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

function wrapAnthropicEventStream(
  rawStream: AsyncIterable<unknown>,
  onComplete: (
    usageObj: Record<string, number>,
    preview: string,
    toolCalls: ToolCallDescriptor[]
  ) => void
): AsyncIterable<unknown> {
  const usage: Record<string, number> = {
    input_tokens: 0,
    cache_read_input_tokens: 0,
    cache_creation_input_tokens: 0,
    output_tokens: 0,
  };
  const textChunks: string[] = [];
  const toolBlocks = new Map<
    number,
    { name: string; partialJson: string; initialInput?: unknown }
  >();
  let recorded = false;

  const finalize = () => {
    if (recorded) return;
    recorded = true;
    const collected: ToolCallDescriptor[] = [];
    const sortedIndices = Array.from(toolBlocks.keys()).sort((a, b) => a - b);
    for (const idx of sortedIndices) {
      const blk = toolBlocks.get(idx);
      if (blk && blk.name) {
        collected.push({
          name: blk.name,
          args: blk.partialJson.length > 0 ? blk.partialJson : (blk.initialInput ?? {}),
        });
      }
    }
    try {
      onComplete(usage, textChunks.join("").slice(0, 300), collected);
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
          const ev = res.value as Record<string, unknown> | null;
          if (ev && typeof ev === "object") {
            if (ev.type === "message_start" && ev.message && typeof ev.message === "object") {
              const u = (ev.message as Record<string, unknown>).usage as
                | Record<string, unknown>
                | undefined;
              if (u) {
                usage.input_tokens = Number(u.input_tokens ?? usage.input_tokens);
                usage.cache_read_input_tokens = Number(
                  u.cache_read_input_tokens ?? usage.cache_read_input_tokens
                );
                usage.cache_creation_input_tokens = Number(
                  u.cache_creation_input_tokens ?? usage.cache_creation_input_tokens
                );
                usage.output_tokens = Number(u.output_tokens ?? usage.output_tokens);
              }
            } else if (ev.type === "message_delta" && ev.usage && typeof ev.usage === "object") {
              const u = ev.usage as Record<string, unknown>;
              if (u.output_tokens !== undefined) {
                usage.output_tokens = Number(u.output_tokens);
              }
            } else if (
              ev.type === "content_block_start" &&
              ev.content_block &&
              typeof ev.content_block === "object"
            ) {
              const cb = ev.content_block as Record<string, unknown>;
              if (cb.type === "tool_use" && typeof cb.name === "string") {
                const idx = typeof ev.index === "number" ? ev.index : toolBlocks.size;
                toolBlocks.set(idx, {
                  name: cb.name,
                  partialJson: "",
                  initialInput: cb.input,
                });
              }
            } else if (
              ev.type === "content_block_delta" &&
              ev.delta &&
              typeof ev.delta === "object"
            ) {
              const delta = ev.delta as Record<string, unknown>;
              if (typeof delta.text === "string" && textChunks.length < 40) {
                textChunks.push(delta.text);
              } else if (
                delta.type === "input_json_delta" &&
                typeof delta.partial_json === "string"
              ) {
                const idx = typeof ev.index === "number" ? ev.index : toolBlocks.size - 1;
                const existing = toolBlocks.get(idx);
                if (existing) {
                  existing.partialJson += delta.partial_json;
                }
              }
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
 * Wrap an Anthropic JS/TS client (`new Anthropic()`) with in-process Brenducate guardrails.
 */
export function wrapAnthropic<T extends Record<string, any>>(
  client: T,
  options: WrapAnthropicOptions = {}
): T {
  const pulse = options.client ?? options.pulse ?? new Brenducate();
  const agentId = options.agentId ?? "anthropic-agent";
  const defaultTenant = options.tenantId;
  const breaker = options.circuitBreaker ?? new CircuitBreaker();

  const shipBlockedIfStandalone = (
    err: CircuitBreakerError,
    params: Record<string, unknown>
  ) => {
    if (Brenducate.getCurrentContext()) return;
    const model = String(params?.model ?? "claude-sonnet-4-5-20250929");
    const state = new ExecutionState({
      hops: 0,
      originalModel: model,
      executedModel: model,
    });
    state.addStep("guardrail", "Guardrail Blocked Request", err.reason);
    pulse._shipTrace({
      agentId,
      tenantId: err.tenantId,
      originalModel: model,
      executedModel: model,
      wasDegraded: false,
      prompt: pulse.redactText(extractAnthropicPrompt(params)),
      state,
      status:
        err instanceof TenantBudgetExceededError ? "BUDGET_BLOCKED" : "CIRCUIT_KILLED",
      latencyMs: 0,
      guardrailReason: err.reason,
      circuitTripped: true,
    });
  };

  if (client?.messages && typeof client.messages.create === "function") {
    const origCreate = client.messages.create;
    client.messages.create = async function wrappedCreate(
      params: Record<string, unknown>,
      reqOptions?: Record<string, unknown>
    ): Promise<any> {
      let prepared: PreparedAnthropicCall;
      try {
        prepared = prepareAnthropicCall(
          pulse,
          breaker,
          defaultTenant,
          params ?? {},
          reqOptions
        );
      } catch (err) {
        if (err instanceof CircuitBreakerError) {
          shipBlockedIfStandalone(err, params ?? {});
          throw err;
        }
        return reqOptions !== undefined
          ? origCreate.call(client.messages, params, reqOptions)
          : origCreate.call(client.messages, params);
      }

      const startMs = Date.now();
      const response =
        prepared.cleanedOptions !== undefined
          ? await origCreate.call(
              client.messages,
              prepared.callParams,
              prepared.cleanedOptions
            )
          : await origCreate.call(client.messages, prepared.callParams);

      if (
        prepared.callParams.stream === true &&
        response &&
        typeof response[Symbol.asyncIterator] === "function"
      ) {
        return wrapAnthropicEventStream(response, (usageObj, preview, toolCalls) => {
          recordAnthropicResult({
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
            toolCalls,
          });
        });
      }

      try {
        recordAnthropicResult({
          pulse,
          agentId,
          tenantId: prepared.tenantId,
          requestedModel: prepared.requestedModel,
          executedModel: prepared.executedModel,
          wasDegraded: prepared.wasDegraded,
          promptStr: prepared.promptStr,
          contentPreview: extractAnthropicPreview(response),
          usageObj: (response as Record<string, unknown>)?.usage,
          latencyMs: Math.max(0, Date.now() - startMs),
          ctx: prepared.ctx,
          runState: prepared.runState,
          effectiveBreaker: prepared.effectiveBreaker,
          toolCalls: extractAnthropicToolCalls(response),
        });
      } catch (err) {
        if (err instanceof CircuitBreakerError) throw err;
      }

      return response;
    };
  }

  if (client?.messages && typeof client.messages.stream === "function") {
    const origStream = client.messages.stream;
    client.messages.stream = function wrappedStream(
      params: Record<string, unknown>,
      reqOptions?: Record<string, unknown>
    ): any {
      let prepared: PreparedAnthropicCall;
      try {
        prepared = prepareAnthropicCall(
          pulse,
          breaker,
          defaultTenant,
          params ?? {},
          reqOptions
        );
      } catch (err) {
        if (err instanceof CircuitBreakerError) {
          shipBlockedIfStandalone(err, params ?? {});
          throw err;
        }
        return reqOptions !== undefined
          ? origStream.call(client.messages, params, reqOptions)
          : origStream.call(client.messages, params);
      }

      const startMs = Date.now();
      const msgStream =
        prepared.cleanedOptions !== undefined
          ? origStream.call(
              client.messages,
              prepared.callParams,
              prepared.cleanedOptions
            )
          : origStream.call(client.messages, prepared.callParams);

      let recorded = false;
      const recordOnce = (finalMsg: unknown) => {
        if (recorded || !finalMsg) return;
        recorded = true;
        try {
          recordAnthropicResult({
            pulse,
            agentId,
            tenantId: prepared.tenantId,
            requestedModel: prepared.requestedModel,
            executedModel: prepared.executedModel,
            wasDegraded: prepared.wasDegraded,
            promptStr: prepared.promptStr,
            contentPreview: extractAnthropicPreview(finalMsg),
            usageObj: (finalMsg as Record<string, unknown>)?.usage,
            latencyMs: Math.max(0, Date.now() - startMs),
            ctx: prepared.ctx,
            runState: prepared.runState,
            effectiveBreaker: prepared.effectiveBreaker,
            toolCalls: extractAnthropicToolCalls(finalMsg),
          });
        } catch (err) {
          if (err instanceof CircuitBreakerError) throw err;
        }
      };

      if (msgStream && typeof msgStream.finalMessage === "function") {
        // Hook passive completion without breaking caller's usage of `.finalMessage()` or async iterator
        const origFinal = msgStream.finalMessage.bind(msgStream);
        msgStream.finalMessage = async () => {
          const msg = await origFinal();
          recordOnce(msg);
          return msg;
        };
        if (typeof msgStream.on === "function") {
          msgStream.on("finalMessage", (msg: unknown) => recordOnce(msg));
        }
      }

      return msgStream;
    };
  }

  return client;
}
