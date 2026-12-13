/**
 * Brenducate TypeScript / Next.js SDK
 *
 * In-process margin guardrails for OpenAI, Anthropic, and Vercel AI SDK:
 *   - Per-tenant spend attribution & daily hard caps
 *   - Same-family Smart Degradation (gpt-5 -> gpt-5-mini, claude-sonnet-4-5 -> claude-haiku-4-5)
 *   - Sub-millisecond infinite tool loop interception (<1ms)
 *   - Zero proxy latency, zero runtime dependencies, fail-open by design
 */

export {
  Brenducate,
  type BrenducateOptions,
  type RecordStepOptions,
  type ResolvedModelResult,
  type TraceContext,
  type TraceRunOptions,
} from "./monitor.js";

export {
  CircuitBreaker,
  CircuitBreakerError,
  CircuitBreakerException,
  ExecutionState,
  TenantBudgetExceeded,
  TenantBudgetExceededError,
  type CircuitBreakerOptions,
  type RecordHopInput,
  type TraceStepPayload,
} from "./circuitBreaker.js";

export {
  BrenducateClient,
  PolicyStore,
  type BrenducateClientOptions,
  type FetchLike,
  type IngestTracePayload,
  type PolicySyncPayload,
  type SyncedGuardrailPolicy,
  type SyncedTenantState,
  type TenantDecision,
} from "./client.js";

export {
  DEFAULT_DEGRADATION_MAP,
  MODEL_PRICING,
  calculateCost,
  calculateDegradationSavings,
  emptyTokenUsage,
  extractAnthropicUsage,
  extractOpenAIUsage,
  extractVercelUsage,
  getModelPricing,
  resolveStepDownModel,
  totalTokensOf,
  type ModelPricing,
  type TokenUsage,
} from "./pricing.js";

export {
  GuardedFallbackContextStore,
  UnsupportedRuntimeError,
  hasNativeAsyncContext,
  type AsyncContextStore,
} from "./context.js";

export { wrapOpenAI, type WrapOpenAIOptions } from "./integrations/openai.js";
export { wrapAnthropic, type WrapAnthropicOptions } from "./integrations/anthropic.js";
export {
  brenducateMiddleware,
  wrapVercelModel,
  type BrenducateVercelOptions,
  type VercelLanguageModelLike,
} from "./integrations/vercel.js";
