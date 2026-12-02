/**
 * Brenducate TypeScript SDK — Model Pricing, Prompt Cache Math, & Same-Family Step-Down Map
 *
 * Prices are USD per 1,000,000 tokens.
 * Handles the critical billing difference between providers:
 *   - OpenAI: `prompt_tokens` / `input_tokens` INCLUDES `cached_tokens` -> uncached = total - cached.
 *   - Anthropic: `input_tokens` is UNCACHED only; `cache_read_input_tokens` and
 *     `cache_creation_input_tokens` are separate additive buckets.
 */

export interface ModelPricing {
  input: number;
  cachedInput: number;
  cacheWrite: number;
  output: number;
}

export interface TokenUsage {
  inputTokens: number;          // Uncached input tokens
  cachedInputTokens: number;    // Cache read tokens
  cacheCreationTokens: number;  // Anthropic cache write tokens
  outputTokens: number;         // Total output tokens (includes reasoning tokens)
  reasoningTokens: number;      // Subset of output tokens used for hidden reasoning
}

export function totalTokensOf(u: TokenUsage): number {
  return u.inputTokens + u.cachedInputTokens + u.cacheCreationTokens + u.outputTokens;
}

export function emptyTokenUsage(): TokenUsage {
  return {
    inputTokens: 0,
    cachedInputTokens: 0,
    cacheCreationTokens: 0,
    outputTokens: 0,
    reasoningTokens: 0,
  };
}

// USD per 1,000,000 tokens (kept in exact lockstep with Python SDK pricing.py)
export const MODEL_PRICING: Record<string, ModelPricing> = {
  // Anthropic Claude models
  "claude-opus-4-5": { input: 15.0, cachedInput: 1.5, cacheWrite: 18.75, output: 75.0 },
  "claude-opus-4": { input: 15.0, cachedInput: 1.5, cacheWrite: 18.75, output: 75.0 },
  "claude-sonnet-4-5": { input: 3.0, cachedInput: 0.3, cacheWrite: 3.75, output: 15.0 },
  "claude-sonnet-4": { input: 3.0, cachedInput: 0.3, cacheWrite: 3.75, output: 15.0 },
  "claude-3-7-sonnet": { input: 3.0, cachedInput: 0.3, cacheWrite: 3.75, output: 15.0 },
  "claude-3-5-sonnet": { input: 3.0, cachedInput: 0.3, cacheWrite: 3.75, output: 15.0 },
  "claude-haiku-4-5": { input: 1.0, cachedInput: 0.1, cacheWrite: 1.25, output: 5.0 },
  "claude-3-5-haiku": { input: 0.8, cachedInput: 0.08, cacheWrite: 1.0, output: 4.0 },
  "claude-3-haiku": { input: 0.25, cachedInput: 0.03, cacheWrite: 0.3, output: 1.25 },
  // OpenAI models
  "gpt-5-nano": { input: 0.05, cachedInput: 0.005, cacheWrite: 0.05, output: 0.4 },
  "gpt-5-mini": { input: 0.25, cachedInput: 0.025, cacheWrite: 0.25, output: 2.0 },
  "gpt-5.4": { input: 2.5, cachedInput: 0.25, cacheWrite: 2.5, output: 15.0 },
  "gpt-5": { input: 1.25, cachedInput: 0.125, cacheWrite: 1.25, output: 10.0 },
  "gpt-4.1": { input: 2.0, cachedInput: 0.5, cacheWrite: 2.0, output: 8.0 },
  "gpt-4.1-mini": { input: 0.4, cachedInput: 0.1, cacheWrite: 0.4, output: 1.6 },
  "gpt-4.1-nano": { input: 0.1, cachedInput: 0.025, cacheWrite: 0.1, output: 0.4 },
  "gpt-4o": { input: 2.5, cachedInput: 1.25, cacheWrite: 2.5, output: 10.0 },
  "gpt-4o-mini": { input: 0.15, cachedInput: 0.075, cacheWrite: 0.15, output: 0.6 },
  "o1": { input: 15.0, cachedInput: 7.5, cacheWrite: 15.0, output: 60.0 },
  "o3": { input: 2.0, cachedInput: 0.5, cacheWrite: 2.0, output: 8.0 },
  "o3-mini": { input: 1.1, cachedInput: 0.55, cacheWrite: 1.1, output: 4.4 },
  "o4-mini": { input: 1.1, cachedInput: 0.275, cacheWrite: 1.1, output: 4.4 },
  "default": { input: 2.0, cachedInput: 1.0, cacheWrite: 2.0, output: 8.0 },
};

// Longest keys first so "gpt-4o-mini" always matches before "gpt-4o"
const PRICING_KEYS_SORTED = Object.keys(MODEL_PRICING)
  .filter((k) => k !== "default")
  .sort((a, b) => b.length - a.length);

// Default same-family Smart Degradation mapping (already-cheap models map to null)
export const DEFAULT_DEGRADATION_MAP: Record<string, string | null> = {
  "claude-opus-4-5": "claude-sonnet-4-5-20250929",
  "claude-opus-4": "claude-sonnet-4-20250514",
  "claude-sonnet-4-5": "claude-haiku-4-5-20251001",
  "claude-sonnet-4": "claude-3-5-haiku-latest",
  "claude-3-7-sonnet": "claude-3-5-haiku-latest",
  "claude-3-5-sonnet": "claude-3-5-haiku-latest",
  "claude-haiku-4-5": null,
  "claude-3-5-haiku": null,
  "claude-3-haiku": null,
  "gpt-5.4": "gpt-5-mini",
  "gpt-5": "gpt-5-mini",
  "gpt-5-mini": "gpt-5-nano",
  "gpt-5-nano": null,
  "gpt-4.1": "gpt-4.1-mini",
  "gpt-4.1-mini": null,
  "gpt-4.1-nano": null,
  "gpt-4o": "gpt-4o-mini",
  "gpt-4o-mini": null,
  "o1": "o3-mini",
  "o3": "o3-mini",
  "o3-mini": null,
  "o4-mini": null,
};

const DEFAULT_MAP_KEYS_SORTED = Object.keys(DEFAULT_DEGRADATION_MAP).sort(
  (a, b) => b.length - a.length
);

export function getModelPricing(modelName: string): ModelPricing {
  const clean = (modelName || "").toLowerCase().trim();
  if (clean in MODEL_PRICING) {
    return MODEL_PRICING[clean];
  }
  for (const key of PRICING_KEYS_SORTED) {
    if (clean.includes(key)) {
      return MODEL_PRICING[key];
    }
  }
  return MODEL_PRICING.default;
}

export function resolveStepDownModel(
  modelName: string,
  customMap?: Record<string, string> | null
): string | null {
  const clean = (modelName || "").toLowerCase().trim();
  if (!clean) return null;

  if (customMap) {
    if (modelName in customMap) {
      const target = customMap[modelName];
      return target && target.toLowerCase() !== clean ? target : null;
    }
    if (clean in customMap) {
      const target = customMap[clean];
      return target && target.toLowerCase() !== clean ? target : null;
    }
    const keys = Object.keys(customMap).sort((a, b) => b.length - a.length);
    for (const key of keys) {
      if (clean.includes(key.toLowerCase())) {
        const target = customMap[key];
        return target && target.toLowerCase() !== clean ? target : null;
      }
    }
  }

  if (clean in DEFAULT_DEGRADATION_MAP) {
    return DEFAULT_DEGRADATION_MAP[clean];
  }
  for (const key of DEFAULT_MAP_KEYS_SORTED) {
    if (clean.includes(key)) {
      return DEFAULT_DEGRADATION_MAP[key];
    }
  }
  return null;
}

function toInt(val: unknown): number {
  const n = Number(val ?? 0);
  return Number.isFinite(n) && n > 0 ? Math.trunc(n) : 0;
}

/**
 * Extract normalized TokenUsage from an OpenAI Chat Completions OR Responses API `.usage` object.
 * OpenAI `prompt_tokens` / `input_tokens` INCLUDES `cached_tokens`.
 */
export function extractOpenAIUsage(usageObj: unknown): TokenUsage {
  if (!usageObj || typeof usageObj !== "object") return emptyTokenUsage();
  const u = usageObj as Record<string, unknown>;

  const totalPrompt = toInt(u.prompt_tokens ?? u.input_tokens);
  const totalCompletion = toInt(u.completion_tokens ?? u.output_tokens);

  const promptDetails = (u.prompt_tokens_details ?? u.input_tokens_details) as
    | Record<string, unknown>
    | undefined;
  const cached = toInt(promptDetails?.cached_tokens);

  const compDetails = (u.completion_tokens_details ?? u.output_tokens_details) as
    | Record<string, unknown>
    | undefined;
  const reasoning = toInt(compDetails?.reasoning_tokens);

  return {
    inputTokens: Math.max(0, totalPrompt - cached),
    cachedInputTokens: cached,
    cacheCreationTokens: 0,
    outputTokens: totalCompletion,
    reasoningTokens: reasoning,
  };
}

/**
 * Extract normalized TokenUsage from an Anthropic `message.usage` object.
 * Anthropic `input_tokens` counts UNCACHED input tokens only.
 */
export function extractAnthropicUsage(usageObj: unknown): TokenUsage {
  if (!usageObj || typeof usageObj !== "object") return emptyTokenUsage();
  const u = usageObj as Record<string, unknown>;

  return {
    inputTokens: toInt(u.input_tokens),
    cachedInputTokens: toInt(u.cache_read_input_tokens),
    cacheCreationTokens: toInt(u.cache_creation_input_tokens),
    outputTokens: toInt(u.output_tokens),
    reasoningTokens: 0,
  };
}

/**
 * Extract normalized TokenUsage from Vercel AI SDK (`ai` v3/v4/v5/v6) usage + providerMetadata.
 */
export function extractVercelUsage(
  usageObj: unknown,
  providerMetadata?: Record<string, unknown>,
  modelId?: string
): TokenUsage {
  if (!usageObj || typeof usageObj !== "object") return emptyTokenUsage();
  const u = usageObj as Record<string, unknown>;

  const rawPrompt = toInt(u.promptTokens ?? u.inputTokens);
  const rawCompletion = toInt(u.completionTokens ?? u.outputTokens);

  const anthropicMeta = providerMetadata?.anthropic as Record<string, unknown> | undefined;
  const openaiMeta = providerMetadata?.openai as Record<string, unknown> | undefined;

  const cacheCreation = toInt(
    anthropicMeta?.cacheCreationInputTokens ?? u.cacheCreationInputTokens
  );
  const cachedRead = toInt(
    u.cachedInputTokens ??
      anthropicMeta?.cacheReadInputTokens ??
      openaiMeta?.cachedPromptTokens
  );
  const reasoning = toInt(
    u.reasoningTokens ?? openaiMeta?.reasoningTokens
  );

  const isAnthropic =
    Boolean(anthropicMeta) || (modelId || "").toLowerCase().includes("claude");

  const uncachedInput = isAnthropic
    ? rawPrompt
    : Math.max(0, rawPrompt - cachedRead);

  return {
    inputTokens: uncachedInput,
    cachedInputTokens: cachedRead,
    cacheCreationTokens: cacheCreation,
    outputTokens: rawCompletion,
    reasoningTokens: reasoning,
  };
}

export function calculateCost(modelName: string, usage: TokenUsage): number {
  const p = getModelPricing(modelName);
  const cost =
    (usage.inputTokens / 1_000_000) * p.input +
    (usage.cachedInputTokens / 1_000_000) * p.cachedInput +
    (usage.cacheCreationTokens / 1_000_000) * p.cacheWrite +
    (usage.outputTokens / 1_000_000) * p.output;
  return Number(cost.toFixed(6));
}

export function calculateDegradationSavings(
  originalModel: string,
  executedModel: string,
  usage: TokenUsage
): number {
  if (!originalModel || !executedModel) return 0;
  if (originalModel.toLowerCase() === executedModel.toLowerCase()) return 0;
  const baseline = calculateCost(originalModel, usage);
  const actual = calculateCost(executedModel, usage);
  return Number(Math.max(0, baseline - actual).toFixed(6));
}
