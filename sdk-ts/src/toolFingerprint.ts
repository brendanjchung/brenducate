/**
 * Brenducate TypeScript SDK — Canonical, Privacy-Safe Tool-Call Fingerprinting
 *
 * Extracts deterministic signatures from actual LLM tool calls (`name + canonical args`)
 * so the in-process loop detector catches genuine repetitive tool loops in <1ms without
 * false-positiving on legitimate multi-step LLM calls using the same model.
 *
 * Zero runtime dependencies (pure JS, Edge/Node/Cloudflare Workers compatible).
 */

export interface ToolCallDescriptor {
  name: string;
  args: unknown;
}

function canonicalValue(val: unknown): unknown {
  if (val === null || val === undefined) return val;
  if (Array.isArray(val)) return val.map(canonicalValue);
  if (typeof val === "object") {
    const obj = val as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(obj).sort()) {
      const v = obj[key];
      if (v !== undefined) {
        sorted[key] = canonicalValue(v);
      }
    }
    return sorted;
  }
  return val;
}

/**
 * Normalize tool-call arguments into a deterministic string regardless of JSON key ordering
 * or formatting whitespace.
 */
export function canonicalizeArgs(rawArgs: unknown): string {
  if (rawArgs === undefined || rawArgs === null) return "";
  if (typeof rawArgs === "string") {
    const trimmed = rawArgs.trim();
    if (!trimmed) return "";
    try {
      const parsed = JSON.parse(trimmed);
      return JSON.stringify(canonicalValue(parsed));
    } catch {
      return trimmed;
    }
  }
  try {
    return JSON.stringify(canonicalValue(rawArgs));
  } catch {
    return String(rawArgs);
  }
}

/**
 * Pure-JS 64-bit deterministic hex hash (two independent 32-bit FNV-1a passes).
 * Runs in <0.01ms with zero Node built-ins (safe for Vercel Edge / Cloudflare Workers).
 */
export function hashStringHex(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const code = input.charCodeAt(i);
    h1 ^= code & 0xff;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= (code ^ (i & 0xff)) & 0xff;
    h2 = Math.imul(h2, 0x85ebca6b);
    if (code > 0xff) {
      h1 ^= (code >>> 8) & 0xff;
      h1 = Math.imul(h1, 0x01000193);
      h2 ^= (code >>> 8) & 0xff;
      h2 = Math.imul(h2, 0x85ebca6b);
    }
  }
  return (h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0");
}

/**
 * Build a deterministic signature for the tool call(s) emitted in an LLM turn.
 *
 * - Returns `null` when the model emitted no tool calls (so plain text turns never
 *   trip the duplicate-tool-loop breaker).
 * - When `capturePrompts === false`, emits `name#<hash>` so zero raw argument text
 *   ever leaves the user's infrastructure while preserving exact loop equality.
 * - When `capturePrompts === true`, emits readable `name(args)` (with a hash suffix
 *   for long payloads >200 chars so payloads differing late in the string never collide).
 */
export function formatToolCallSignature(
  calls: ToolCallDescriptor[],
  capturePrompts: boolean
): string | null {
  if (!calls || calls.length === 0) return null;

  const parts: string[] = [];
  for (const call of calls) {
    const name = String(call?.name ?? "").trim();
    if (!name) continue;
    const canonArgs = canonicalizeArgs(call.args);
    const argHash = hashStringHex(canonArgs);
    if (!capturePrompts) {
      parts.push(`${name}#${argHash}`);
    } else {
      const full = `${name}(${canonArgs})`;
      if (full.length <= 200) {
        parts.push(full);
      } else {
        parts.push(`${name}(${canonArgs.slice(0, 140)}...#${argHash})`);
      }
    }
  }

  return parts.length > 0 ? parts.join("; ") : null;
}
