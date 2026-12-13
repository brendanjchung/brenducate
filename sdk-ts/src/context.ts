/**
 * Universal Async Context Propagation (Node.js 18+ ESM/CJS, Vercel Edge, & Fail-Loud Guard).
 *
 * Resolution order:
 *   1. Explicitly registered Node `AsyncLocalStorage` (wired statically via the
 *      `package.json` `"node"` export entry `index.node.js` -> guarantees Node 18, 20,
 *      22, and 24+ in BOTH ESM and CommonJS).
 *   2. `globalThis.AsyncLocalStorage` (Vercel Edge Runtime / WinterCG).
 *   3. `process.getBuiltinModule("node:async_hooks").AsyncLocalStorage` (Node 20.16+,
 *      Bun, Deno, Cloudflare Workers with `nodejs_compat`).
 *   4. CommonJS `require("node:async_hooks").AsyncLocalStorage`.
 *
 * If no native `AsyncLocalStorage` exists in the current runtime, concurrent async
 * `withTenant()` / `trace()` calls are rejected loudly with `UnsupportedRuntimeError`
 * rather than silently sharing a global stack and corrupting cross-tenant attribution.
 */

export interface AsyncContextStore<T> {
  getStore(): T | undefined;
  run<R>(value: T, fn: () => R): R;
}

export type AsyncLocalStorageCtor = new <T>() => AsyncContextStore<T>;

export class UnsupportedRuntimeError extends Error {
  constructor(message?: string) {
    super(
      message ??
        "Brenducate detected concurrent async context usage (withTenant/trace) in a runtime " +
          "without AsyncLocalStorage. To prevent cross-tenant budget corruption, run on Node.js 18+, " +
          "Vercel Edge, or Cloudflare Workers with `nodejs_compat` enabled — or pass explicit per-call " +
          "tenant headers ('X-Brenducate-Tenant') instead of withTenant()."
    );
    this.name = "UnsupportedRuntimeError";
  }
}

interface StackEntry<T> {
  value: T;
}

/**
 * Safe fallback for runtimes without AsyncLocalStorage:
 * - Permits synchronous calls and strictly non-overlapping sequential async calls.
 * - Rejects overlapping concurrent async calls with `UnsupportedRuntimeError` so
 *   Request A and Request B can never leak tenant context across `await` boundaries.
 */
export class GuardedFallbackContextStore<T> implements AsyncContextStore<T> {
  private stack: StackEntry<T>[] = [];
  private activeAsyncCount = 0;

  getStore(): T | undefined {
    return this.stack.length > 0 ? this.stack[this.stack.length - 1].value : undefined;
  }

  private removeEntry(entry: StackEntry<T>): void {
    const idx = this.stack.lastIndexOf(entry);
    if (idx !== -1) {
      this.stack.splice(idx, 1);
    }
  }

  run<R>(value: T, fn: () => R): R {
    if (this.activeAsyncCount > 0) {
      throw new UnsupportedRuntimeError();
    }

    const entry: StackEntry<T> = { value };
    this.stack.push(entry);
    try {
      const result = fn();
      if (result && typeof (result as unknown as Promise<unknown>).then === "function") {
        this.activeAsyncCount += 1;
        return (result as unknown as Promise<unknown>).finally(() => {
          this.removeEntry(entry);
          this.activeAsyncCount = Math.max(0, this.activeAsyncCount - 1);
        }) as unknown as R;
      }
      this.removeEntry(entry);
      return result;
    } catch (err) {
      this.removeEntry(entry);
      throw err;
    }
  }
}

let registeredAlsCtor: AsyncLocalStorageCtor | null = null;

/**
 * Register a native `AsyncLocalStorage` constructor (invoked automatically by the
 * Node.js conditional export entrypoint `index.node.js`).
 */
export function registerAsyncLocalStorage(ctor: AsyncLocalStorageCtor | null): void {
  registeredAlsCtor = ctor;
}

export function resolveAsyncLocalStorageCtor(): AsyncLocalStorageCtor | null {
  if (registeredAlsCtor) {
    return registeredAlsCtor;
  }
  try {
    const g = globalThis as Record<string, unknown>;

    // Vercel Edge Runtime / WinterCG native globalThis.AsyncLocalStorage
    if (typeof g.AsyncLocalStorage === "function") {
      return g.AsyncLocalStorage as AsyncLocalStorageCtor;
    }

    // Node 20.16+ / 22+ / 24+, Bun, Deno, Cloudflare Workers (nodejs_compat)
    const proc = g.process as { getBuiltinModule?: (id: string) => unknown } | undefined;
    if (proc && typeof proc.getBuiltinModule === "function") {
      const mod = proc.getBuiltinModule("node:async_hooks") as
        | { AsyncLocalStorage?: AsyncLocalStorageCtor }
        | undefined;
      if (mod?.AsyncLocalStorage) {
        return mod.AsyncLocalStorage;
      }
    }

    // CommonJS fallback for Node 18-20 when imported without the `"node"` export condition
    if (typeof require === "function") {
      const mod = require("node:async_hooks") as { AsyncLocalStorage?: AsyncLocalStorageCtor };
      if (mod?.AsyncLocalStorage) {
        return mod.AsyncLocalStorage;
      }
    }
  } catch {
    // Runtime without node:async_hooks — guarded fallback will enforce non-concurrency
  }
  return null;
}

export function hasNativeAsyncContext(): boolean {
  return resolveAsyncLocalStorageCtor() !== null;
}

class ManagedContextStore<T> implements AsyncContextStore<T> {
  private nativeStore: AsyncContextStore<T> | null = null;
  private nativeCtorUsed: AsyncLocalStorageCtor | null = null;
  private fallbackStore: GuardedFallbackContextStore<T> | null = null;

  private getDelegate(): AsyncContextStore<T> {
    const ctor = resolveAsyncLocalStorageCtor();
    if (ctor) {
      if (!this.nativeStore || this.nativeCtorUsed !== ctor) {
        this.nativeStore = new ctor<T>();
        this.nativeCtorUsed = ctor;
      }
      return this.nativeStore;
    }
    if (!this.fallbackStore) {
      this.fallbackStore = new GuardedFallbackContextStore<T>();
    }
    return this.fallbackStore;
  }

  getStore(): T | undefined {
    return this.getDelegate().getStore();
  }

  run<R>(value: T, fn: () => R): R {
    return this.getDelegate().run(value, fn);
  }
}

export function createContextStore<T>(): AsyncContextStore<T> {
  return new ManagedContextStore<T>();
}
