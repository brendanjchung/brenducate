/**
 * Universal Async Context Propagation (Node.js AsyncLocalStorage + Edge fallback).
 *
 * Uses `AsyncLocalStorage` from `node:async_hooks` when running in Node.js / Next.js
 * Node runtime so concurrent requests stay strictly isolated by `tenantId` and `trace`.
 * Falls back gracefully to a lightweight stack when bundled for Edge / browser runtimes.
 */

export interface AsyncContextStore<T> {
  getStore(): T | undefined;
  run<R>(value: T, fn: () => R): R;
}

class FallbackContextStore<T> implements AsyncContextStore<T> {
  private stack: T[] = [];

  getStore(): T | undefined {
    return this.stack.length > 0 ? this.stack[this.stack.length - 1] : undefined;
  }

  run<R>(value: T, fn: () => R): R {
    this.stack.push(value);
    try {
      const result = fn();
      if (result && typeof (result as unknown as Promise<unknown>).then === "function") {
        return (result as unknown as Promise<unknown>).finally(() => {
          this.stack.pop();
        }) as unknown as R;
      }
      this.stack.pop();
      return result;
    } catch (err) {
      this.stack.pop();
      throw err;
    }
  }
}

type AsyncLocalStorageCtor = new <T>() => AsyncContextStore<T>;

let cachedAlsCtor: AsyncLocalStorageCtor | null | undefined = undefined;

function tryLoadAsyncLocalStorage(): AsyncLocalStorageCtor | null {
  if (cachedAlsCtor !== undefined) return cachedAlsCtor;
  try {
    // Detect Node.js runtime without forcing static bundler errors in Edge environments
    const g = globalThis as Record<string, unknown>;
    const proc = g.process as { getBuiltinModule?: (id: string) => unknown } | undefined;
    if (proc && typeof proc.getBuiltinModule === "function") {
      const mod = proc.getBuiltinModule("node:async_hooks") as
        | { AsyncLocalStorage?: AsyncLocalStorageCtor }
        | undefined;
      if (mod?.AsyncLocalStorage) {
        cachedAlsCtor = mod.AsyncLocalStorage;
        return cachedAlsCtor;
      }
    }
    // CommonJS fallback for Node 18-20 where process.getBuiltinModule isn't available
    if (typeof require === "function") {
      const mod = require("node:async_hooks") as { AsyncLocalStorage?: AsyncLocalStorageCtor };
      if (mod?.AsyncLocalStorage) {
        cachedAlsCtor = mod.AsyncLocalStorage;
        return cachedAlsCtor;
      }
    }
  } catch {
    // Edge / browser runtime — fall back cleanly
  }
  cachedAlsCtor = null;
  return null;
}

export function createContextStore<T>(): AsyncContextStore<T> {
  const Ctor = tryLoadAsyncLocalStorage();
  return Ctor ? new Ctor<T>() : new FallbackContextStore<T>();
}
