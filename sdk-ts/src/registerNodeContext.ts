/**
 * Node.js 18+ static `node:async_hooks` registration.
 * Loaded automatically when consumers import `brenducate` under the `"node"` export
 * condition (ESM and CommonJS), guaranteeing native `AsyncLocalStorage` on Node 18, 20, 22, and 24+.
 */

import { AsyncLocalStorage } from "node:async_hooks";
import { registerAsyncLocalStorage } from "./context.js";

export function _ensureNodeAsyncContext(): void {
  registerAsyncLocalStorage(AsyncLocalStorage);
}

_ensureNodeAsyncContext();
