/**
 * Brenducate TypeScript / Next.js SDK — Node.js Entrypoint (Node 18+ ESM & CJS)
 *
 * Registers Node's built-in `AsyncLocalStorage` from `node:async_hooks` before
 * re-exporting the full SDK surface.
 */

import { _ensureNodeAsyncContext } from "./registerNodeContext.js";

_ensureNodeAsyncContext();

export * from "./index.js";
