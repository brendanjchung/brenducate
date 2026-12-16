# Brenducate Domain Glossary

Canonical terms for the Brenducate (`agentpulse`) domain model and architecture seams.

- **Tenant**: An end-customer identifier (`tenantId` / `tenant_id`) to which LLM spend, daily caps, manual overrides, and margin analytics are attributed.
- **Run Scope**: The active in-process async/thread execution context carrying the bound Tenant, its mutable Execution State, optional Trace Context, and whether nested LLM calls aggregate into one parent trace (`trace()`) or ship individually (`withTenant()` / `tenant()`).
- **Execution State**: Per-run counters, model lineage, sticky Smart Degradation state, step log, and consecutive Tool Fingerprint history. Owns both pre-call limit checks and post-call hop/loop enforcement so no peer module mutates its fields directly.
- **Call Guardrail**: The deep in-process execution module (`sdk-ts/src/guardrail.ts`, `sdk/brenducate/guardrail.py`) owning the complete guarded LLM call lifecycle: tenant header extraction, pre-call cap evaluation, two-phase Smart Degradation commit, Tool Fingerprinting, blocked-call trace shipping, fail-open execution, idempotent stream finalization, and post-call trace recording.
- **Provider Adapter**: A thin protocol translator (`openai`, `anthropic`, `vercel`) sitting across the Call Guardrail seam. Extracts prompts, rewrites models/options, and parses usage, previews, and tool calls from responses or stream chunks, with zero guardrail or stream-lifecycle logic of its own.
- **Smart Degradation**: Sticky same-family model step-down (for example, `gpt-5` -> `gpt-5-mini`, `claude-sonnet-4-5` -> `claude-haiku-4-5`) committed onto Execution State only once a Provider Adapter confirms the switch will actually execute.
- **Tool Fingerprint**: A deterministic, privacy-safe digest of the tool calls emitted on an LLM turn (`name(canonical_args)` when capturing prompts; `name#<hash>` in metadata-only mode), computed internally inside Call Guardrail for sub-millisecond duplicate-loop interception.
- **Transport Seam**: The injectable HTTP adapter seam (`fetch` in TypeScript; `transport` / `async_transport` via `httpx` in Python) behind `BrenducateClient`, allowing production network delivery and in-process ASGI or mock test adapters to exercise the exact same flush, retry, and policy-sync implementation.
- **Run Lifecycle**: The unified Python trace context implementation (`_TraceContextManager` in `sdk/brenducate/monitor.py`) backing both `with brenducate.trace(...)` and `@brenducate.monitor(...)`.
- **Telemetry Ledger**: Framework-agnostic server-side module (`server/services/ledger.py`) owning trace ingestion, deduplication, quota checks, atomic daily Tenant rollups, Demo Sandbox seeding, and margin analytics.
