<div align="center">
  <img src="./favicon.svg" alt="Brenducate" width="48" height="48" />
  <h1>Brenducate SDKs</h1>
  <p><strong>Open-source, in-process per-tenant LLM margin guardrails, same-family Smart Degradation, and &lt;1ms loop interception.</strong></p>
  <p>
    <a href="https://www.npmjs.com/package/brenducate"><img src="https://img.shields.io/npm/v/brenducate?color=111110&label=npm%20brenducate" alt="npm version" /></a>
    <a href="https://pypi.org/project/brenducate-sdk/"><img src="https://img.shields.io/pypi/v/brenducate-sdk?color=111110&label=PyPI%20brenducate-sdk" alt="PyPI version" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-111110" alt="MIT License" /></a>
    <a href="#how-it-works"><img src="https://img.shields.io/badge/proxy%20latency-0ms%20in--process-16a34a" alt="0ms proxy latency" /></a>
  </p>
  <p>
    <a href="https://www.brenducate.com/dashboard.html#sandbox"><strong>Live Sandbox (no signup)</strong></a> &nbsp;·&nbsp;
    <a href="https://www.brenducate.com">Website</a> &nbsp;·&nbsp;
    <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
    <a href="#why-in-process-vs-external-gateway">Why In-Process?</a> &nbsp;·&nbsp;
    <a href="./SECURITY.md">Security</a>
  </p>
</div>

<br />

<div align="center">
  <a href="https://www.brenducate.com/dashboard.html#sandbox">
    <img src="./docs/dashboard-preview.png" alt="Brenducate Per-Tenant Margin Control Dashboard" width="100%" />
  </a>
  <p><sub>Brenducate Cloud Per-Tenant Margin Control Dashboard — <a href="https://www.brenducate.com/dashboard.html#sandbox">click to open the interactive sandbox (no signup required)</a>.</sub></p>
</div>

---

## Why In-Process vs. External Gateway

OpenAI and Anthropic bill your company API key, not your individual customers. Instead of routing production traffic through a third-party proxy, Brenducate wraps your existing SDK client directly inside your server:

| Capability | External LLM Proxy / Gateway | Brenducate (In-Process SDK) |
| :--- | :--- | :--- |
| **Added network latency** | +25–120ms extra proxy hop per request | **0ms proxy hops (`<1ms` local check)** |
| **API key custody** | Stored on a third-party gateway | **Keys never leave your server** |
| **Outage blast radius** | Gateway downtime breaks production calls | **Strict fail-open (never blocks prod)** |
| **Runaway loop protection** | Post-hoc alert after spend burns | **In-memory `<1ms` halt before next call** |
| **Model step-downs** | Cross-provider swaps break tool schemas | **Same-family step-down (run-start lock preserves prompt cache)** |
| **Zero-dependency footprint** | Extra infra to deploy &amp; maintain | **Zero runtime deps (`brenducate` on npm / `brenducate-sdk` on PyPI)** |

---

## How It Works

```mermaid
flowchart LR
    App["Your App / Agent"] --> SDK{"Brenducate SDK (In-Process · sub-1ms)"}
    SDK -->|"Within budget"| Primary["OpenAI / Anthropic (GPT-5 / Sonnet)"]
    SDK -->|"Soft cap crossed"| StepDown["Same-Family Step-Down (mini / Haiku)"]
    SDK -->|"Duplicate loop or hard cap"| Kill["Halted Locally (blocks further calls)"]
    SDK -.->|"Async fail-open telemetry"| Dash["Brenducate Cloud"]
    Dash -.->|"Per-tenant policy sync"| SDK
```

1. **Attribute every token to an end customer:** Scope any request or multi-step run with `brenducate.withTenant("acme_corp", ...)` (TS) or `with brenducate.tenant("acme_corp"):` (Python). Both tenant attribution and all per-run `CircuitBreaker` limits (`degradeAfterCostUsd`, `maxCostUsd`, `maxHops`, `killOnInfiniteLoop`) activate automatically inside that scope—use `brenducate.trace(...)` whenever you want multi-step calls grouped into a single unified dashboard timeline.
2. **Enforce guardrails locally in `<1ms`:** Fingerprints duplicate tool calls, tracks per-run spend in memory, and steps heavy runs down same-family before the next API request leaves your server.
3. **Sync cross-worker tenant caps automatically:** Connect a Brenducate Cloud API key to enforce daily/monthly per-tenant budgets across serverless functions and workers (authoritative tenant totals piggyback on every `202` flush response plus a 20s background poll), view per-customer P&amp;L, trigger Slack alerts, and apply 1-click Force Step-Down or Block overrides without redeploying.

---

## Quickstart

### TypeScript / Next.js / Vercel AI SDK

```bash
npm install brenducate
```

```ts
import { after } from "next/server";
import { streamText, wrapLanguageModel } from "ai";
import { openai } from "@ai-sdk/openai";
import {
  Brenducate,
  CircuitBreaker,
  CircuitBreakerError,
  TenantBudgetExceededError,
  brenducateMiddleware,
} from "brenducate";

const brenducate = new Brenducate({
  // Omit apiKey to run 100% locally/offline with zero outbound network calls
  apiKey: process.env.BRENDUCATE_API_KEY,
});

const model = wrapLanguageModel({
  model: openai("gpt-5"),
  middleware: brenducateMiddleware({
    client: brenducate,
    circuitBreaker: new CircuitBreaker({
      degradeAfterCostUsd: 0.25, // Step down same-family (gpt-5 -> gpt-5-mini)
      maxCostUsd: 1.5,           // Hard per-run cap
      maxDuplicateCalls: 2,      // Kill duplicate tool loops in <1ms
      killOnInfiniteLoop: true,
    }),
    resolveFallbackModel: (id) => openai(id),
  }),
});

try {
  const result = await brenducate.withTenant("acme_corp", () =>
    streamText({ model, prompt: "Analyze Q3 margin drivers" })
  );
  after(() => brenducate.flush());
} catch (err) {
  if (err instanceof TenantBudgetExceededError) {
    // End customer crossed their daily/monthly spend cap (err.tenantId, err.costUsd)
    return Response.json({ error: "Usage limit reached for your workspace." }, { status: 429 });
  }
  if (err instanceof CircuitBreakerError) {
    // Duplicate tool loop or per-run hard cap tripped locally in <1ms (err.reason)
    return Response.json({ error: "Agent run halted for safety. Please retry." }, { status: 500 });
  }
  throw err;
}
```

<details>
<summary><strong>Using direct OpenAI or Anthropic TypeScript clients?</strong> (click to expand)</summary>

```ts
import OpenAI from "openai";
import Anthropic from "@anthropic-ai/sdk";
import { Brenducate, CircuitBreaker, wrapOpenAI, wrapAnthropic } from "brenducate";

const brenducate = new Brenducate({ apiKey: process.env.BRENDUCATE_API_KEY });
const breaker = new CircuitBreaker({
  degradeAfterCostUsd: 0.25,
  maxCostUsd: 1.5,
  maxDuplicateCalls: 2,
});

const openai = wrapOpenAI(new OpenAI(), { client: brenducate, circuitBreaker: breaker });
const anthropic = wrapAnthropic(new Anthropic(), { client: brenducate, circuitBreaker: breaker });

await brenducate.withTenant("acme_corp", async () => {
  await openai.chat.completions.create({
    model: "gpt-5",
    messages: [{ role: "user", content: "Summarize Q3 customer tickets" }],
    stream: true, // Auto-injects stream_options.include_usage
  });
});
```

</details>

### Python (OpenAI &amp; Anthropic Sync / Async)

```bash
pip install brenducate-sdk
```

```python
from openai import OpenAI
from brenducate import (
    Brenducate,
    CircuitBreaker,
    CircuitBreakerException,
    TenantBudgetExceeded,
    wrap_openai,
)

brenducate = Brenducate(api_key="br_live_...")  # Omit api_key for 100% offline/local mode
client = wrap_openai(
    OpenAI(),
    brenducate=brenducate,
    circuit_breaker=CircuitBreaker(
        degrade_after_cost_usd=0.25,  # Step down same-family (gpt-5 -> gpt-5-mini)
        max_cost_usd=1.50,            # Hard per-run cap
        max_duplicate_calls=2,        # Kill duplicate tool loops in <1ms
        kill_on_infinite_loop=True,
    ),
)

try:
    with brenducate.tenant("acme_corp"):
        resp = client.chat.completions.create(
            model="gpt-5",
            messages=[{"role": "user", "content": "Analyze quarterly support trends"}],
            stream=True,  # Auto-injects stream_options={"include_usage": True}
        )
        for chunk in resp:
            pass
except TenantBudgetExceeded as exc:
    # End customer crossed their daily/monthly spend cap (exc.tenant_id, exc.cost_usd)
    print(f"Tenant cap reached: {exc.reason}")
except CircuitBreakerException as exc:
    # Duplicate tool loop or per-run hard cap tripped locally in <1ms
    print(f"Run halted safely: {exc.reason}")
```

---

## Supported Integrations &amp; Smart Degradation

| Runtime | Package | Supported Clients &amp; Features |
| :--- | :--- | :--- |
| **TypeScript / Next.js** | [`brenducate`](https://www.npmjs.com/package/brenducate) (`sdk-ts/`) | `openai` (Chat &amp; Responses API, streaming), `@anthropic-ai/sdk` (`.create` &amp; `.stream`), Vercel AI SDK (`brenducateMiddleware` / `wrapVercelModel`), native `AsyncLocalStorage` tenant scoping (Node 18+ ESM/CJS &amp; Vercel Edge; throws `UnsupportedRuntimeError` on concurrent async calls in runtimes without `AsyncLocalStorage`), idempotent `event_id` retries, `flush()` for `after()` / `waitUntil()` |
| **Python 3.9+** | [`brenducate-sdk`](https://pypi.org/project/brenducate-sdk/) (`sdk/`) | `OpenAI`, `AsyncOpenAI` (Chat &amp; Responses API, streaming), `Anthropic`, `AsyncAnthropic`, `ContextVar` tenant scoping, `flush()` / `aflush()` for AWS Lambda &amp; Modal |

<details>
<summary><strong>Default Same-Family Smart Degradation Map</strong> (fully customizable per workspace)</summary>

| Primary Model | Step-Down Model | Tool Schemas &amp; Prompt Cache |
| :--- | :--- | :--- |
| `claude-opus-4-5` | `claude-sonnet-4-5-20250929` | Same Anthropic family (lock at run start to preserve prefix cache) |
| `claude-sonnet-4-5` | `claude-haiku-4-5-20251001` | Same Anthropic family (lock at run start to preserve prefix cache) |
| `gpt-5.4` / `gpt-5` | `gpt-5-mini` | Same OpenAI family (lock at run start to preserve prefix cache) |
| `gpt-5-mini` | `gpt-5-nano` | Same OpenAI family (lock at run start to preserve prefix cache) |
| `gpt-4.1` | `gpt-4.1-mini` | Same OpenAI family (lock at run start to preserve prefix cache) |

</details>

---

## Local Offline Mode vs. Brenducate Cloud

- **Standalone Local-Only Mode (Free, MIT, Zero Account):** Omit `apiKey` / `BRENDUCATE_API_KEY` and the SDK makes **zero outbound network requests**—in-memory `<1ms` duplicate-loop detection, per-run caps, and same-family Smart Degradation all work completely offline inside a single process.
- **Brenducate Cloud ([brenducate.com](https://www.brenducate.com)):** Add your workspace API key to unlock cross-serverless &amp; multi-worker daily/monthly per-tenant spend caps, the live Tenant Margin Ledger, 1-click Force Step-Down &amp; Block overrides synced across workers, and Slack/webhook alerts. *(Free tier included; [Founding Builder Pass Batch 1](https://www.brenducate.com/dashboard.html#founder) is $9 one-time for Lifetime Pro — first 5 builders, then $29 → $99/mo.)*

---

## Security, Privacy &amp; Reliability

- **Zero External Proxy Latency:** Guardrails run in-process (`<1ms`); telemetry ships asynchronously in the background.
- **Strict Fail-Open Guarantee:** If Brenducate Cloud is unreachable or misconfigured, your production LLM calls continue unaffected.
- **Metadata-Only Privacy Mode:** Set `capturePrompts: false` (TS), `capture_prompts=False` (Python), or `BRENDUCATE_CAPTURE_PROMPTS=false` to strip all prompt, response, and tool-argument text locally so only `tenant_id`, model IDs, token counts, latency, and spend leave your server.
- **Enforcement Semantics (Design Tradeoffs):** Spend is metered from provider `usage` after each completed LLM turn—so a single in-flight request can cross a configured cap, and Brenducate immediately halts or degrades all subsequent calls in `<1ms`. Across serverless/multi-worker fleets, authoritative Cloud spend totals piggyback on every `202` flush response (converging active workers within ~1–2s) alongside 20s background polling rather than adding a synchronous DB lock to every LLM request, trading strict penny-level atomicity for `0ms` proxy latency and fail-open reliability.

See [SECURITY.md](./SECURITY.md) for full details and vulnerability reporting.

---

## Running SDK Tests &amp; Examples

```bash
# Build & run TypeScript / Next.js SDK test suite
cd sdk-ts && npm install && npm test

# Run standalone offline Python SDK examples (zero API key required)
python3 examples/demo_agent_run.py
python3 examples/openai_auto_instrumentation.py
```

---

<div align="center">
  <a href="https://www.brenducate.com/dashboard.html#sandbox">Try the Live Sandbox</a> &nbsp;·&nbsp;
  <a href="https://www.brenducate.com">brenducate.com</a> &nbsp;·&nbsp;
  <a href="https://www.npmjs.com/package/brenducate">npm</a> &nbsp;·&nbsp;
  <a href="https://pypi.org/project/brenducate-sdk/">PyPI</a>
</div>
