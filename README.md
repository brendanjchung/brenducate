<div align="center">
  <img src="./favicon.svg" alt="Brenducate" width="48" height="48" />
  <h1>Brenducate</h1>
  <p><strong>In-process per-tenant LLM margin guardrails, same-family Smart Degradation, and &lt;1ms loop interception.</strong></p>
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
  <p><sub>Live Per-Tenant Margin Control Dashboard — <a href="https://www.brenducate.com/dashboard.html#sandbox">click to open the interactive sandbox (no signup required)</a>.</sub></p>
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
| **Model step-downs** | Cross-provider swaps break tool schemas &amp; caches | **Same-family sticky step-down (preserves schemas &amp; caches)** |
| **Zero-dependency footprint** | Extra infra to deploy &amp; maintain | **Zero runtime deps (`brenducate` on npm / `brenducate-sdk` on PyPI)** |

---

## How It Works

```mermaid
flowchart LR
    App["Your App / Agent"] --> SDK{"Brenducate SDK (In-Process · sub-1ms)"}
    SDK -->|"Within budget"| Primary["OpenAI / Anthropic (GPT-5 / Sonnet)"]
    SDK -->|"Soft cap crossed"| StepDown["Same-Family Step-Down (mini / Haiku)"]
    SDK -->|"Duplicate loop or hard cap"| Kill["Halted Locally ($0 wasted)"]
    SDK -.->|"Async fail-open telemetry"| Dash["Brenducate Margin Dashboard"]
    Dash -.->|"Per-tenant policy sync"| SDK
```

1. **Attribute every token to an end customer:** Scope any request or multi-step run with `sentinel.withTenant("acme_corp", ...)` (TS) or `with sentinel.tenant("acme_corp"):` (Python).
2. **Enforce guardrails locally in `<1ms`:** Fingerprints duplicate tool calls, tracks per-run and per-tenant spend in memory, and steps heavy runs down same-family before the next API request leaves your server.
3. **Sync policies asynchronously:** Per-tenant caps, step-down overrides, and kill switches sync in the background—without adding latency to user-facing LLM responses.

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
import { Brenducate, CircuitBreaker, brenducateMiddleware } from "brenducate";

const sentinel = new Brenducate({ apiKey: process.env.BRENDUCATE_API_KEY });

const model = wrapLanguageModel({
  model: openai("gpt-5"),
  middleware: brenducateMiddleware({
    pulse: sentinel,
    circuitBreaker: new CircuitBreaker({ degradeAfterCostUsd: 0.25, maxCostUsd: 1.5 }),
    resolveFallbackModel: (id) => openai(id), // Auto step-down gpt-5 -> gpt-5-mini
  }),
});

const result = await sentinel.withTenant("acme_corp", () =>
  streamText({ model, prompt: "Analyze Q3 margin drivers" })
);
after(() => sentinel.flush());
```

<details>
<summary><strong>Using direct OpenAI or Anthropic TypeScript clients?</strong> (click to expand)</summary>

```ts
import OpenAI from "openai";
import Anthropic from "@anthropic-ai/sdk";
import { Brenducate, CircuitBreaker, wrapOpenAI, wrapAnthropic } from "brenducate";

const sentinel = new Brenducate({ apiKey: process.env.BRENDUCATE_API_KEY });
const breaker = new CircuitBreaker({ degradeAfterCostUsd: 0.25, maxCostUsd: 1.5 });

const openai = wrapOpenAI(new OpenAI(), { pulse: sentinel, circuitBreaker: breaker });
const anthropic = wrapAnthropic(new Anthropic(), { pulse: sentinel, circuitBreaker: breaker });

await sentinel.withTenant("acme_corp", async () => {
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
from brenducate import Brenducate, CircuitBreaker, wrap_openai

sentinel = Brenducate(api_key="br_live_...")
client = wrap_openai(
    OpenAI(),
    pulse=sentinel,
    circuit_breaker=CircuitBreaker(degrade_after_cost_usd=0.25, max_cost_usd=1.50),
)

with sentinel.tenant("acme_corp"):
    resp = client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "user", "content": "Analyze quarterly support trends"}],
        stream=True,  # Auto-injects stream_options={"include_usage": True}
    )
    for chunk in resp:
        pass
```

---

## Supported Integrations &amp; Smart Degradation

| Runtime | Package | Supported Clients &amp; Features |
| :--- | :--- | :--- |
| **TypeScript / Next.js** | [`brenducate`](https://www.npmjs.com/package/brenducate) (`sdk-ts/`) | `openai` (Chat &amp; Responses API, streaming), `@anthropic-ai/sdk` (`.create` &amp; `.stream`), Vercel AI SDK (`brenducateMiddleware` / `wrapVercelModel`), `AsyncLocalStorage` tenant scoping, `flush()` for `after()` / `waitUntil()` |
| **Python 3.9+** | [`brenducate-sdk`](https://pypi.org/project/brenducate-sdk/) (`sdk/`) | `OpenAI`, `AsyncOpenAI` (Chat &amp; Responses API, streaming), `Anthropic`, `AsyncAnthropic`, `ContextVar` tenant scoping, `flush()` / `aflush()` for AWS Lambda &amp; Modal |

<details>
<summary><strong>Default Same-Family Smart Degradation Map</strong> (fully customizable per workspace)</summary>

| Primary Model | Sticky Step-Down Model | Prompt Cache &amp; Tool Schemas |
| :--- | :--- | :--- |
| `claude-opus-4-5` | `claude-sonnet-4-5-20250929` | Preserved (Anthropic family) |
| `claude-sonnet-4-5` | `claude-haiku-4-5-20251001` | Preserved (Anthropic family) |
| `gpt-5.4` / `gpt-5` | `gpt-5-mini` | Preserved (OpenAI family) |
| `gpt-5-mini` | `gpt-5-nano` | Preserved (OpenAI family) |
| `gpt-4.1` | `gpt-4.1-mini` | Preserved (OpenAI family) |

</details>

---

## Security, Privacy &amp; Reliability

- **Zero External Proxy Latency:** Guardrails run in-process (`<1ms`); telemetry ships asynchronously in the background.
- **Strict Fail-Open Guarantee:** If Brenducate's ingestion API is unreachable or misconfigured, your production LLM calls continue unaffected.
- **Metadata-Only Privacy Mode:** Set `capturePrompts: false` (TS), `capture_prompts=False` (Python), or `BRENDUCATE_CAPTURE_PROMPTS=false` to strip all prompt and response text locally so only `tenant_id`, model IDs, token counts, latency, and spend leave your server.

See [SECURITY.md](./SECURITY.md) for full details and vulnerability reporting.

---

## Automated Tests &amp; Local Development

```bash
# Python backend & SDK E2E tests (10 tests)
python3 tests/test_e2e.py

# TypeScript / Next.js SDK build + tests (5 tests)
cd sdk-ts && npm test

# Run FastAPI backend (port 8000) & dashboard + landing page (port 3032)
python3 start.py
```

---

<div align="center">
  <a href="https://www.brenducate.com/dashboard.html#sandbox">Try the Live Sandbox</a> &nbsp;·&nbsp;
  <a href="https://www.brenducate.com">brenducate.com</a> &nbsp;·&nbsp;
  <a href="https://www.npmjs.com/package/brenducate">npm</a> &nbsp;·&nbsp;
  <a href="https://pypi.org/project/brenducate-sdk/">PyPI</a>
</div>
