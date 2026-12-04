<div align="center">
  <h1>Brenducate</h1>
  <p><strong>In-Process Per-Tenant Margin Guardrails, Same-Family Smart Degradation &amp; Sub-Millisecond Loop Interception for Python &amp; TypeScript / Next.js</strong></p>
  <p>
    <a href="https://www.brenducate.com/dashboard.html#sandbox"><strong>Live Sandbox (no signup)</strong></a> &nbsp;·&nbsp;
    <a href="https://www.brenducate.com">Website</a> &nbsp;·&nbsp;
    <a href="https://www.npmjs.com/package/brenducate">npm (<code>brenducate</code>)</a> &nbsp;·&nbsp;
    <a href="https://pypi.org/project/brenducate-sdk/">PyPI (<code>brenducate-sdk</code>)</a> &nbsp;·&nbsp;
    <a href="./sdk-ts/LICENSE">MIT License</a>
  </p>
</div>

---

## What Brenducate Does

1. **Per-Tenant Unit Economics:** Attribute every LLM request and token to an end-customer (`with sentinel.tenant("acme_corp"):` or `sentinel.withTenant("acme_corp", ...)`). Spot unprofitable power-users immediately.
2. **Same-Family Smart Degradation:** Automatically step heavy runs or high-spend tenants down within the same provider family (`claude-sonnet-4-5` → `claude-haiku-4-5`, `gpt-5` → `gpt-5-mini`) while keeping tool schemas and prompt caches intact.
3. **Sub-Millisecond In-Process Breakers:** Kill infinite duplicate tool loops and hard spend overruns in memory (`<1ms`) before the next API request leaves your server—zero external proxy latency.
4. **OpenAI, Anthropic &amp; Vercel AI SDK Metering:** Native wrappers for Python (`OpenAI`, `AsyncOpenAI`, `Anthropic`, `AsyncAnthropic`) and TypeScript/Next.js (`openai`, `@anthropic-ai/sdk`, Vercel AI SDK `wrapLanguageModel`). Auto-injects `stream_options={"include_usage": True}` and accurately separates uncached, cached-read, cache-write, and reasoning tokens.
5. **Serverless Safe &amp; Fail-Open:** Background batch queue + `flush()` hooks for Next.js `after()`, Vercel `waitUntil()`, AWS Lambda, and Modal. SDK errors never crash production traffic.

---

## Open-Source TypeScript / Next.js SDK (`sdk-ts/`)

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

---

## Open-Source Python SDK (`sdk/`)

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
        stream=True,
    )
    for chunk in resp:
        pass
```

---

## Security, Privacy &amp; Reliability

- **Zero External Proxy Latency:** Wraps your OpenAI, Anthropic, or Vercel AI SDK client directly in-process. Guardrails evaluate in memory (`<1ms`); telemetry ships asynchronously in the background.
- **Strict Fail-Open Guarantee:** If Brenducate's ingestion API is unreachable or misconfigured, your production LLM calls continue unaffected and never crash user traffic.
- **Metadata-Only Privacy Mode:** Set `capturePrompts: false` (TS), `capture_prompts=False` (Python), or `BRENDUCATE_CAPTURE_PROMPTS=false` to strip all prompt and response bodies so only token counts, model IDs, and spend leave your server.

---

## Automated Tests

```bash
# Python backend & SDK E2E tests (10 tests)
python3 tests/test_e2e.py

# TypeScript / Next.js SDK build + tests (5 tests)
cd sdk-ts && npm test
```

---

## Local Development & Deployment

```bash
# Run FastAPI backend (port 8000) & dashboard + landing page (port 3032)
python3 start.py
```

- **Live App & Sandbox:** https://www.brenducate.com
- **PyPI:** https://pypi.org/project/brenducate-sdk/
- **npm:** https://www.npmjs.com/package/brenducate
