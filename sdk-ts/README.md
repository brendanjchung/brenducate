# brenducate (TypeScript / Next.js SDK)

**In-process OpenAI, Anthropic, & Vercel AI SDK margin guardrails — zero external gateway, zero proxy latency, fail-open by design.**

- **Standalone Local-Only Mode:** Omit `apiKey` / `BRENDUCATE_API_KEY` and the SDK makes zero outbound HTTP calls — local loop detection, per-run caps, and Smart Degradation all work offline.
- **Per-Tenant Spend Caps:** Isolate LLM cost per end-customer (`brenducate.withTenant("acme_corp", ...)`).
- **Same-Family Smart Degradation:** Automatically step heavy runs or high-spend tenants down (`claude-sonnet-4-5` → `claude-haiku-4-5`, `gpt-5` → `gpt-5-mini`) while keeping tool schemas intact and warming fallback caches.
- **`<1ms` Loop Interception:** Halt stuck duplicate tool loops in memory before another token is burned.
- **Zero Dependencies & Serverless Safe:** Uses native `fetch()` + `await brenducate.flush()` for Next.js `after()` and Vercel `waitUntil()`.
- **Metadata-Only Privacy Mode:** Pass `capturePrompts: false` (or `BRENDUCATE_CAPTURE_PROMPTS=false`) so zero prompt text leaves your server.

## Install

```bash
npm install brenducate
```

## Quick Start — Next.js App Router + Vercel AI SDK

```ts
import { after } from "next/server";
import { streamText, wrapLanguageModel } from "ai";
import { openai } from "@ai-sdk/openai";
import { Brenducate, CircuitBreaker, brenducateMiddleware } from "brenducate";

const brenducate = new Brenducate({
  // Omit apiKey for 100% local/offline mode (zero outbound network calls)
  apiKey: process.env.BRENDUCATE_API_KEY,
  // capturePrompts: false, // Metadata-only mode
});

export async function POST(req: Request) {
  const { tenantId, prompt } = await req.json();

  const model = wrapLanguageModel({
    model: openai("gpt-5"),
    middleware: brenducateMiddleware({
      client: brenducate,
      circuitBreaker: new CircuitBreaker({ degradeAfterCostUsd: 0.25, maxCostUsd: 1.5 }),
      resolveFallbackModel: (id) => openai(id), // Steps down gpt-5 -> gpt-5-mini automatically
    }),
  });

  const result = await brenducate.withTenant(tenantId, () =>
    streamText({ model, prompt })
  );

  // Serverless-safe background flush after response streams
  after(() => brenducate.flush());
  return result.toDataStreamResponse();
}
```

## Quick Start — OpenAI & Anthropic JS SDKs

```ts
import OpenAI from "openai";
import { Brenducate, CircuitBreaker, wrapOpenAI } from "brenducate";

const brenducate = new Brenducate({ apiKey: process.env.BRENDUCATE_API_KEY });
const openai = wrapOpenAI(new OpenAI(), {
  client: brenducate,
  circuitBreaker: new CircuitBreaker({ degradeAfterCostUsd: 0.25, maxCostUsd: 1.5 }),
});

await brenducate.withTenant("acme_corp", async () => {
  const stream = await openai.chat.completions.create({
    model: "gpt-5",
    messages: [{ role: "user", content: "Analyze Q3 margin drivers" }],
    stream: true,
  });
  for await (const chunk of stream) {
    // stream_options: { include_usage: true } injected automatically
  }
});

await brenducate.flush();
```

## Links

- **Live Sandbox (no signup):** https://www.brenducate.com/dashboard.html#sandbox
- **Website:** https://www.brenducate.com
- **GitHub (MIT Open Source):** https://github.com/brendanjchung/brenducate
