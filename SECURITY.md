# Security Policy

## Architecture & Data Handling

- **Provider API Keys Stay Local:** Brenducate runs in-process inside your Python or TypeScript/Next.js application—not as an external proxy. Your OpenAI and Anthropic API keys never leave your infrastructure and are never transmitted to Brenducate.
- **Metadata-Only Privacy Mode:** By default, Brenducate captures truncated prompt and completion previews for trace debugging; enable metadata-only mode (capturePrompts: false) to strip all prompt/response text locally.
  - TypeScript: `new Brenducate({ capturePrompts: false })`
  - Python: `Brenducate(capture_prompts=False)`
  - Environment variable (both SDKs): `BRENDUCATE_CAPTURE_PROMPTS=false`
  When enabled, only `tenant_id`, model IDs, token counts, latency, and guardrail status are sent.
- **Fail-Open Reliability:** Telemetry ships asynchronously in the background. If the Brenducate ingestion API is unreachable, your production LLM calls continue unaffected.

## Reporting a Vulnerability

**Do not** report security vulnerabilities through public GitHub issues.

Instead, contact **brendan@brenducate.com** with details and reproduction steps. You will receive a direct response from the founder within 24 hours.
