export 
function createMockFetch() {
  const requests = [];
  let syncPayload = {
    policy: {
      degrade_after_run_cost_usd: 0.25,
      max_run_cost_usd: 1.5,
      tenant_daily_degrade_usd: 5.0,
      tenant_daily_cap_usd: 25.0,
      max_hops: 12,
      kill_on_infinite_loop: true,
      max_duplicate_calls: 2,
      model_fallback_map: {
        "gpt-5": "gpt-5-mini",
        "claude-sonnet-4-5": "claude-haiku-4-5-20251001",
      },
    },
    period_date: "2026-12-01",
    tenants: {},
  };

  const mockFetch = async (url, init = {}) => {
    const body = init.body ? JSON.parse(init.body) : null;
    requests.push({ url: String(url), method: init.method || "GET", headers: init.headers, body });
    if (String(url).endsWith("/v1/policies/sync")) {
      return new Response(JSON.stringify(syncPayload), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    return new Response(JSON.stringify({ status: "accepted" }), {
      status: 202,
      headers: { "content-type": "application/json" },
    });
  };

  return {
    mockFetch,
    requests,
    setSyncPayload(p) {
      syncPayload = p;
    },
    getShippedTraces() {
      const out = [];
      for (const req of requests) {
        if (req.url.endsWith("/v1/telemetry/traces") && req.body) out.push(req.body);
        if (req.url.endsWith("/v1/telemetry/traces/batch") && req.body?.traces) {
          out.push(...req.body.traces);
        }
      }
      return out;
    },
  };
}

