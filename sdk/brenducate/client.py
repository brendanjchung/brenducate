"""
Brenducate SDK — Non-Blocking Background Queue, Policy Sync, & Serverless Flush

Guarantees zero network latency on LLM calls by queuing traces in memory
and flushing via a background daemon thread + explicit flush() / atexit hooks
(required for AWS Lambda, Modal, and short-lived serverless functions).
"""

import atexit
from collections import deque
import sys
import threading
import time
import uuid
import weakref
from typing import Any, Deque, Dict, List, Optional, Tuple

import httpx

from .circuit_breaker import CircuitBreaker
from .pricing import resolve_step_down_model


class PolicyStore:
    """Thread-safe in-memory store for synced guardrails and optimistic per-tenant spend."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.policy: Dict[str, Any] = {}
        self.tenants: Dict[str, Dict[str, Any]] = {}
        self.period_date: Optional[str] = None
        # Unacknowledged local spend (queued, retrying, or in-flight).
        # Intentionally preserved across same-day GET /v1/policies/sync polls!
        self.local_spend_delta: Dict[str, float] = {}
        # Spend acked by a 2xx ingest response that omitted `tenants`; cleared on next sync.
        self.acked_pending_sync: Dict[str, float] = {}
        self.last_sync_at: float = 0.0

    def _handle_period_rollover_locked(self, incoming_date: Optional[str]) -> bool:
        if not incoming_date or not isinstance(incoming_date, str):
            return False
        rolled_over = bool(self.period_date and incoming_date > self.period_date)
        if rolled_over:
            self.tenants.clear()
            self.local_spend_delta.clear()
            self.acked_pending_sync.clear()
        if not self.period_date or incoming_date >= self.period_date:
            self.period_date = incoming_date
        return rolled_over

    def _merge_tenant_locked(self, tid: str, incoming: Dict[str, Any], rolled_over: bool) -> None:
        prev = None if rolled_over else self.tenants.get(tid)
        spent = max(
            float((prev or {}).get("spent_today_usd", 0.0) or 0.0),
            float(incoming.get("spent_today_usd", 0.0) or 0.0),
        )
        merged = dict(incoming)
        merged["spent_today_usd"] = spent
        self.tenants[tid] = merged

    def apply_sync_payload(self, data: Dict[str, Any]) -> None:
        with self._lock:
            if isinstance(data.get("policy"), dict):
                self.policy = dict(data["policy"])
            self._handle_period_rollover_locked(data.get("period_date"))
            if isinstance(data.get("tenants"), dict):
                self.tenants = {
                    tid: dict(incoming)
                    for tid, incoming in data["tenants"].items()
                    if isinstance(incoming, dict)
                }
                # Clear only previously acked spend; preserve unacknowledged local spend!
                self.acked_pending_sync.clear()
            self.last_sync_at = time.monotonic()

    def record_local_spend(self, tenant_id: str, cost_usd: float) -> None:
        if not tenant_id or cost_usd <= 0:
            return
        with self._lock:
            self.local_spend_delta[tenant_id] = (
                self.local_spend_delta.get(tenant_id, 0.0) + cost_usd
            )

    def reconcile_dropped_spend(self, tenant_id: str, cost_usd: float) -> None:
        if not tenant_id or cost_usd <= 0:
            return
        with self._lock:
            remaining = max(0.0, self.local_spend_delta.get(tenant_id, 0.0) - cost_usd)
            if remaining <= 1e-9:
                self.local_spend_delta.pop(tenant_id, None)
            else:
                self.local_spend_delta[tenant_id] = remaining

    def apply_ingest_sync(
        self,
        data: Optional[Dict[str, Any]],
        flushed_spend_by_tenant: Dict[str, float],
    ) -> None:
        """Merge authoritative tenant spend & policy piggybacked on 202 ingest responses."""
        with self._lock:
            payload = data if isinstance(data, dict) else {}
            if isinstance(payload.get("policy"), dict):
                self.policy = dict(payload["policy"])
            rolled_over = self._handle_period_rollover_locked(payload.get("period_date"))
            tenants = payload.get("tenants")
            has_tenants = isinstance(tenants, dict)
            if has_tenants:
                for tid, state in tenants.items():
                    if isinstance(state, dict):
                        self._merge_tenant_locked(tid, state, rolled_over)
                        self.acked_pending_sync.pop(tid, None)
                self.last_sync_at = time.monotonic()

            for tid, flushed_raw in flushed_spend_by_tenant.items():
                flushed = float(flushed_raw or 0.0)
                if flushed <= 0:
                    continue
                remaining = max(0.0, self.local_spend_delta.get(tid, 0.0) - flushed)
                if remaining <= 1e-9:
                    self.local_spend_delta.pop(tid, None)
                else:
                    self.local_spend_delta[tid] = remaining
                if not has_tenants or tid not in tenants:
                    self.acked_pending_sync[tid] = (
                        self.acked_pending_sync.get(tid, 0.0) + flushed
                    )

    def check_tenant(
        self,
        tenant_id: str,
        requested_model: str,
        custom_fallback_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, str, Optional[str]]:
        """
        Sub-millisecond decision engine evaluated before an LLM request fires.
        Returns: (action: "allow" | "degrade" | "block", target_model, reason)
        """
        with self._lock:
            tenant_info = self.tenants.get(tenant_id, {})
            override = tenant_info.get("override_mode", "auto")
            spent_today = (
                float(tenant_info.get("spent_today_usd", 0.0))
                + float(self.local_spend_delta.get(tenant_id, 0.0))
                + float(self.acked_pending_sync.get(tenant_id, 0.0))
            )
            policy = self.policy
            daily_cap = float(policy.get("tenant_daily_cap_usd", 0.0) or 0.0)
            daily_degrade = float(policy.get("tenant_daily_degrade_usd", 0.0) or 0.0)
            synced_map = policy.get("model_fallback_map") or {}

        if override == "blocked":
            return (
                "block",
                requested_model,
                f"Tenant '{tenant_id}' manually blocked via Brenducate dashboard.",
            )

        if daily_cap > 0 and spent_today >= daily_cap:
            return (
                "block",
                requested_model,
                f"Tenant '{tenant_id}' reached daily hard cap (${spent_today:.2f} / ${daily_cap:.2f}).",
            )

        merged_map = {**synced_map, **(custom_fallback_map or {})}
        should_degrade = (override == "force_degrade") or (
            daily_degrade > 0 and spent_today >= daily_degrade
        )
        if should_degrade:
            fallback = resolve_step_down_model(requested_model, merged_map)
            if fallback and fallback.lower() != requested_model.lower():
                reason = (
                    f"Tenant '{tenant_id}' auto-degraded ({requested_model} -> {fallback}; "
                    f"daily spend ${spent_today:.2f})."
                )
                return ("degrade", fallback, reason)

        return ("allow", requested_model, None)

    def resolve_breaker(self, base: Optional[CircuitBreaker] = None) -> CircuitBreaker:
        """
        Merge synced dashboard per-run guardrails with any explicit local overrides
        passed to `CircuitBreaker(...)` in Python code.
        """
        src = base or CircuitBreaker()
        explicit = getattr(src, "_explicit", set())
        with self._lock:
            policy = dict(self.policy)

        if not policy:
            return src

        synced_map = policy.get("model_fallback_map") or None
        merged_map = None
        if synced_map or src.fallback_map:
            merged_map = {**(synced_map or {}), **(src.fallback_map or {})}

        resolved = CircuitBreaker(
            max_hops=(
                src.max_hops
                if "max_hops" in explicit
                else int(policy.get("max_hops", src.max_hops))
            ),
            max_cost_usd=(
                src.max_cost_usd
                if "max_cost_usd" in explicit
                else float(policy.get("max_run_cost_usd", src.max_cost_usd))
            ),
            degrade_after_cost_usd=(
                src.degrade_after_cost_usd
                if "degrade_after_cost_usd" in explicit
                else policy.get("degrade_after_run_cost_usd", src.degrade_after_cost_usd)
            ),
            kill_on_infinite_loop=(
                src.kill_on_infinite_loop
                if "kill_on_infinite_loop" in explicit
                else bool(policy.get("kill_on_infinite_loop", src.kill_on_infinite_loop))
            ),
            max_duplicate_calls=(
                src.max_duplicate_calls
                if "max_duplicate_calls" in explicit
                else int(policy.get("max_duplicate_calls", src.max_duplicate_calls))
            ),
            fallback_map=merged_map,
        )
        return resolved


def _atexit_flush(client_ref: "weakref.ref[BrenducateClient]") -> None:
    client = client_ref()
    if client is not None:
        try:
            client.flush(timeout=2.0)
            client.stop()
        except Exception:
            pass


class _BorrowedAsyncTransport(httpx.AsyncBaseTransport):
    """Delegates async requests without closing a caller-owned transport after aflush()."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._inner.handle_async_request(request)


class BrenducateClient:
    """
    Non-blocking HTTP telemetry client & background policy syncer.
    Fail-open by design: network errors never disrupt the caller's application.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        enable_background_sync: bool = True,
        enable_background_worker: bool = True,
        sync_interval_s: float = 20.0,
        register_atexit: bool = True,
        max_queue_size: int = 2000,
        transport: Optional[httpx.BaseTransport] = None,
        async_transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.offline: bool = not bool(self.api_key)
        cleaned_url = base_url.rstrip("/")
        if cleaned_url == "https://brenducate.com":
            cleaned_url = "https://www.brenducate.com"
        self.base_url = cleaned_url
        self.sync_interval_s = max(5.0, sync_interval_s)
        self.enable_background_sync = False if self.offline else enable_background_sync
        self.enable_background_worker = False if self.offline else enable_background_worker
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "brenducate-sdk/0.2.5",
        }
        self._max_queue_size = max(1, max_queue_size)
        self._queue: Deque[Dict[str, Any]] = deque()
        self._queue_lock = threading.Lock()
        self._warned_codes: set = set()
        self._stop_event = threading.Event()
        self._flush_lock = threading.Lock()
        self._worker_thread: Optional[threading.Thread] = None
        self.policy_store = PolicyStore()

        self._transport = transport
        self._async_transport = async_transport
        self._http_client: Optional[httpx.Client] = None
        if not self.offline:
            if self.enable_background_worker:
                self._start_worker()
            if register_atexit:
                atexit.register(_atexit_flush, weakref.ref(self))

    def _get_client(self, timeout: float = 3.0) -> httpx.Client:
        if self._http_client is None or self._http_client.is_closed:
            client_kwargs: Dict[str, Any] = {
                "timeout": timeout,
                "follow_redirects": True,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            self._http_client = httpx.Client(**client_kwargs)
        return self._http_client

    def _build_batch_request(self, batch: List[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
        if len(batch) == 1:
            return f"{self.base_url}/v1/telemetry/traces", batch[0]
        return f"{self.base_url}/v1/telemetry/traces/batch", {"traces": batch}

    def _start_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="brenducate-telemetry-worker",
            daemon=True,
        )
        self._worker_thread.start()

    @property
    def queued_count(self) -> int:
        with self._queue_lock:
            return len(self._queue)

    def send_trace(self, payload: Dict[str, Any]) -> None:
        """
        Enqueue trace for background delivery in <0.1ms.
        Assigns a stable client-generated UUID `event_id` for idempotent retries.
        No-op in offline/local-only mode (when no api_key is configured).
        """
        if self.offline:
            return
        item = dict(payload)
        if not item.get("event_id"):
            item["event_id"] = str(uuid.uuid4())
        evicted: Optional[Dict[str, Any]] = None
        with self._queue_lock:
            if len(self._queue) >= self._max_queue_size:
                evicted = self._queue.popleft()
            self._queue.append(item)
        if evicted is not None:
            self.policy_store.reconcile_dropped_spend(
                str(evicted.get("tenant_id") or "default"),
                float(evicted.get("cost_usd", 0.0) or 0.0),
            )

    def _drain_batch(self, max_items: int = 50) -> List[Dict[str, Any]]:
        batch: List[Dict[str, Any]] = []
        with self._queue_lock:
            while len(batch) < max_items and self._queue:
                batch.append(self._queue.popleft())
        return batch

    def _requeue_batch(self, batch: List[Dict[str, Any]]) -> None:
        if not batch:
            return
        dropped: List[Dict[str, Any]] = []
        with self._queue_lock:
            available = max(0, self._max_queue_size - len(self._queue))
            to_restore = batch[:available]
            dropped = batch[available:]
            if to_restore:
                self._queue.extendleft(reversed(to_restore))
        for item in dropped:
            self.policy_store.reconcile_dropped_spend(
                str(item.get("tenant_id") or "default"),
                float(item.get("cost_usd", 0.0) or 0.0),
            )

    def _handle_ingest_response(self, res: httpx.Response, batch: List[Dict[str, Any]]) -> str:
        if 200 <= res.status_code < 300:
            flushed_spend: Dict[str, float] = {}
            for item in batch:
                tid = str(item.get("tenant_id") or "default")
                flushed_spend[tid] = flushed_spend.get(tid, 0.0) + float(item.get("cost_usd", 0.0) or 0.0)
            data: Optional[Dict[str, Any]] = None
            try:
                parsed = res.json()
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                pass
            self.policy_store.apply_ingest_sync(data, flushed_spend)
            return "accepted"

        if res.status_code in (408, 429) or res.status_code >= 500:
            self._requeue_batch(batch)
            return "retry"

        if res.status_code not in self._warned_codes:
            self._warned_codes.add(res.status_code)
            try:
                sys.stderr.write(
                    f"[Brenducate] Telemetry batch rejected (HTTP {res.status_code}). Check workspace plan limits or API key.\n"
                )
            except Exception:
                pass
        return "dropped"

    def _post_batch_sync(self, batch: List[Dict[str, Any]], timeout: float = 3.0) -> str:
        if not batch:
            return "accepted"
        url, body = self._build_batch_request(batch)
        try:
            client = self._get_client(timeout=timeout)
            res = client.post(
                url,
                json=body,
                headers=self._headers,
                timeout=timeout,
            )
            return self._handle_ingest_response(res, batch)
        except Exception:
            self._requeue_batch(batch)
            return "retry"  # Fail-open: preserve batch without crashing caller

    async def _post_batch_async(self, batch: List[Dict[str, Any]], timeout: float = 3.0) -> str:
        if not batch:
            return "accepted"
        url, body = self._build_batch_request(batch)
        client_kwargs: Dict[str, Any] = {
            "timeout": timeout,
            "follow_redirects": True,
        }
        if self._async_transport is not None:
            client_kwargs["transport"] = _BorrowedAsyncTransport(self._async_transport)
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                res = await client.post(
                    url,
                    json=body,
                    headers=self._headers,
                )
                return self._handle_ingest_response(res, batch)
        except Exception:
            self._requeue_batch(batch)
            return "retry"

    def sync_policies_now(self, timeout: float = 2.0) -> bool:
        """Fetch latest guardrail limits and per-tenant spend states synchronously."""
        if self.offline:
            return False
        try:
            client = self._get_client(timeout=timeout)
            res = client.get(
                f"{self.base_url}/v1/policies/sync",
                headers=self._headers,
                timeout=timeout,
            )
            if res.status_code == 200:
                self.policy_store.apply_sync_payload(res.json())
                return True
        except Exception:
            pass
        return False

    def _worker_loop(self) -> None:
        next_sync = 0.0
        while not self._stop_event.is_set():
            now = time.monotonic()
            if self.enable_background_sync and now >= next_sync:
                self.sync_policies_now(timeout=2.0)
                next_sync = now + self.sync_interval_s

            batch = self._drain_batch(max_items=50)
            if batch:
                with self._flush_lock:
                    outcome = self._post_batch_sync(batch, timeout=3.0)
                if outcome == "accepted":
                    continue
                self._stop_event.wait(timeout=1.0 if outcome == "retry" else 0.1)
                continue

            # Sleep briefly without spinning CPU
            self._stop_event.wait(timeout=0.25)

    def flush(self, timeout: float = 2.0) -> int:
        """
        Synchronously flush all queued traces. Call at the end of AWS Lambda /
        Modal invocations to ensure zero telemetry loss before container freeze.
        """
        if self.offline:
            return 0
        flushed = 0
        deadline = time.monotonic() + max(0.1, timeout)
        with self._flush_lock:
            while time.monotonic() < deadline:
                batch = self._drain_batch(max_items=50)
                if not batch:
                    break
                remaining = max(0.2, deadline - time.monotonic())
                outcome = self._post_batch_sync(batch, timeout=remaining)
                if outcome == "accepted":
                    flushed += len(batch)
                elif outcome == "retry":
                    break
        return flushed

    async def aflush(self, timeout: float = 2.0) -> int:
        """Async version of flush() for async serverless handlers (e.g. Modal/FastAPI)."""
        if self.offline:
            return 0
        flushed = 0
        deadline = time.monotonic() + max(0.1, timeout)
        while time.monotonic() < deadline:
            batch = self._drain_batch(max_items=50)
            if not batch:
                break
            remaining = max(0.2, deadline - time.monotonic())
            outcome = await self._post_batch_async(batch, timeout=remaining)
            if outcome == "accepted":
                flushed += len(batch)
            elif outcome == "retry":
                break
        return flushed

    def stop(self) -> None:
        self._stop_event.set()
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
