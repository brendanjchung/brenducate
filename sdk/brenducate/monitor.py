"""
Brenducate SDK — Core Monitor, Unified RunScope, & Trace Runner

Supports:
  - `with sentinel.tenant("acme_corp"):` for clean multi-tenant attribution & scoped breakers
  - `with sentinel.trace(agent_id="bot", tenant_id="acme_corp"):`
  - `@sentinel.monitor(agent_id="bot", tenant_id="acme_corp")` (sync & async)
  - `sentinel.flush()` / `await sentinel.aflush()` for serverless runtimes
"""

import contextvars
import functools
import hashlib
import inspect
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerException,
    ExecutionState,
    TenantBudgetExceeded,
)
from .client import BrenducateClient
from .guardrail import CallGuardrail, GuardrailHost
from .pricing import extract_anthropic_usage, extract_openai_usage


@dataclass
class TraceContext:
    """Active trace execution context propagated across async tasks and threads."""

    agent_id: str
    tenant_id: str
    model: str
    breaker: CircuitBreaker
    state: ExecutionState
    pulse: "Brenducate"


@dataclass
class RunScope:
    """Unified per-request scope stored in a single ContextVar for both tenant() and trace()."""

    tenant_id: str
    state: ExecutionState
    aggregate_trace: bool = False
    trace_context: Optional[TraceContext] = None


_current_run_scope: contextvars.ContextVar[Optional[RunScope]] = (
    contextvars.ContextVar("_current_run_scope", default=None)
)


_HASHED_TOOL_PART_RE = re.compile(r"^[^(#;\s]+#[0-9a-f]{16}$")


def _classify_breaker_status(exc: CircuitBreakerException) -> str:
    lower = str(exc.reason).lower()
    if isinstance(exc, TenantBudgetExceeded) or "daily" in lower or "blocked" in lower:
        return "BUDGET_BLOCKED"
    return "CIRCUIT_KILLED"


def _sanitize_step_tool_call(
    tool_call: Optional[str], capture_prompts: bool
) -> Optional[str]:
    if tool_call is None or capture_prompts:
        return tool_call
    cleaned = tool_call.strip()
    if not cleaned:
        return None
    parts = [p.strip() for p in cleaned.split(";")]
    if all(_HASHED_TOOL_PART_RE.match(p) for p in parts):
        return "; ".join(parts)
    raw_prefix = cleaned.split("(", 1)[0].split("#", 1)[0].strip()
    safe_prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_prefix).strip("_") or "tool"
    digest = hashlib.sha256(cleaned.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"{safe_prefix}#{digest}"


def _has_usage_field(usage: Any, name: str) -> Any:
    return usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)


class _TenantScope:
    """Dual sync/async context manager setting active tenant_id and scoped run state."""

    def __init__(self, tenant_id: str) -> None:
        self.tenant_id = tenant_id
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> str:
        scope = RunScope(tenant_id=self.tenant_id, state=ExecutionState(), aggregate_trace=False)
        self._token = _current_run_scope.set(scope)
        return self.tenant_id

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._token is not None:
            _current_run_scope.reset(self._token)
        return False

    async def __aenter__(self) -> str:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        return self.__exit__(exc_type, exc_val, exc_tb)


class _TraceContextManager:
    """Unified dual sync/async run-lifecycle context manager for trace() and @monitor()."""

    def __init__(
        self,
        pulse: "Brenducate",
        agent_id: str,
        model: str,
        tenant_id: str,
        breaker: CircuitBreaker,
        prompt: str = "Context manager trace",
    ) -> None:
        self.pulse = pulse
        self.agent_id = agent_id
        self.model = model
        self.tenant_id = tenant_id
        self.breaker = breaker
        self.prompt = prompt
        self.state = ExecutionState(original_model=model, executed_model=model)
        self.start_ms = 0.0
        self._token: Optional[contextvars.Token] = None

    def __enter__(self) -> "_TraceContextManager":
        self.start_ms = time.monotonic()
        ctx = TraceContext(
            agent_id=self.agent_id,
            tenant_id=self.tenant_id,
            model=self.model,
            breaker=self.breaker,
            state=self.state,
            pulse=self.pulse,
        )
        scope = RunScope(
            tenant_id=self.tenant_id,
            state=self.state,
            aggregate_trace=True,
            trace_context=ctx,
        )
        self._token = _current_run_scope.set(scope)
        return self

    def record_step(self, *args, **kwargs) -> None:
        self.pulse.record_step(*args, **kwargs)

    def finalize_monitored_result(self, result: Any) -> None:
        """Auto-detect raw LLM usage on @monitor return and enforce pricing/breakers."""
        if self.state.total_tokens == 0 and result is not None:
            usage = (
                result.get("usage")
                if isinstance(result, dict)
                else getattr(result, "usage", None)
            )
            if usage is not None:
                has_anthropic_cache = (
                    _has_usage_field(usage, "cache_read_input_tokens") is not None
                    or _has_usage_field(usage, "cache_creation_input_tokens") is not None
                )
                is_anthropic = (
                    _has_usage_field(usage, "prompt_tokens") is None
                    and _has_usage_field(usage, "input_tokens_details") is None
                    and _has_usage_field(usage, "output_tokens_details") is None
                    and (has_anthropic_cache or _has_usage_field(usage, "input_tokens") is not None)
                )
                parsed = (
                    extract_anthropic_usage(usage)
                    if is_anthropic
                    else extract_openai_usage(usage)
                )
                if parsed.total_tokens > 0:
                    self.pulse.record_step(
                        step_type="final",
                        title="Response Completed",
                        content=f"Result: {str(result)[:300]}",
                        input_tokens=parsed.input_tokens,
                        output_tokens=parsed.output_tokens,
                        cached_input_tokens=parsed.cached_input_tokens,
                        cache_creation_tokens=parsed.cache_creation_tokens,
                        reasoning_tokens=parsed.reasoning_tokens,
                    )
                    return

        if result is not None:
            self.state.add_step(
                step_type="final",
                title="Response Completed",
                content=f"Result: {str(result)[:300]}",
            )

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._token is not None:
            _current_run_scope.reset(self._token)

        latency_ms = int((time.monotonic() - self.start_ms) * 1000)
        status = "DEGRADED" if self.state.was_degraded else "COMPLETED"
        circuit_tripped = False
        guardrail_reason = None

        if exc_val is not None or exc_type is not None:
            if isinstance(exc_val, CircuitBreakerException) or (
                exc_type is not None and issubclass(exc_type, CircuitBreakerException)
            ):
                reason = getattr(exc_val, "reason", str(exc_val))
                status = (
                    _classify_breaker_status(exc_val)
                    if isinstance(exc_val, CircuitBreakerException)
                    else "CIRCUIT_KILLED"
                )
                circuit_tripped = True
                guardrail_reason = reason
                if not self.state.steps or self.state.steps[-1].get("step_type") != "guardrail":
                    self.state.add_step(
                        step_type="guardrail",
                        title="Guardrail Triggered",
                        content=f"Execution halted: {reason}",
                    )
            else:
                status = "ERROR"
                guardrail_reason = (
                    str(exc_val) if exc_val is not None else exc_type.__name__
                )[:300]
                self.state.add_step(
                    step_type="guardrail",
                    title="Execution Error",
                    content=guardrail_reason,
                )

        self.pulse._ship_trace(
            agent_id=self.agent_id,
            tenant_id=self.tenant_id,
            original_model=self.state.original_model or self.model,
            executed_model=self.state.executed_model or self.state.degraded_model or self.model,
            was_degraded=self.state.was_degraded,
            prompt=self.prompt,
            state=self.state,
            status=status,
            latency_ms=latency_ms,
            guardrail_reason=guardrail_reason,
            circuit_tripped=circuit_tripped,
        )
        return False

    async def __aenter__(self) -> "_TraceContextManager":
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        return self.__exit__(exc_type, exc_val, exc_tb)


class Brenducate:
    """
    Main SDK entry point for Brenducate Per-Tenant Margin Guardrails.
    Omit `api_key` / `BRENDUCATE_API_KEY` to run 100% locally/offline.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        environment: str = "production",
        verbose: bool = False,
        enable_background_sync: bool = True,
        enable_background_worker: bool = True,
        register_atexit: bool = True,
        capture_prompts: Optional[bool] = None,
        transport: Optional[Any] = None,
        async_transport: Optional[Any] = None,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("BRENDUCATE_API_KEY", "")
        ).strip()
        self.offline: bool = not bool(self.api_key)
        self.base_url = (
            base_url
            or os.getenv("BRENDUCATE_BASE_URL", "https://www.brenducate.com")
        ).rstrip("/")
        self.environment = environment
        self.verbose = verbose
        if capture_prompts is None:
            env_cap = os.getenv("BRENDUCATE_CAPTURE_PROMPTS", "true").strip().lower()
            self.capture_prompts = env_cap not in ("0", "false", "no", "off")
        else:
            self.capture_prompts = bool(capture_prompts)
        self._client = BrenducateClient(
            api_key=self.api_key,
            base_url=self.base_url,
            enable_background_sync=(False if self.offline else enable_background_sync),
            enable_background_worker=(False if self.offline else enable_background_worker),
            register_atexit=(False if self.offline else register_atexit),
            transport=transport,
            async_transport=async_transport,
        )

    def _create_guardrail(
        self,
        *,
        agent_id: str,
        provider_label: str,
        default_tenant: Optional[str],
        breaker: CircuitBreaker,
    ) -> CallGuardrail:
        """Internal factory binding a deep CallGuardrail module to this Brenducate instance."""
        host = GuardrailHost(
            get_policy_store=lambda: self._client.policy_store,
            get_current_scope=Brenducate.get_current_scope,
            is_capturing_prompts=lambda: self.capture_prompts,
            redact_text=self.redact_text,
            ship_trace=self._ship_trace,
        )
        return CallGuardrail(
            host=host,
            agent_id=agent_id,
            provider_label=provider_label,
            default_tenant=default_tenant,
            breaker=breaker,
        )

    def redact_text(
        self, text: Optional[str], placeholder: str = "[redacted: metadata-only mode]"
    ) -> str:
        """Strip prompt/response bodies when metadata-only privacy mode is active."""
        return (text or "") if self.capture_prompts else placeholder

    @classmethod
    def get_current_scope(cls) -> Optional[RunScope]:
        return _current_run_scope.get()

    @classmethod
    def get_current_context(cls) -> Optional[TraceContext]:
        scope = _current_run_scope.get()
        return scope.trace_context if scope else None

    @classmethod
    def get_current_tenant_id(cls) -> Optional[str]:
        scope = _current_run_scope.get()
        return scope.tenant_id if scope else None

    @classmethod
    def get_current_tenant_state(cls) -> Optional[ExecutionState]:
        scope = _current_run_scope.get()
        return scope.state if (scope and not scope.aggregate_trace) else None

    def tenant(self, tenant_id: str) -> _TenantScope:
        """Bind end-customer `tenant_id` (and scoped per-run breakers) for all nested LLM calls."""
        return _TenantScope(tenant_id=tenant_id)

    def trace(
        self,
        agent_id: str,
        model: str = "claude-sonnet-4",
        tenant_id: Optional[str] = None,
        circuit_breaker: Optional[CircuitBreaker] = None,
        prompt: Optional[str] = None,
    ) -> _TraceContextManager:
        """Sync & async context manager wrapping a multi-step agent execution."""
        effective_tenant = tenant_id or self.get_current_tenant_id() or "default"
        resolved_breaker = self._client.policy_store.resolve_breaker(circuit_breaker)
        return _TraceContextManager(
            pulse=self,
            agent_id=agent_id,
            model=model,
            tenant_id=effective_tenant,
            breaker=resolved_breaker,
            prompt=prompt if prompt is not None else "Context manager trace",
        )

    def sync_policies_now(self, timeout: float = 2.0) -> bool:
        """Synchronously pull the latest guardrail policy and tenant spend states."""
        return self._client.sync_policies_now(timeout=timeout)

    def flush(self, timeout: float = 2.0) -> int:
        return self._client.flush(timeout=timeout)

    async def aflush(self, timeout: float = 2.0) -> int:
        return await self._client.aflush(timeout=timeout)

    def stop(self) -> None:
        """Stop background telemetry delivery and close the HTTP client without flushing."""
        self._client.stop()

    def close(self) -> None:
        self._client.flush(timeout=2.0)
        self._client.stop()

    def record_step(
        self,
        step_type: str = "tool",
        title: Optional[str] = None,
        content: Optional[str] = None,
        tool_call_str: Optional[str] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_creation_tokens: int = 0,
        reasoning_tokens: int = 0,
        cost_usd: Optional[float] = None,
    ) -> None:
        """Manually record a step inside an active `@monitor` or `with trace(...)` run."""
        ctx = self.get_current_context()
        if not ctx:
            return
        prev_cost = ctx.state.cost_usd
        try:
            ctx.state.record_hop(
                breaker=ctx.breaker,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_creation_tokens=cache_creation_tokens,
                reasoning_tokens=reasoning_tokens,
                cost_usd=cost_usd,
                tool_call_str=tool_call_str,
                step_type=step_type,
                title=title,
                content=content,
                model_for_cost=ctx.state.executed_model or ctx.state.degraded_model or ctx.model,
                tenant_id=ctx.tenant_id,
            )
        finally:
            delta = ctx.state.cost_usd - prev_cost
            if delta > 0:
                self._client.policy_store.record_local_spend(ctx.tenant_id, delta)

    def monitor(
        self,
        agent_id: str,
        model: str = "claude-sonnet-4",
        tenant_id: Optional[str] = None,
        circuit_breaker: Optional[CircuitBreaker] = None,
    ) -> Callable:
        """Decorator wrapping sync or async agent workflows via the unified trace() lifecycle."""
        breaker = circuit_breaker or CircuitBreaker()

        def _open_run(args: tuple, kwargs: dict) -> _TraceContextManager:
            effective_tenant = (
                kwargs.get("tenant_id") or tenant_id or self.get_current_tenant_id() or "default"
            )
            prompt = self._extract_prompt(args, kwargs)
            run = self.trace(
                agent_id=agent_id,
                model=model,
                tenant_id=effective_tenant,
                circuit_breaker=breaker,
                prompt=prompt,
            )
            run.state.add_step(
                step_type="thought",
                title="Workflow Initiated",
                content=f"Agent '{agent_id}' (tenant='{effective_tenant}') started.",
            )
            return run

        def decorator(fn: Callable) -> Callable:
            if inspect.iscoroutinefunction(fn):
                @functools.wraps(fn)
                async def async_wrapper(*args, **kwargs):
                    async with _open_run(args, kwargs) as run:
                        result = await fn(*args, **kwargs)
                        run.finalize_monitored_result(result)
                        return result

                return async_wrapper

            @functools.wraps(fn)
            def sync_wrapper(*args, **kwargs):
                with _open_run(args, kwargs) as run:
                    result = fn(*args, **kwargs)
                    run.finalize_monitored_result(result)
                    return result

            return sync_wrapper

        return decorator

    def _extract_prompt(self, args: tuple, kwargs: dict) -> str:
        for key in ("prompt", "query", "goal", "task", "message", "input"):
            if key in kwargs and isinstance(kwargs[key], str):
                return kwargs[key][:500]
        for arg in args:
            if isinstance(arg, str):
                return arg[:500]
        return "(no prompt captured)"

    def _ship_trace(
        self,
        agent_id: str,
        tenant_id: str,
        original_model: str,
        executed_model: str,
        was_degraded: bool,
        prompt: str,
        state: ExecutionState,
        status: str,
        latency_ms: int,
        guardrail_reason: Optional[str],
        circuit_tripped: bool,
    ) -> None:
        shipped_prompt = self.redact_text(prompt)[:500]
        shipped_steps = (
            state.steps
            if self.capture_prompts
            else [
                {
                    "step_index": s.get("step_index", i + 1),
                    "step_type": s.get("step_type", "tool"),
                    "title": s.get("title", "Step"),
                    "content": "[redacted: metadata-only mode]",
                    "tool_call": _sanitize_step_tool_call(
                        s.get("tool_call"), self.capture_prompts
                    ),
                }
                for i, s in enumerate(state.steps)
            ]
        )
        payload = {
            "tenant_id": tenant_id,
            "agent_id": agent_id,
            "original_model": original_model,
            "executed_model": executed_model,
            "was_degraded": was_degraded,
            "prompt": shipped_prompt,
            "status": status,
            "input_tokens": state.input_tokens,
            "cached_input_tokens": state.cached_input_tokens,
            "cache_creation_tokens": state.cache_creation_tokens,
            "output_tokens": state.output_tokens,
            "reasoning_tokens": state.reasoning_tokens,
            "cost_usd": round(state.cost_usd, 6),
            "estimated_savings_usd": round(state.saved_cost_usd, 6),
            "latency_ms": latency_ms,
            "hops": state.hops,
            "circuit_tripped": circuit_tripped,
            "guardrail_reason": guardrail_reason,
            "steps": shipped_steps,
            "environment": self.environment,
        }

        if self.verbose:
            tag = "DEGRADED" if was_degraded else status
            print(
                f"[Brenducate] tenant='{tenant_id}' | agent='{agent_id}' | "
                f"model={executed_model} | status={tag} | cost=${state.cost_usd:.4f} "
                f"| saved=${state.saved_cost_usd:.4f}"
            )

        self._client.send_trace(payload)


# Backward-compatible alias if existing code imports AgentPulse directly
AgentPulse = Brenducate
