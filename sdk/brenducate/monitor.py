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
import inspect
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

from .circuit_breaker import CircuitBreaker, CircuitBreakerException, ExecutionState
from .client import BrenducateClient
from .guardrail import CallGuardrail, GuardrailHost
from .pricing import calculate_token_cost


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


def _classify_breaker_status(exc: CircuitBreakerException) -> str:
    lower = str(exc.reason).lower()
    if "daily" in lower or "blocked" in lower:
        return "BUDGET_BLOCKED"
    return "CIRCUIT_KILLED"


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
    """Dual sync/async context manager wrapping an agent workflow run."""

    def __init__(
        self,
        pulse: "Brenducate",
        agent_id: str,
        model: str,
        tenant_id: str,
        breaker: CircuitBreaker,
    ) -> None:
        self.pulse = pulse
        self.agent_id = agent_id
        self.model = model
        self.tenant_id = tenant_id
        self.breaker = breaker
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

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._token is not None:
            _current_run_scope.reset(self._token)

        latency_ms = int((time.monotonic() - self.start_ms) * 1000)
        status = "DEGRADED" if self.state.was_degraded else "COMPLETED"
        circuit_tripped = False
        guardrail_reason = None

        if exc_type and issubclass(exc_type, CircuitBreakerException):
            status = _classify_breaker_status(exc_val)
            circuit_tripped = True
            guardrail_reason = exc_val.reason

        self.pulse._ship_trace(
            agent_id=self.agent_id,
            tenant_id=self.tenant_id,
            original_model=self.state.original_model or self.model,
            executed_model=self.state.executed_model or self.state.degraded_model or self.model,
            was_degraded=self.state.was_degraded,
            prompt="Context manager trace",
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
                model_for_cost=ctx.state.degraded_model or ctx.model,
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
        """Decorator wrapping sync or async agent workflows with margin & loop guardrails."""
        breaker = circuit_breaker or CircuitBreaker()

        def decorator(fn: Callable) -> Callable:
            if inspect.iscoroutinefunction(fn):
                @functools.wraps(fn)
                async def async_wrapper(*args, **kwargs):
                    return await self._run_async(
                        fn, args, kwargs, agent_id, model, tenant_id, breaker
                    )

                return async_wrapper

            @functools.wraps(fn)
            def sync_wrapper(*args, **kwargs):
                return self._run_sync(
                    fn, args, kwargs, agent_id, model, tenant_id, breaker
                )

            return sync_wrapper

        return decorator

    def _enter_monitored_run(
        self,
        args: tuple,
        kwargs: dict,
        agent_id: str,
        model: str,
        tenant_id: Optional[str],
        breaker: CircuitBreaker,
    ) -> Tuple[str, ExecutionState, str, float, contextvars.Token]:
        effective_tenant = (
            kwargs.get("tenant_id") or tenant_id or self.get_current_tenant_id() or "default"
        )
        resolved_breaker = self._client.policy_store.resolve_breaker(breaker)
        state = ExecutionState(original_model=model, executed_model=model)
        ctx = TraceContext(
            agent_id=agent_id,
            tenant_id=effective_tenant,
            model=model,
            breaker=resolved_breaker,
            state=state,
            pulse=self,
        )
        token = _current_run_scope.set(
            RunScope(
                tenant_id=effective_tenant,
                state=state,
                aggregate_trace=True,
                trace_context=ctx,
            )
        )
        prompt = self._extract_prompt(args, kwargs)
        state.add_step(
            step_type="thought",
            title="Workflow Initiated",
            content=f"Agent '{agent_id}' (tenant='{effective_tenant}') started.",
        )
        return effective_tenant, state, prompt, time.monotonic(), token

    def _record_monitored_error(self, state: ExecutionState, exc: BaseException) -> str:
        if isinstance(exc, CircuitBreakerException):
            state.add_step(
                step_type="guardrail",
                title="Guardrail Triggered",
                content=f"Execution halted: {exc.reason}",
            )
            return _classify_breaker_status(exc)
        state.add_step(
            step_type="guardrail",
            title="Execution Error",
            content=str(exc),
        )
        return "ERROR"

    def _finalize_and_ship(
        self,
        agent_id: str,
        tenant_id: str,
        model: str,
        prompt: str,
        state: ExecutionState,
        start_ms: float,
        result: Any,
        status: str,
        exception: Optional[BaseException],
    ) -> None:
        latency_ms = int((time.monotonic() - start_ms) * 1000)
        if status == "COMPLETED" and result is not None:
            if state.was_degraded:
                status = "DEGRADED"
            state.add_step(
                step_type="final",
                title="Response Completed",
                content=f"Result: {str(result)[:300]}",
            )

        guardrail_reason = None
        circuit_tripped = False
        if isinstance(exception, CircuitBreakerException):
            circuit_tripped = True
            guardrail_reason = exception.reason
        elif status == "ERROR" and exception is not None:
            guardrail_reason = str(exception)

        self._ship_trace(
            agent_id=agent_id,
            tenant_id=tenant_id,
            original_model=state.original_model or model,
            executed_model=state.executed_model or state.degraded_model or model,
            was_degraded=state.was_degraded,
            prompt=prompt,
            state=state,
            status=status,
            latency_ms=latency_ms,
            guardrail_reason=guardrail_reason,
            circuit_tripped=circuit_tripped,
        )

    def _run_sync(self, fn, args, kwargs, agent_id, model, tenant_id, breaker) -> Any:
        effective_tenant, state, prompt, start_ms, token = self._enter_monitored_run(
            args, kwargs, agent_id, model, tenant_id, breaker
        )
        result: Any = None
        status = "COMPLETED"
        exception: Optional[BaseException] = None
        try:
            result = fn(*args, **kwargs)
            self._auto_detect_usage(result, state, state.degraded_model or model, effective_tenant)
        except Exception as exc:
            status = self._record_monitored_error(state, exc)
            exception = exc
        finally:
            _current_run_scope.reset(token)

        self._finalize_and_ship(
            agent_id, effective_tenant, model, prompt, state, start_ms, result, status, exception
        )
        if exception is not None:
            raise exception
        return result

    async def _run_async(self, fn, args, kwargs, agent_id, model, tenant_id, breaker) -> Any:
        effective_tenant, state, prompt, start_ms, token = self._enter_monitored_run(
            args, kwargs, agent_id, model, tenant_id, breaker
        )
        result: Any = None
        status = "COMPLETED"
        exception: Optional[BaseException] = None
        try:
            result = await fn(*args, **kwargs)
            self._auto_detect_usage(result, state, state.degraded_model or model, effective_tenant)
        except Exception as exc:
            status = self._record_monitored_error(state, exc)
            exception = exc
        finally:
            _current_run_scope.reset(token)

        self._finalize_and_ship(
            agent_id, effective_tenant, model, prompt, state, start_ms, result, status, exception
        )
        if exception is not None:
            raise exception
        return result

    def _auto_detect_usage(
        self, result: Any, state: ExecutionState, model: str, tenant_id: str = "default"
    ) -> None:
        if state.total_tokens > 0:
            return
        usage = getattr(result, "usage", None) if not isinstance(result, dict) else result.get("usage")
        if not usage:
            return
        in_tok = (
            usage.get("prompt_tokens", usage.get("input_tokens", 0))
            if isinstance(usage, dict)
            else getattr(usage, "prompt_tokens", getattr(usage, "input_tokens", 0))
        ) or 0
        out_tok = (
            usage.get("completion_tokens", usage.get("output_tokens", 0))
            if isinstance(usage, dict)
            else getattr(usage, "completion_tokens", getattr(usage, "output_tokens", 0))
        ) or 0
        if in_tok or out_tok:
            state.input_tokens += in_tok
            state.output_tokens += out_tok
            added_cost = calculate_token_cost(model, in_tok, out_tok)
            state.cost_usd += added_cost
            if added_cost > 0:
                self._client.policy_store.record_local_spend(tenant_id, added_cost)
            if state.hops == 0:
                state.hops = 1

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
                    "tool_call": None,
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
