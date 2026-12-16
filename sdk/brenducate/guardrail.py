"""
Brenducate Python SDK — Deep Call-Guardrail Execution Module

Single in-process owner of the guarded LLM call lifecycle across OpenAI and
Anthropic sync/async provider adapters:
  - Tenant header extraction & run-scope binding
  - Pre-call tenant/run cap evaluation & two-phase Smart Degradation commit
  - Canonical, privacy-safe tool-call fingerprinting (<1ms loop detection)
  - Blocked-call telemetry shipping & fail-open orchestration
  - Unified sync & async stream finalization (including close()/aclose())
  - Post-call usage, optimistic spend, and run-state recording

Zero imports from `monitor.py` or `integrations/` (strict one-way dependency DAG).
"""

from dataclasses import dataclass
import hashlib
import inspect
import json
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from .circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerException,
    DegradationPlan,
    ExecutionState,
    TenantBudgetExceeded,
)
from .pricing import TokenUsage, calculate_cost, calculate_degradation_savings

_WRAPPED_ATTR = "_brenducate_wrapped"


# ---------------------------------------------------------------------------
# Idempotency Marker & Tiny Field Helpers
# ---------------------------------------------------------------------------


def is_wrapped(client: Any) -> bool:
    return bool(getattr(client, _WRAPPED_ATTR, False))


def mark_wrapped(client: Any) -> None:
    try:
        setattr(client, _WRAPPED_ATTR, True)
    except Exception:
        pass


def is_async_client(client: Any, method: Any) -> bool:
    if method is not None:
        if inspect.iscoroutinefunction(method):
            return True
        try:
            if inspect.iscoroutinefunction(inspect.unwrap(method)):
                return True
        except Exception:
            pass
    return any("async" in cls.__name__.lower() for cls in type(client).__mro__)


def get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def extract_messages_prompt(messages: Any) -> str:
    if not isinstance(messages, (list, tuple)) or not messages:
        return ""
    last_msg = messages[-1]
    content = get_field(last_msg, "content", "")
    if isinstance(content, list):
        parts = [str(get_field(p, "text", "") or "") for p in content]
        return " ".join(x for x in parts if x)[:500]
    return str(content or "")[:500]


# ---------------------------------------------------------------------------
# Absorbed Tool-Call Fingerprinting (private to CallGuardrail)
# ---------------------------------------------------------------------------


def _canonicalize_args(raw_args: Any) -> str:
    if raw_args is None:
        return ""
    if isinstance(raw_args, str):
        trimmed = raw_args.strip()
        if not trimmed:
            return ""
        try:
            parsed = json.loads(trimmed)
            return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except (ValueError, TypeError):
            return trimmed
    try:
        return json.dumps(
            raw_args,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
            ensure_ascii=False,
        )
    except (ValueError, TypeError):
        return str(raw_args)


def _hash_string_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _format_tool_call_signature(
    calls: Sequence[Tuple[str, Any]],
    capture_prompts: bool,
) -> Optional[str]:
    if not calls:
        return None

    parts = []
    for raw_name, raw_args in calls:
        name = str(raw_name or "").strip()
        if not name:
            continue
        canon_args = _canonicalize_args(raw_args)
        arg_hash = _hash_string_hex(canon_args)
        if not capture_prompts:
            parts.append(f"{name}#{arg_hash}")
        else:
            full = f"{name}({canon_args})"
            if len(full) <= 200:
                parts.append(full)
            else:
                parts.append(f"{name}({canon_args[:140]}...#{arg_hash})")

    return "; ".join(parts) if parts else None


def _strip_tenant_header(
    kwargs: Dict[str, Any],
    active_tenant_id: Optional[str],
    default_tenant: Optional[str],
) -> str:
    extra_headers = kwargs.get("extra_headers")
    if isinstance(extra_headers, dict):
        for k in list(extra_headers.keys()):
            if str(k).lower() == "x-brenducate-tenant":
                val = str(extra_headers[k]).strip()
                copied = dict(extra_headers)
                copied.pop(k, None)
                kwargs["extra_headers"] = copied
                if val:
                    return val
    return active_tenant_id or default_tenant or "default"


# ---------------------------------------------------------------------------
# Internal Host Seam & Data Types
# ---------------------------------------------------------------------------


@dataclass
class GuardrailHost:
    get_policy_store: Callable[[], Any]
    get_current_scope: Callable[[], Any]
    is_capturing_prompts: Callable[[], bool]
    redact_text: Callable[..., str]
    ship_trace: Callable[..., None]


@dataclass
class CompletedCallData:
    usage: TokenUsage
    content_preview: str
    tool_calls: Optional[List[Tuple[str, Any]]] = None


@dataclass
class GuardedCallContext:
    call_kwargs: Dict[str, Any]
    requested_model: str
    executed_model: str
    was_degraded: bool


@dataclass
class _PreparedExecution:
    tenant_id: str
    requested_model: str
    executed_model: str
    was_degraded: bool
    prompt_str: str
    scope: Any
    effective_breaker: CircuitBreaker


# ---------------------------------------------------------------------------
# Unified Sync & Async Guarded Stream Proxies
# ---------------------------------------------------------------------------


class _GuardedStreamBase:
    """Shared lifecycle, idempotent finalization, and attribute delegation for sync/async streams."""

    def __init__(
        self,
        target: Any,
        collector: Any,
        complete: Callable[[CompletedCallData], None],
        is_manager: bool = False,
    ) -> None:
        self._target = target
        self._stream = None if is_manager else target
        self._collector = collector
        self._complete = complete
        self._finalized = False

    def _inspect_safely(self, chunk: Any) -> None:
        try:
            self._collector.inspect(chunk)
        except Exception:
            pass

    def _snapshot_safely(self) -> None:
        on_exit = getattr(self._collector, "on_exit", None)
        if on_exit is not None and self._stream is not None:
            try:
                on_exit(self._stream)
            except Exception:
                pass

    def _finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        try:
            data = self._collector.finish()
        except Exception:
            return
        self._complete(data)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream if self._stream is not None else self._target, name)


class _GuardedSyncStream(_GuardedStreamBase):
    def __init__(
        self,
        target: Any,
        collector: Any,
        complete: Callable[[CompletedCallData], None],
        is_manager: bool = False,
    ) -> None:
        super().__init__(target, collector, complete, is_manager=is_manager)
        self._iter = None if is_manager else iter(target)

    def __iter__(self):
        if self._iter is None and self._stream is not None:
            self._iter = iter(self._stream)
        return self

    def __next__(self):
        try:
            chunk = next(self._iter)
            self._inspect_safely(chunk)
            return chunk
        except StopIteration:
            self._finalize()
            raise

    def __enter__(self):
        if hasattr(self._target, "__enter__"):
            entered = self._target.__enter__()
            self._stream = entered if entered is not None else self._target
        else:
            self._stream = self._target
        if self._iter is None and hasattr(self._stream, "__iter__"):
            self._iter = iter(self._stream)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self._snapshot_safely()
            if hasattr(self._target, "__exit__"):
                self._target.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._finalize()
        return False

    def close(self):
        try:
            self._snapshot_safely()
            target = self._stream if self._stream is not None else self._target
            if hasattr(target, "close"):
                target.close()
        finally:
            self._finalize()


class _GuardedAsyncStream(_GuardedStreamBase):
    def __init__(
        self,
        target: Any,
        collector: Any,
        complete: Callable[[CompletedCallData], None],
        is_manager: bool = False,
    ) -> None:
        super().__init__(target, collector, complete, is_manager=is_manager)
        self._aiter = None if is_manager else target.__aiter__()

    def __aiter__(self):
        if self._aiter is None and self._stream is not None:
            self._aiter = self._stream.__aiter__()
        return self

    async def __anext__(self):
        try:
            chunk = await self._aiter.__anext__()
            self._inspect_safely(chunk)
            return chunk
        except StopAsyncIteration:
            self._finalize()
            raise

    async def __aenter__(self):
        if hasattr(self._target, "__aenter__"):
            entered = await self._target.__aenter__()
            self._stream = entered if entered is not None else self._target
        else:
            self._stream = self._target
        if self._aiter is None and hasattr(self._stream, "__aiter__"):
            self._aiter = self._stream.__aiter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
            self._snapshot_safely()
            if hasattr(self._target, "__aexit__"):
                await self._target.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self._finalize()
        return False

    async def aclose(self):
        try:
            self._snapshot_safely()
            target = self._stream if self._stream is not None else self._target
            if hasattr(target, "aclose"):
                await target.aclose()
        finally:
            self._finalize()


# ---------------------------------------------------------------------------
# Deep CallGuardrail Module
# ---------------------------------------------------------------------------


class CallGuardrail:
    """Single canonical owner of pre-call, streaming, and post-call guardrails."""

    def __init__(
        self,
        host: GuardrailHost,
        agent_id: str,
        provider_label: str,
        default_tenant: Optional[str],
        breaker: CircuitBreaker,
    ) -> None:
        self._host = host
        self._agent_id = agent_id
        self._provider_label = provider_label
        self._default_tenant = default_tenant
        self._breaker = breaker

    def execute_sync(
        self,
        *,
        raw_kwargs: Dict[str, Any],
        default_model: str,
        extract_prompt: Callable[[Dict[str, Any]], str],
        invoke: Callable[[GuardedCallContext], Any],
        invoke_raw: Callable[[], Any],
        handle_response: Callable[[Any, GuardedCallContext, Callable[[CompletedCallData], None]], Any],
        prepare_kwargs: Optional[Callable[[GuardedCallContext], None]] = None,
    ) -> Any:
        setup = self._prepare_or_fail_open(
            raw_kwargs=raw_kwargs,
            default_model=default_model,
            extract_prompt=extract_prompt,
            prepare_kwargs=prepare_kwargs,
        )
        if setup is None:
            return invoke_raw()

        ctx, prepared = setup
        start_time = time.monotonic()
        response = invoke(ctx)
        complete_once = self._make_idempotent_completer(prepared, start_time)

        try:
            return handle_response(response, ctx, complete_once)
        except CircuitBreakerException:
            raise
        except Exception:
            return response

    async def execute_async(
        self,
        *,
        raw_kwargs: Dict[str, Any],
        default_model: str,
        extract_prompt: Callable[[Dict[str, Any]], str],
        invoke: Callable[[GuardedCallContext], Awaitable[Any]],
        invoke_raw: Callable[[], Awaitable[Any]],
        handle_response: Callable[[Any, GuardedCallContext, Callable[[CompletedCallData], None]], Any],
        prepare_kwargs: Optional[Callable[[GuardedCallContext], None]] = None,
    ) -> Any:
        setup = self._prepare_or_fail_open(
            raw_kwargs=raw_kwargs,
            default_model=default_model,
            extract_prompt=extract_prompt,
            prepare_kwargs=prepare_kwargs,
        )
        if setup is None:
            return await invoke_raw()

        ctx, prepared = setup
        start_time = time.monotonic()
        response = await invoke(ctx)
        complete_once = self._make_idempotent_completer(prepared, start_time)

        try:
            return handle_response(response, ctx, complete_once)
        except CircuitBreakerException:
            raise
        except Exception:
            return response

    def wrap_sync_stream(
        self,
        target: Any,
        collector: Any,
        complete: Callable[[CompletedCallData], None],
        is_manager: bool = False,
    ) -> _GuardedSyncStream:
        return _GuardedSyncStream(target, collector, complete, is_manager=is_manager)

    def wrap_async_stream(
        self,
        target: Any,
        collector: Any,
        complete: Callable[[CompletedCallData], None],
        is_manager: bool = False,
    ) -> _GuardedAsyncStream:
        return _GuardedAsyncStream(target, collector, complete, is_manager=is_manager)

    # -----------------------------------------------------------------------
    # Internal Guardrail State Machine
    # -----------------------------------------------------------------------

    def _prepare_or_fail_open(
        self,
        *,
        raw_kwargs: Dict[str, Any],
        default_model: str,
        extract_prompt: Callable[[Dict[str, Any]], str],
        prepare_kwargs: Optional[Callable[[GuardedCallContext], None]],
    ) -> Optional[Tuple[GuardedCallContext, _PreparedExecution]]:
        call_kwargs = dict(raw_kwargs)
        scope = self._host.get_current_scope()
        prompt_str = extract_prompt(call_kwargs)
        requested_model = str(call_kwargs.get("model") or default_model)

        try:
            tenant_id = _strip_tenant_header(
                call_kwargs,
                scope.tenant_id if scope else None,
                self._default_tenant,
            )
            prepared = self._evaluate_pre_call(
                scope=scope,
                tenant_id=tenant_id,
                requested_model=requested_model,
                prompt_str=prompt_str,
            )
            if prepared.was_degraded:
                call_kwargs["model"] = prepared.executed_model
            ctx = GuardedCallContext(
                call_kwargs=call_kwargs,
                requested_model=prepared.requested_model,
                executed_model=prepared.executed_model,
                was_degraded=prepared.was_degraded,
            )
            if prepare_kwargs is not None:
                prepare_kwargs(ctx)
            return ctx, prepared
        except CircuitBreakerException as exc:
            self._ship_blocked_call(scope, exc, requested_model, prompt_str)
            raise
        except Exception:
            return None

    def _evaluate_pre_call(
        self,
        *,
        scope: Any,
        tenant_id: str,
        requested_model: str,
        prompt_str: str,
    ) -> _PreparedExecution:
        run_state: Optional[ExecutionState] = scope.state if scope else None
        policy_store = self._host.get_policy_store()
        effective_breaker = policy_store.resolve_breaker(
            scope.trace_context.breaker if (scope and scope.trace_context) else self._breaker
        )
        if scope and scope.trace_context:
            scope.trace_context.breaker = effective_breaker

        # 1. Synced per-tenant daily cap / manual override block
        action, policy_model, reason = policy_store.check_tenant(
            tenant_id=tenant_id,
            requested_model=requested_model,
            custom_fallback_map=effective_breaker.fallback_map,
        )
        if action == "block":
            raise TenantBudgetExceeded(
                reason=reason or f"Tenant '{tenant_id}' exceeded daily cap.",
                hops=run_state.hops if run_state else 0,
                cost_usd=run_state.cost_usd if run_state else 0.0,
                tokens=run_state.total_tokens if run_state else 0,
                tenant_id=tenant_id,
            )

        # 2. Active run hard limits (identical for trace() and tenant())
        if run_state is not None:
            run_state.assert_can_continue(effective_breaker, tenant_id=tenant_id)

        # 3. Two-phase Smart Degradation: plan then commit
        plan: Optional[DegradationPlan] = None
        if run_state is not None:
            plan = run_state.plan_degradation(
                requested_model=requested_model,
                breaker=effective_breaker,
                tenant_action=action,
                tenant_target_model=policy_model,
                tenant_reason=reason,
            )
        elif action == "degrade" and policy_model and policy_model.lower() != requested_model.lower():
            plan = DegradationPlan(
                target_model=policy_model,
                source="tenant_soft_cap",
                reason=reason or f"Stepping down {requested_model} -> {policy_model}",
            )

        executed_model = requested_model
        was_degraded = False
        if plan is not None and plan.target_model.lower() != requested_model.lower():
            executed_model = plan.target_model
            was_degraded = True
            if run_state is not None:
                run_state.commit_degradation(requested_model, executed_model, plan)

        return _PreparedExecution(
            tenant_id=tenant_id,
            requested_model=requested_model,
            executed_model=executed_model,
            was_degraded=was_degraded,
            prompt_str=prompt_str,
            scope=scope,
            effective_breaker=effective_breaker,
        )

    def _make_idempotent_completer(
        self,
        prepared: _PreparedExecution,
        start_time: float,
    ) -> Callable[[CompletedCallData], None]:
        completed = False

        def complete_once(data: CompletedCallData) -> None:
            nonlocal completed
            if completed:
                return
            completed = True
            latency_ms = int((time.monotonic() - start_time) * 1000)
            try:
                self._complete_call(prepared, data, latency_ms)
            except CircuitBreakerException:
                raise
            except Exception:
                pass

        return complete_once

    def _ship_blocked_call(
        self,
        scope: Any,
        exc: CircuitBreakerException,
        model: str,
        prompt_str: str,
    ) -> None:
        if scope is not None and scope.aggregate_trace:
            return
        state = ExecutionState(
            hops=0,
            original_model=model,
            executed_model=model,
        )
        state.add_step(
            step_type="guardrail",
            title="Guardrail Blocked Request",
            content=exc.reason,
        )
        status = (
            "BUDGET_BLOCKED"
            if isinstance(exc, TenantBudgetExceeded)
            else "CIRCUIT_KILLED"
        )
        self._host.ship_trace(
            agent_id=self._agent_id,
            tenant_id=exc.tenant_id,
            original_model=model,
            executed_model=model,
            was_degraded=False,
            prompt=self._host.redact_text(prompt_str),
            state=state,
            status=status,
            latency_ms=0,
            guardrail_reason=exc.reason,
            circuit_tripped=True,
        )

    def _complete_call(
        self,
        prepared: _PreparedExecution,
        data: CompletedCallData,
        latency_ms: int,
    ) -> None:
        usage = data.usage
        capture_prompts = self._host.is_capturing_prompts()
        cost = calculate_cost(prepared.executed_model, usage)
        savings = (
            calculate_degradation_savings(
                prepared.requested_model, prepared.executed_model, usage
            )
            if prepared.was_degraded
            else 0.0
        )

        self._host.get_policy_store().record_local_spend(prepared.tenant_id, cost)

        safe_prompt = (
            self._host.redact_text(prepared.prompt_str)[:500] or "(no prompt captured)"
        )
        safe_content = self._host.redact_text(
            data.content_preview, placeholder="[redacted]"
        )[:300]
        step_detail = (
            "[redacted: metadata-only mode]"
            if not capture_prompts
            else f"Prompt: {safe_prompt[:120]}\nResponse: {safe_content[:120]}"
        )
        tool_call_str = _format_tool_call_signature(
            data.tool_calls or [], capture_prompts
        )
        degraded_tag = " [Degraded]" if prepared.was_degraded else ""
        breaker = (
            prepared.scope.trace_context.breaker
            if (prepared.scope and prepared.scope.trace_context)
            else prepared.effective_breaker
        )
        hop_kwargs = dict(
            breaker=breaker,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cost_usd=cost,
            saved_cost_usd=savings,
            tool_call_str=tool_call_str,
            step_type="degrade" if prepared.was_degraded else "tool",
            title=f"{self._provider_label} ({prepared.executed_model}){degraded_tag}",
            content=step_detail,
            tenant_id=prepared.tenant_id,
        )

        # Unified trace() scope: accumulate onto parent trace and let trace() ship on exit
        if prepared.scope and prepared.scope.aggregate_trace:
            parent_state: ExecutionState = prepared.scope.state
            parent_state.record_model_lineage(
                prepared.requested_model,
                prepared.executed_model,
                prepared.was_degraded,
            )
            parent_state.record_hop(**hop_kwargs)
            return

        # Standalone or tenant() scope: build 1-hop trace, enforce scoped breakers, and ship
        trace_state = ExecutionState(
            hops=1,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cost_usd=cost,
            saved_cost_usd=savings,
            original_model=prepared.requested_model,
            executed_model=prepared.executed_model,
            was_degraded=prepared.was_degraded,
        )
        trace_state.add_step(step_type="thought", title="User Prompt", content=safe_prompt)
        trace_state.add_step(
            step_type="degrade" if prepared.was_degraded else "final",
            title=f"{self._provider_label} Response ({prepared.executed_model}){degraded_tag}",
            content=safe_content,
        )

        tripped_reason: Optional[str] = None
        breaker_exc: Optional[CircuitBreakerException] = None
        if prepared.scope is not None:
            try:
                prepared.scope.state.record_hop(**hop_kwargs)
            except CircuitBreakerException as exc:
                tripped_reason = exc.reason
                breaker_exc = exc
                trace_state.add_step(
                    step_type="guardrail",
                    title="Guardrail Halted Run",
                    content=exc.reason,
                )

        status = (
            "CIRCUIT_KILLED"
            if tripped_reason is not None
            else ("DEGRADED" if prepared.was_degraded else "COMPLETED")
        )
        self._host.ship_trace(
            agent_id=self._agent_id,
            tenant_id=prepared.tenant_id,
            original_model=prepared.requested_model,
            executed_model=prepared.executed_model,
            was_degraded=prepared.was_degraded,
            prompt=safe_prompt,
            state=trace_state,
            status=status,
            latency_ms=latency_ms,
            guardrail_reason=tripped_reason,
            circuit_tripped=tripped_reason is not None,
        )
        if breaker_exc is not None:
            raise breaker_exc
