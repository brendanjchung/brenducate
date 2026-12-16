"""
Brenducate Python SDK — Canonical Call Guardrail Lifecycle

Single source of truth shared across OpenAI and Anthropic sync/async adapters.
"""

from dataclasses import dataclass
import inspect
from typing import Any, Dict, List, Optional, Tuple

from ..circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerException,
    ExecutionState,
    TenantBudgetExceeded,
)
from ..monitor import Brenducate, RunScope
from ..pricing import TokenUsage, calculate_cost, calculate_degradation_savings
from ._tool_fingerprint import format_tool_call_signature

_WRAPPED_ATTR = "_brenducate_wrapped"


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


def extract_tenant_header(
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


def extract_messages_prompt(messages: Any) -> str:
    if not isinstance(messages, (list, tuple)) or not messages:
        return ""
    last_msg = messages[-1]
    content = get_field(last_msg, "content", "")
    if isinstance(content, list):
        parts = [str(get_field(p, "text", "") or "") for p in content]
        return " ".join(x for x in parts if x)[:500]
    return str(content or "")[:500]


@dataclass
class PreparedCall:
    call_kwargs: Dict[str, Any]
    tenant_id: str
    requested_model: str
    executed_model: str
    was_degraded: bool
    prompt_str: str
    scope: Optional[RunScope]
    effective_breaker: CircuitBreaker


def evaluate_pre_call_guardrails(
    pulse: Brenducate,
    breaker: CircuitBreaker,
    default_tenant: Optional[str],
    raw_kwargs: Dict[str, Any],
    default_model: str,
    prompt_str: str,
) -> PreparedCall:
    call_kwargs = dict(raw_kwargs)
    scope = Brenducate.get_current_scope()
    tenant_id = extract_tenant_header(
        call_kwargs, scope.tenant_id if scope else None, default_tenant
    )
    requested_model = call_kwargs.get("model", default_model)
    run_state = scope.state if scope else None
    effective_breaker = pulse._client.policy_store.resolve_breaker(
        scope.trace_context.breaker if (scope and scope.trace_context) else breaker
    )
    if scope and scope.trace_context:
        scope.trace_context.breaker = effective_breaker

    # 1. Synced tenant daily cap / manual override block
    action, policy_model, reason = pulse._client.policy_store.check_tenant(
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

    # 2. Active run hard limits (works identically for trace() and tenant())
    if run_state:
        if run_state.hops >= effective_breaker.max_hops:
            raise CircuitBreakerException(
                reason=f"Maximum hop limit reached ({run_state.hops}/{effective_breaker.max_hops})",
                hops=run_state.hops,
                cost_usd=run_state.cost_usd,
                tokens=run_state.total_tokens,
                tenant_id=tenant_id,
            )
        if run_state.cost_usd >= effective_breaker.max_cost_usd:
            raise CircuitBreakerException(
                reason=f"Single-run hard cap reached (${run_state.cost_usd:.4f} / ${effective_breaker.max_cost_usd:.2f})",
                hops=run_state.hops,
                cost_usd=run_state.cost_usd,
                tokens=run_state.total_tokens,
                tenant_id=tenant_id,
            )

    # 3. Sticky same-family Smart Degradation
    executed_model = requested_model
    was_degraded = False

    if run_state and run_state.degraded_model:
        executed_model = run_state.degraded_model
        was_degraded = executed_model.lower() != requested_model.lower()
    elif run_state:
        step_down = run_state.maybe_activate_degradation(requested_model, effective_breaker)
        if step_down:
            executed_model = step_down
            was_degraded = True

    if not was_degraded and action == "degrade" and policy_model:
        executed_model = policy_model
        was_degraded = executed_model.lower() != requested_model.lower()
        if run_state and was_degraded:
            run_state.degraded_model = executed_model
            run_state.was_degraded = True
            run_state.add_step(
                step_type="degrade",
                title="Tenant Soft Cap Degradation",
                content=reason or f"Stepping down {requested_model} -> {executed_model}",
            )

    if was_degraded:
        call_kwargs["model"] = executed_model

    return PreparedCall(
        call_kwargs=call_kwargs,
        tenant_id=tenant_id,
        requested_model=requested_model,
        executed_model=executed_model,
        was_degraded=was_degraded,
        prompt_str=prompt_str,
        scope=scope,
        effective_breaker=effective_breaker,
    )


def complete_call(
    pulse: Brenducate,
    agent_id: str,
    provider_label: str,
    prepared: PreparedCall,
    usage: TokenUsage,
    content_preview: str,
    latency_ms: int,
    tool_calls: Optional[List[Tuple[str, Any]]] = None,
) -> None:
    cost = calculate_cost(prepared.executed_model, usage)
    savings = (
        calculate_degradation_savings(prepared.requested_model, prepared.executed_model, usage)
        if prepared.was_degraded
        else 0.0
    )

    pulse._client.policy_store.record_local_spend(prepared.tenant_id, cost)

    safe_prompt = pulse.redact_text(prepared.prompt_str)[:500] or "(no prompt captured)"
    safe_content = pulse.redact_text(content_preview, placeholder="[redacted]")[:300]
    step_detail = (
        "[redacted: metadata-only mode]"
        if not pulse.capture_prompts
        else f"Prompt: {safe_prompt[:120]}\nResponse: {safe_content[:120]}"
    )
    tool_call_str = format_tool_call_signature(tool_calls or [], pulse.capture_prompts)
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
        title=f"{provider_label} ({prepared.executed_model}){degraded_tag}",
        content=step_detail,
        tenant_id=prepared.tenant_id,
    )

    # Unified trace() scope: accumulate onto parent trace and let trace() ship on exit
    if prepared.scope and prepared.scope.aggregate_trace:
        parent_state = prepared.scope.state
        if not parent_state.original_model:
            parent_state.original_model = prepared.requested_model
        parent_state.executed_model = prepared.executed_model
        if prepared.was_degraded:
            parent_state.was_degraded = True
        parent_state.record_hop(**hop_kwargs)
        parent_state.maybe_activate_degradation(prepared.requested_model, breaker)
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
        title=f"{provider_label} Response ({prepared.executed_model}){degraded_tag}",
        content=safe_content,
    )

    tripped_reason: Optional[str] = None
    breaker_exc: Optional[CircuitBreakerException] = None
    if prepared.scope is not None:
        try:
            prepared.scope.state.record_hop(**hop_kwargs)
            prepared.scope.state.maybe_activate_degradation(prepared.requested_model, breaker)
        except CircuitBreakerException as exc:
            tripped_reason = exc.reason
            breaker_exc = exc
            trace_state.add_step(
                step_type="guardrail", title="Guardrail Halted Run", content=exc.reason
            )

    status = (
        "CIRCUIT_KILLED"
        if tripped_reason is not None
        else ("DEGRADED" if prepared.was_degraded else "COMPLETED")
    )
    pulse._ship_trace(
        agent_id=agent_id,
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
