"""
Brenducate SDK — In-Process Circuit Breaker & Smart Degradation State

Runs strictly in-memory (<1ms) with zero network latency on the critical path.
Raises CircuitBreakerException (or TenantBudgetExceeded) immediately if a
hard limit or infinite tool loop threshold is breached.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

_UNSET = object()

from .pricing import (
    TokenUsage,
    calculate_cost,
    calculate_degradation_savings,
    calculate_token_cost,
    resolve_step_down_model,
)


class CircuitBreakerException(Exception):
    """Raised when a guardrail threshold is crossed and execution is halted."""

    def __init__(
        self,
        reason: str,
        hops: int = 0,
        cost_usd: float = 0.0,
        tokens: int = 0,
        tenant_id: str = "default",
    ):
        self.reason = reason
        self.hops = hops
        self.cost_usd = cost_usd
        self.tokens = tokens
        self.tenant_id = tenant_id
        super().__init__(f"[Brenducate] Guardrail tripped (tenant={tenant_id}): {reason}")


class TenantBudgetExceeded(CircuitBreakerException):
    """Raised when an end-customer tenant breaches its daily or hard spend cap."""


@dataclass(init=False)
class CircuitBreaker:
    """
    In-process guardrail policy for per-run and per-tenant budget protection.

    Any field left unset dynamically syncs with your Brenducate dashboard policy.
    Explicitly passed arguments override the synced dashboard policy for this agent.
    """

    max_hops: int = 12
    max_cost_usd: float = 1.50
    degrade_after_cost_usd: Optional[float] = 0.25
    kill_on_infinite_loop: bool = True
    max_duplicate_calls: int = 2
    fallback_map: Optional[Dict[str, str]] = None
    _explicit: Set[str] = field(default_factory=set, repr=False, compare=False)

    def __init__(
        self,
        max_hops: Any = _UNSET,
        max_cost_usd: Any = _UNSET,
        degrade_after_cost_usd: Any = _UNSET,
        kill_on_infinite_loop: Any = _UNSET,
        max_duplicate_calls: Any = _UNSET,
        fallback_map: Any = _UNSET,
    ) -> None:
        explicit: Set[str] = set()
        if max_hops is not _UNSET:
            self.max_hops = int(max_hops)
            explicit.add("max_hops")
        else:
            self.max_hops = 12

        if max_cost_usd is not _UNSET:
            self.max_cost_usd = float(max_cost_usd)
            explicit.add("max_cost_usd")
        else:
            self.max_cost_usd = 1.50

        if degrade_after_cost_usd is not _UNSET:
            self.degrade_after_cost_usd = (
                None if degrade_after_cost_usd is None else float(degrade_after_cost_usd)
            )
            explicit.add("degrade_after_cost_usd")
        else:
            self.degrade_after_cost_usd = 0.25

        if kill_on_infinite_loop is not _UNSET:
            self.kill_on_infinite_loop = bool(kill_on_infinite_loop)
            explicit.add("kill_on_infinite_loop")
        else:
            self.kill_on_infinite_loop = True

        if max_duplicate_calls is not _UNSET:
            self.max_duplicate_calls = int(max_duplicate_calls)
            explicit.add("max_duplicate_calls")
        else:
            self.max_duplicate_calls = 2

        if fallback_map is not _UNSET:
            self.fallback_map = dict(fallback_map) if fallback_map is not None else None
            explicit.add("fallback_map")
        else:
            self.fallback_map = None

        self._explicit = explicit


@dataclass
class DegradationPlan:
    """Read-only degradation plan awaiting provider adapter confirmation."""

    target_model: str
    source: str  # "sticky" | "run_soft_cap" | "tenant_soft_cap"
    reason: str


@dataclass
class ExecutionState:
    """Mutable runtime state tracked across steps of a single monitored agent run."""

    hops: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    saved_cost_usd: float = 0.0
    original_model: Optional[str] = None
    executed_model: Optional[str] = None
    degraded_model: Optional[str] = None  # Sticky same-family fallback for this run
    was_degraded: bool = False
    steps: List[Dict[str, Any]] = field(default_factory=list)
    _tool_call_history: List[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cached_input_tokens
            + self.cache_creation_tokens
            + self.output_tokens
        )

    def add_step(
        self,
        step_type: str,
        title: str,
        content: str,
        tool_call: Optional[str] = None,
    ) -> None:
        self.steps.append(
            {
                "step_index": len(self.steps) + 1,
                "step_type": step_type,
                "title": title,
                "content": content,
                "tool_call": tool_call,
            }
        )

    def assert_can_continue(
        self,
        breaker: CircuitBreaker,
        tenant_id: str = "default",
    ) -> None:
        """Enforce pre-call per-run hard limits before dispatching an LLM request."""
        if self.hops >= breaker.max_hops:
            raise CircuitBreakerException(
                reason=f"Maximum hop limit reached ({self.hops}/{breaker.max_hops})",
                hops=self.hops,
                cost_usd=self.cost_usd,
                tokens=self.total_tokens,
                tenant_id=tenant_id,
            )
        if self.cost_usd >= breaker.max_cost_usd:
            raise CircuitBreakerException(
                reason=(
                    f"Single-run hard cap reached (${self.cost_usd:.4f} / "
                    f"${breaker.max_cost_usd:.2f})"
                ),
                hops=self.hops,
                cost_usd=self.cost_usd,
                tokens=self.total_tokens,
                tenant_id=tenant_id,
            )

    def plan_degradation(
        self,
        requested_model: str,
        breaker: CircuitBreaker,
        tenant_action: Optional[str] = None,
        tenant_target_model: Optional[str] = None,
        tenant_reason: Optional[str] = None,
    ) -> Optional[DegradationPlan]:
        """Pure read-only degradation planner; mutates nothing until committed."""
        req_lower = (requested_model or "").lower()

        if self.degraded_model:
            if self.degraded_model.lower() != req_lower:
                return DegradationPlan(
                    target_model=self.degraded_model,
                    source="sticky",
                    reason="Run-level sticky Smart Degradation active.",
                )
            return None

        if (
            breaker.degrade_after_cost_usd is not None
            and self.cost_usd >= breaker.degrade_after_cost_usd
        ):
            fallback = resolve_step_down_model(requested_model, breaker.fallback_map)
            if fallback and fallback.lower() != req_lower:
                return DegradationPlan(
                    target_model=fallback,
                    source="run_soft_cap",
                    reason=(
                        f"Run cost ${self.cost_usd:.4f} reached soft cap "
                        f"${breaker.degrade_after_cost_usd:.2f}. Stepping down "
                        f"{requested_model} -> {fallback} for remaining turns."
                    ),
                )

        if tenant_action == "degrade" and tenant_target_model:
            if tenant_target_model.lower() != req_lower:
                return DegradationPlan(
                    target_model=tenant_target_model,
                    source="tenant_soft_cap",
                    reason=tenant_reason or f"Stepping down {requested_model} -> {tenant_target_model}",
                )

        return None

    def commit_degradation(
        self,
        requested_model: str,
        executed_model: str,
        plan: DegradationPlan,
    ) -> bool:
        """Commit sticky Smart Degradation once the adapter confirms the model switch."""
        if not executed_model or executed_model.lower() == (requested_model or "").lower():
            return False
        self.degraded_model = executed_model
        self.was_degraded = True
        if plan.source == "run_soft_cap":
            self.add_step(
                step_type="degrade",
                title="Smart Degradation Activated",
                content=plan.reason,
            )
        elif plan.source == "tenant_soft_cap":
            self.add_step(
                step_type="degrade",
                title="Tenant Soft Cap Degradation",
                content=plan.reason,
            )
        return True

    def record_model_lineage(
        self,
        requested_model: str,
        executed_model: str,
        was_degraded: bool,
    ) -> None:
        """Record original/executed model lineage onto an aggregated run."""
        if not self.original_model:
            self.original_model = requested_model
        self.executed_model = executed_model
        if was_degraded:
            self.was_degraded = True

    def maybe_activate_degradation(
        self,
        requested_model: str,
        breaker: CircuitBreaker,
    ) -> Optional[str]:
        """
        Return the sticky same-family fallback model if this run has already
        crossed `degrade_after_cost_usd`, activating it on the first crossing.
        """
        if self.degraded_model:
            return self.degraded_model
        plan = self.plan_degradation(requested_model, breaker)
        if plan and plan.source == "run_soft_cap":
            self.commit_degradation(requested_model, plan.target_model, plan)
            return plan.target_model
        return None

    def record_hop(
        self,
        breaker: CircuitBreaker,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
        cache_creation_tokens: int = 0,
        reasoning_tokens: int = 0,
        cost_usd: Optional[float] = None,
        saved_cost_usd: float = 0.0,
        tool_call_str: Optional[str] = None,
        step_type: str = "tool",
        title: Optional[str] = None,
        content: Optional[str] = None,
        model_for_cost: Optional[str] = None,
        tenant_id: str = "default",
    ) -> None:
        """
        Record a completed reasoning step or LLM call and enforce local guardrails.
        Raises CircuitBreakerException immediately if any hard threshold is crossed.
        """
        self.hops += 1
        self.input_tokens += input_tokens
        self.cached_input_tokens += cached_input_tokens
        self.cache_creation_tokens += cache_creation_tokens
        self.output_tokens += output_tokens
        self.reasoning_tokens += reasoning_tokens

        usage = TokenUsage(
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            cache_creation_tokens=cache_creation_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
        )

        if cost_usd is not None:
            hop_cost = cost_usd
        elif model_for_cost:
            hop_cost = calculate_cost(model_for_cost, usage)
        else:
            hop_cost = 0.0

        self.cost_usd += hop_cost
        self.saved_cost_usd += saved_cost_usd

        step_title = title or (
            f"Tool Call: {tool_call_str[:40]}..." if tool_call_str else f"Step {self.hops}"
        )
        step_content = content or (tool_call_str or f"Completed hop {self.hops}")
        self.add_step(
            step_type=step_type,
            title=step_title,
            content=step_content,
            tool_call=tool_call_str,
        )

        # Guardrail 1: Maximum hop limit
        if self.hops > breaker.max_hops:
            raise CircuitBreakerException(
                reason=f"Maximum hop limit exceeded ({self.hops} > {breaker.max_hops})",
                hops=self.hops,
                cost_usd=self.cost_usd,
                tokens=self.total_tokens,
                tenant_id=tenant_id,
            )

        # Guardrail 2: Single-run hard cost ceiling
        if self.cost_usd > breaker.max_cost_usd:
            raise CircuitBreakerException(
                reason=f"Single-run hard cap exceeded (${self.cost_usd:.4f} > ${breaker.max_cost_usd:.2f})",
                hops=self.hops,
                cost_usd=self.cost_usd,
                tokens=self.total_tokens,
                tenant_id=tenant_id,
            )

        # Guardrail 3: Repetitive tool loop detection
        if breaker.kill_on_infinite_loop:
            if tool_call_str:
                self._tool_call_history.append(tool_call_str)
                tail = self._tool_call_history[-breaker.max_duplicate_calls - 1:]
                if len(tail) > breaker.max_duplicate_calls and len(set(tail)) == 1:
                    raise CircuitBreakerException(
                        reason=(
                            f"Repetitive tool loop detected ({breaker.max_duplicate_calls + 1}x "
                            f"identical calls): '{tool_call_str[:80]}'"
                        ),
                        hops=self.hops,
                        cost_usd=self.cost_usd,
                        tokens=self.total_tokens,
                        tenant_id=tenant_id,
                    )
            else:
                # Non-tool turn resets consecutive identical tool-call streak
                self._tool_call_history.clear()
