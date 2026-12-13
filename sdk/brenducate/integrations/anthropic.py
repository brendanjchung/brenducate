"""
Brenducate SDK — Anthropic Sync & Async Client Auto-Instrumentation

Supports both `Anthropic` and `AsyncAnthropic` across:
  - `client.messages.create(...)` (non-streaming and `stream=True`)
  - `client.messages.stream(...)` context manager (`with` / `async with`)

Accurately tracks Anthropic additive prompt caching buckets
(`input_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`)
and executes same-family step-downs (e.g. Sonnet -> Haiku) preserving cache structure.
"""

import functools
import inspect
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from ..circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerException,
    ExecutionState,
    TenantBudgetExceeded,
)
from ..monitor import Brenducate
from ..pricing import calculate_cost, calculate_degradation_savings, extract_anthropic_usage
from ._tool_fingerprint import format_tool_call_signature


def _extract_tenant_header(kwargs: Dict[str, Any], default_tenant: Optional[str]) -> str:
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
    return Brenducate.get_current_tenant_id() or default_tenant or "default"


def _extract_anthropic_prompt(kwargs: Dict[str, Any]) -> str:
    messages = kwargs.get("messages")
    if isinstance(messages, (list, tuple)) and messages:
        last_msg = messages[-1]
        content = (
            last_msg.get("content", "")
            if isinstance(last_msg, dict)
            else getattr(last_msg, "content", "")
        )
        if isinstance(content, list):
            parts = [
                p.get("text", "") if isinstance(p, dict) else getattr(p, "text", "")
                for p in content
            ]
            return " ".join(x for x in parts if x)[:500]
        return str(content or "")[:500]
    return ""


def _prepare_anthropic_call(
    pulse: Brenducate,
    breaker: CircuitBreaker,
    default_tenant: Optional[str],
    kwargs: Dict[str, Any],
) -> Tuple[Dict[str, Any], str, str, str, bool, str, Any, Optional[ExecutionState], CircuitBreaker]:
    call_kwargs = dict(kwargs)
    tenant_id = _extract_tenant_header(call_kwargs, default_tenant)
    requested_model = call_kwargs.get("model", "claude-sonnet-4-20250514")
    prompt_str = _extract_anthropic_prompt(call_kwargs)
    ctx = Brenducate.get_current_context()
    run_state = ctx.state if ctx else Brenducate.get_current_tenant_state()
    effective_breaker = pulse._client.policy_store.resolve_breaker(ctx.breaker if ctx else breaker)
    if ctx:
        ctx.breaker = effective_breaker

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

    return (
        call_kwargs,
        tenant_id,
        requested_model,
        executed_model,
        was_degraded,
        prompt_str,
        ctx,
        None if ctx else run_state,
        effective_breaker,
    )


def _extract_anthropic_preview(response: Any) -> str:
    content = getattr(response, "content", None)
    if isinstance(content, (list, tuple)) and content:
        parts = []
        for block in content:
            txt = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if txt:
                parts.append(txt)
        return " ".join(parts)[:300]
    return ""


def _extract_anthropic_tool_calls(response: Any) -> List[Tuple[str, Any]]:
    content = response.get("content") if isinstance(response, dict) else getattr(response, "content", None)
    if not isinstance(content, (list, tuple)):
        return []
    calls: List[Tuple[str, Any]] = []
    for block in content:
        btype = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
        if btype == "tool_use":
            name = block.get("name") if isinstance(block, dict) else getattr(block, "name", None)
            binput = block.get("input") if isinstance(block, dict) else getattr(block, "input", None)
            if name:
                calls.append((str(name), binput if binput is not None else {}))
    return calls


def _record_anthropic_result(
    pulse: Brenducate,
    agent_id: str,
    tenant_id: str,
    requested_model: str,
    executed_model: str,
    was_degraded: bool,
    prompt_str: str,
    content_preview: str,
    usage_obj: Any,
    latency_ms: int,
    ctx: Any,
    tool_calls: Optional[List[Tuple[str, Any]]] = None,
    run_state: Optional[ExecutionState] = None,
    effective_breaker: Optional[CircuitBreaker] = None,
) -> None:
    usage = extract_anthropic_usage(usage_obj)
    cost = calculate_cost(executed_model, usage)
    savings = calculate_degradation_savings(requested_model, executed_model, usage) if was_degraded else 0.0

    pulse._client.policy_store.record_local_spend(tenant_id, cost)

    safe_prompt = pulse.redact_text(prompt_str)[:500] or "(no prompt captured)"
    safe_content = pulse.redact_text(content_preview, placeholder="[redacted]")[:300]
    step_detail = (
        "[redacted: metadata-only mode]"
        if not pulse.capture_prompts
        else f"Prompt: {safe_prompt[:120]}\nResponse: {safe_content[:120]}"
    )
    tool_call_str = format_tool_call_signature(tool_calls or [], pulse.capture_prompts)

    if ctx:
        if not ctx.state.original_model:
            ctx.state.original_model = requested_model
        ctx.state.executed_model = executed_model
        if was_degraded:
            ctx.state.was_degraded = True

        ctx.state.record_hop(
            breaker=ctx.breaker,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cost_usd=cost,
            saved_cost_usd=savings,
            tool_call_str=tool_call_str,
            step_type="degrade" if was_degraded else "tool",
            title=f"Anthropic ({executed_model})" + (" [Degraded]" if was_degraded else ""),
            content=step_detail,
            tenant_id=tenant_id,
        )
        ctx.state.maybe_activate_degradation(requested_model, ctx.breaker)
    else:
        state = ExecutionState(
            hops=1,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=cost,
            saved_cost_usd=savings,
            original_model=requested_model,
            executed_model=executed_model,
            was_degraded=was_degraded,
        )
        state.add_step(step_type="thought", title="User Prompt", content=safe_prompt)
        state.add_step(
            step_type="degrade" if was_degraded else "final",
            title=f"Anthropic Response ({executed_model})" + (" [Degraded]" if was_degraded else ""),
            content=safe_content,
        )

        tripped_reason: Optional[str] = None
        if run_state is not None and effective_breaker is not None:
            try:
                run_state.record_hop(
                    breaker=effective_breaker,
                    input_tokens=usage.input_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                    cache_creation_tokens=usage.cache_creation_tokens,
                    output_tokens=usage.output_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cost_usd=cost,
                    saved_cost_usd=savings,
                    tool_call_str=tool_call_str,
                    step_type="degrade" if was_degraded else "tool",
                    title=f"Anthropic ({executed_model})" + (" [Degraded]" if was_degraded else ""),
                    content=step_detail,
                    tenant_id=tenant_id,
                )
                run_state.maybe_activate_degradation(requested_model, effective_breaker)
            except CircuitBreakerException as exc:
                tripped_reason = exc.reason
                state.add_step(
                    step_type="guardrail",
                    title="Guardrail Halted Run",
                    content=exc.reason,
                )
                exc_to_raise = exc

        status = (
            "CIRCUIT_KILLED"
            if tripped_reason is not None
            else ("DEGRADED" if was_degraded else "COMPLETED")
        )
        payload = {
            "tenant_id": tenant_id,
            "agent_id": agent_id,
            "original_model": requested_model,
            "executed_model": executed_model,
            "was_degraded": was_degraded,
            "prompt": safe_prompt,
            "status": status,
            "input_tokens": state.input_tokens,
            "cached_input_tokens": state.cached_input_tokens,
            "cache_creation_tokens": state.cache_creation_tokens,
            "output_tokens": state.output_tokens,
            "reasoning_tokens": 0,
            "cost_usd": round(cost, 6),
            "estimated_savings_usd": round(savings, 6),
            "latency_ms": latency_ms,
            "hops": 1,
            "circuit_tripped": tripped_reason is not None,
            "guardrail_reason": tripped_reason,
            "steps": state.steps,
            "environment": pulse.environment,
        }
        if pulse.verbose:
            print(
                f"[Brenducate] tenant='{tenant_id}' | agent='{agent_id}' | "
                f"model={executed_model} | cost=${cost:.4f} | saved=${savings:.4f}"
            )
        pulse._client.send_trace(payload)
        if tripped_reason is not None:
            raise exc_to_raise


def _accumulate_anthropic_event(
    event: Any,
    usage_acc: Dict[str, int],
    text_parts: list,
    tool_blocks: Optional[Dict[int, Dict[str, Any]]] = None,
) -> None:
    etype = getattr(event, "type", None) or (event.get("type") if isinstance(event, dict) else None)
    if etype == "message_start":
        msg = getattr(event, "message", None) or (event.get("message") if isinstance(event, dict) else None)
        u = getattr(msg, "usage", None) if msg else None
        if u is not None:
            parsed = extract_anthropic_usage(u)
            usage_acc["input_tokens"] = max(usage_acc["input_tokens"], parsed.input_tokens)
            usage_acc["cached_read"] = max(usage_acc["cached_read"], parsed.cached_input_tokens)
            usage_acc["cache_create"] = max(usage_acc["cache_create"], parsed.cache_creation_tokens)
            usage_acc["output_tokens"] = max(usage_acc["output_tokens"], parsed.output_tokens)
    elif etype == "message_delta":
        u = getattr(event, "usage", None) or (event.get("usage") if isinstance(event, dict) else None)
        if u is not None:
            parsed = extract_anthropic_usage(u)
            if parsed.output_tokens:
                usage_acc["output_tokens"] = max(usage_acc["output_tokens"], parsed.output_tokens)
            if parsed.input_tokens:
                usage_acc["input_tokens"] = max(usage_acc["input_tokens"], parsed.input_tokens)
    elif etype == "content_block_start" and tool_blocks is not None:
        cb = getattr(event, "content_block", None) or (
            event.get("content_block") if isinstance(event, dict) else None
        )
        if cb is not None:
            cb_type = cb.get("type") if isinstance(cb, dict) else getattr(cb, "type", None)
            cb_name = cb.get("name") if isinstance(cb, dict) else getattr(cb, "name", None)
            if cb_type == "tool_use" and cb_name:
                idx = event.get("index") if isinstance(event, dict) else getattr(event, "index", None)
                if not isinstance(idx, int):
                    idx = len(tool_blocks)
                cb_input = cb.get("input") if isinstance(cb, dict) else getattr(cb, "input", None)
                tool_blocks[idx] = {
                    "name": str(cb_name),
                    "partial_json": "",
                    "initial_input": cb_input,
                }
    elif etype == "content_block_delta":
        delta = getattr(event, "delta", None) or (event.get("delta") if isinstance(event, dict) else None)
        if delta is not None:
            txt = delta.get("text") if isinstance(delta, dict) else getattr(delta, "text", None)
            if txt and sum(len(x) for x in text_parts) < 300:
                text_parts.append(txt)
            dtype = delta.get("type") if isinstance(delta, dict) else getattr(delta, "type", None)
            partial = (
                delta.get("partial_json")
                if isinstance(delta, dict)
                else getattr(delta, "partial_json", None)
            )
            if tool_blocks is not None and dtype == "input_json_delta" and isinstance(partial, str):
                idx = event.get("index") if isinstance(event, dict) else getattr(event, "index", None)
                if not isinstance(idx, int):
                    idx = max(tool_blocks.keys()) if tool_blocks else -1
                if idx in tool_blocks:
                    tool_blocks[idx]["partial_json"] += partial


def _collect_anthropic_stream_tool_calls(
    tool_blocks: Dict[int, Dict[str, Any]],
    snapshot_tool_calls: List[Tuple[str, Any]],
) -> List[Tuple[str, Any]]:
    if tool_blocks:
        calls: List[Tuple[str, Any]] = []
        for idx in sorted(tool_blocks.keys()):
            blk = tool_blocks[idx]
            args = blk["partial_json"] if blk["partial_json"] else (blk["initial_input"] or {})
            calls.append((blk["name"], args))
        return calls
    return list(snapshot_tool_calls)


class _SyncAnthropicStream:
    """Proxy for both raw `messages.create(stream=True)` and `messages.stream(...)` context manager."""

    def __init__(self, target: Any, meta: Dict[str, Any], is_manager: bool = False) -> None:
        self._target = target
        self._stream = None if is_manager else target
        self._is_manager = is_manager
        self._meta = meta
        self._usage_acc = {"input_tokens": 0, "cached_read": 0, "cache_create": 0, "output_tokens": 0}
        self._text: list = []
        self._tool_blocks: Dict[int, Dict[str, Any]] = {}
        self._snapshot_tool_calls: List[Tuple[str, Any]] = []
        self._iter = None if is_manager else iter(target)
        self._finalized = False

    def __iter__(self):
        if self._iter is None and self._stream is not None:
            self._iter = iter(self._stream)
        return self

    def __next__(self):
        try:
            ev = next(self._iter)
            try:
                _accumulate_anthropic_event(ev, self._usage_acc, self._text, self._tool_blocks)
            except Exception:
                pass
            return ev
        except StopIteration:
            self._finalize()
            raise

    def __enter__(self):
        self._stream = self._target.__enter__() if hasattr(self._target, "__enter__") else self._target
        self._iter = iter(self._stream) if hasattr(self._stream, "__iter__") else None
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self._snapshot_from_stream()
            if hasattr(self._target, "__exit__"):
                self._target.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._finalize()
        return False

    def _snapshot_from_stream(self) -> None:
        if self._stream is None:
            return
        snap = getattr(self._stream, "current_message_snapshot", None)
        if snap is not None:
            if getattr(snap, "usage", None) is not None:
                parsed = extract_anthropic_usage(snap.usage)
                self._usage_acc["input_tokens"] = max(self._usage_acc["input_tokens"], parsed.input_tokens)
                self._usage_acc["cached_read"] = max(self._usage_acc["cached_read"], parsed.cached_input_tokens)
                self._usage_acc["cache_create"] = max(self._usage_acc["cache_create"], parsed.cache_creation_tokens)
                self._usage_acc["output_tokens"] = max(self._usage_acc["output_tokens"], parsed.output_tokens)
            if not self._text:
                preview = _extract_anthropic_preview(snap)
                if preview:
                    self._text.append(preview)
            if not self._tool_blocks and not self._snapshot_tool_calls:
                self._snapshot_tool_calls = _extract_anthropic_tool_calls(snap)

    def _finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        latency_ms = int((time.monotonic() - self._meta["start_time"]) * 1000)
        usage_dict = {
            "input_tokens": self._usage_acc["input_tokens"],
            "cache_read_input_tokens": self._usage_acc["cached_read"],
            "cache_creation_input_tokens": self._usage_acc["cache_create"],
            "output_tokens": self._usage_acc["output_tokens"],
        }
        tool_calls = _collect_anthropic_stream_tool_calls(self._tool_blocks, self._snapshot_tool_calls)
        try:
            _record_anthropic_result(
                pulse=self._meta["pulse"],
                agent_id=self._meta["agent_id"],
                tenant_id=self._meta["tenant_id"],
                requested_model=self._meta["requested_model"],
                executed_model=self._meta["executed_model"],
                was_degraded=self._meta["was_degraded"],
                prompt_str=self._meta["prompt_str"],
                content_preview="".join(self._text),
                usage_obj=usage_dict,
                latency_ms=latency_ms,
                ctx=self._meta["ctx"],
                tool_calls=tool_calls,
                run_state=self._meta.get("run_state"),
                effective_breaker=self._meta.get("effective_breaker"),
            )
        except CircuitBreakerException:
            raise
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        target = self._stream if self._stream is not None else self._target
        return getattr(target, name)


class _AsyncAnthropicStream:
    """Async proxy for both `create(stream=True)` and `async with client.messages.stream(...)`."""

    def __init__(self, target: Any, meta: Dict[str, Any], is_manager: bool = False) -> None:
        self._target = target
        self._stream = None if is_manager else target
        self._is_manager = is_manager
        self._meta = meta
        self._usage_acc = {"input_tokens": 0, "cached_read": 0, "cache_create": 0, "output_tokens": 0}
        self._text: list = []
        self._tool_blocks: Dict[int, Dict[str, Any]] = {}
        self._snapshot_tool_calls: List[Tuple[str, Any]] = []
        self._aiter = None if is_manager else target.__aiter__()
        self._finalized = False

    def __aiter__(self):
        if self._aiter is None and self._stream is not None:
            self._aiter = self._stream.__aiter__()
        return self

    async def __anext__(self):
        try:
            ev = await self._aiter.__anext__()
            try:
                _accumulate_anthropic_event(ev, self._usage_acc, self._text, self._tool_blocks)
            except Exception:
                pass
            return ev
        except StopAsyncIteration:
            self._finalize()
            raise

    async def __aenter__(self):
        self._stream = (
            await self._target.__aenter__() if hasattr(self._target, "__aenter__") else self._target
        )
        self._aiter = self._stream.__aiter__() if hasattr(self._stream, "__aiter__") else None
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
            self._snapshot_from_stream()
            if hasattr(self._target, "__aexit__"):
                await self._target.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self._finalize()
        return False

    def _snapshot_from_stream(self) -> None:
        if self._stream is None:
            return
        snap = getattr(self._stream, "current_message_snapshot", None)
        if snap is not None:
            if getattr(snap, "usage", None) is not None:
                parsed = extract_anthropic_usage(snap.usage)
                self._usage_acc["input_tokens"] = max(self._usage_acc["input_tokens"], parsed.input_tokens)
                self._usage_acc["cached_read"] = max(self._usage_acc["cached_read"], parsed.cached_input_tokens)
                self._usage_acc["cache_create"] = max(self._usage_acc["cache_create"], parsed.cache_creation_tokens)
                self._usage_acc["output_tokens"] = max(self._usage_acc["output_tokens"], parsed.output_tokens)
            if not self._text:
                preview = _extract_anthropic_preview(snap)
                if preview:
                    self._text.append(preview)
            if not self._tool_blocks and not self._snapshot_tool_calls:
                self._snapshot_tool_calls = _extract_anthropic_tool_calls(snap)

    def _finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        latency_ms = int((time.monotonic() - self._meta["start_time"]) * 1000)
        usage_dict = {
            "input_tokens": self._usage_acc["input_tokens"],
            "cache_read_input_tokens": self._usage_acc["cached_read"],
            "cache_creation_input_tokens": self._usage_acc["cache_create"],
            "output_tokens": self._usage_acc["output_tokens"],
        }
        tool_calls = _collect_anthropic_stream_tool_calls(self._tool_blocks, self._snapshot_tool_calls)
        try:
            _record_anthropic_result(
                pulse=self._meta["pulse"],
                agent_id=self._meta["agent_id"],
                tenant_id=self._meta["tenant_id"],
                requested_model=self._meta["requested_model"],
                executed_model=self._meta["executed_model"],
                was_degraded=self._meta["was_degraded"],
                prompt_str=self._meta["prompt_str"],
                content_preview="".join(self._text),
                usage_obj=usage_dict,
                latency_ms=latency_ms,
                ctx=self._meta["ctx"],
                tool_calls=tool_calls,
                run_state=self._meta.get("run_state"),
                effective_breaker=self._meta.get("effective_breaker"),
            )
        except CircuitBreakerException:
            raise
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        target = self._stream if self._stream is not None else self._target
        return getattr(target, name)


def _is_async_client(client: Any, method: Any) -> bool:
    if method is not None:
        if inspect.iscoroutinefunction(method):
            return True
        try:
            if inspect.iscoroutinefunction(inspect.unwrap(method)):
                return True
        except Exception:
            pass
    return any("async" in cls.__name__.lower() for cls in type(client).__mro__)


def wrap_anthropic(
    client: Any,
    brenducate: Optional[Brenducate] = None,
    pulse: Optional[Brenducate] = None,
    agent_id: str = "anthropic-agent",
    tenant_id: Optional[str] = None,
    circuit_breaker: Optional[CircuitBreaker] = None,
) -> Any:
    """
    Wrap an Anthropic or AsyncAnthropic client with Per-Tenant Margin Guardrails.
    Tracks additive cache read/write buckets and preserves prompt cache compatibility
    via same-family step-downs (e.g. Claude Sonnet -> Claude Haiku).
    If neither `brenducate` nor `BRENDUCATE_API_KEY` is provided, runs 100% locally/offline.
    """
    monitor = brenducate or pulse
    if monitor is None:
        monitor = Brenducate()
    pulse = monitor

    breaker = circuit_breaker or CircuitBreaker()

    if hasattr(client, "messages"):
        orig_create = getattr(client.messages, "create", None)
        orig_stream = getattr(client.messages, "stream", None)
        is_async = _is_async_client(client, orig_create)

        if orig_create is not None:
            if is_async:
                @functools.wraps(orig_create)
                async def wrapped_async_create(*args, **kwargs):
                    start_time = time.monotonic()
                    try:
                        prep = _prepare_anthropic_call(pulse, breaker, tenant_id, kwargs)
                    except CircuitBreakerException:
                        raise
                    except Exception:
                        return await orig_create(*args, **kwargs)

                    call_kwargs, tid, req_model, exec_model, degraded, prompt_str, ctx, run_state, eff_breaker = prep
                    response = await orig_create(*args, **call_kwargs)

                    if call_kwargs.get("stream"):
                        return _AsyncAnthropicStream(
                            response,
                            {
                                "pulse": pulse,
                                "agent_id": agent_id,
                                "tenant_id": tid,
                                "requested_model": req_model,
                                "executed_model": exec_model,
                                "was_degraded": degraded,
                                "prompt_str": prompt_str,
                                "ctx": ctx,
                                "run_state": run_state,
                                "effective_breaker": eff_breaker,
                                "start_time": start_time,
                            },
                            is_manager=False,
                        )

                    latency_ms = int((time.monotonic() - start_time) * 1000)
                    try:
                        _record_anthropic_result(
                            pulse,
                            agent_id,
                            tid,
                            req_model,
                            exec_model,
                            degraded,
                            prompt_str,
                            _extract_anthropic_preview(response),
                            getattr(response, "usage", None),
                            latency_ms,
                            ctx,
                            tool_calls=_extract_anthropic_tool_calls(response),
                            run_state=run_state,
                            effective_breaker=eff_breaker,
                        )
                    except CircuitBreakerException:
                        raise
                    except Exception:
                        pass
                    return response

                client.messages.create = wrapped_async_create
            else:
                @functools.wraps(orig_create)
                def wrapped_sync_create(*args, **kwargs):
                    start_time = time.monotonic()
                    try:
                        prep = _prepare_anthropic_call(pulse, breaker, tenant_id, kwargs)
                    except CircuitBreakerException:
                        raise
                    except Exception:
                        return orig_create(*args, **kwargs)

                    call_kwargs, tid, req_model, exec_model, degraded, prompt_str, ctx, run_state, eff_breaker = prep
                    response = orig_create(*args, **call_kwargs)

                    if call_kwargs.get("stream"):
                        return _SyncAnthropicStream(
                            response,
                            {
                                "pulse": pulse,
                                "agent_id": agent_id,
                                "tenant_id": tid,
                                "requested_model": req_model,
                                "executed_model": exec_model,
                                "was_degraded": degraded,
                                "prompt_str": prompt_str,
                                "ctx": ctx,
                                "run_state": run_state,
                                "effective_breaker": eff_breaker,
                                "start_time": start_time,
                            },
                            is_manager=False,
                        )

                    latency_ms = int((time.monotonic() - start_time) * 1000)
                    try:
                        _record_anthropic_result(
                            pulse,
                            agent_id,
                            tid,
                            req_model,
                            exec_model,
                            degraded,
                            prompt_str,
                            _extract_anthropic_preview(response),
                            getattr(response, "usage", None),
                            latency_ms,
                            ctx,
                            tool_calls=_extract_anthropic_tool_calls(response),
                            run_state=run_state,
                            effective_breaker=eff_breaker,
                        )
                    except CircuitBreakerException:
                        raise
                    except Exception:
                        pass
                    return response

                client.messages.create = wrapped_sync_create

        if orig_stream is not None:
            # `.stream(...)` returns a sync or async context manager directly (not a coroutine)
            @functools.wraps(orig_stream)
            def wrapped_stream(*args, **kwargs):
                start_time = time.monotonic()
                try:
                    prep = _prepare_anthropic_call(pulse, breaker, tenant_id, kwargs)
                except CircuitBreakerException:
                    raise
                except Exception:
                    return orig_stream(*args, **kwargs)

                call_kwargs, tid, req_model, exec_model, degraded, prompt_str, ctx, run_state, eff_breaker = prep
                mgr = orig_stream(*args, **call_kwargs)
                meta = {
                    "pulse": pulse,
                    "agent_id": agent_id,
                    "tenant_id": tid,
                    "requested_model": req_model,
                    "executed_model": exec_model,
                    "was_degraded": degraded,
                    "prompt_str": prompt_str,
                    "ctx": ctx,
                    "run_state": run_state,
                    "effective_breaker": eff_breaker,
                    "start_time": start_time,
                }
                if is_async or (hasattr(mgr, "__aenter__") and not hasattr(mgr, "__enter__")):
                    return _AsyncAnthropicStream(mgr, meta, is_manager=True)
                return _SyncAnthropicStream(mgr, meta, is_manager=True)

            client.messages.stream = wrapped_stream

    return client
