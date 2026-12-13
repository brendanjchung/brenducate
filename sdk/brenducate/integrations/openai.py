"""
Brenducate SDK — OpenAI Sync & Async Client Auto-Instrumentation

Supports `OpenAI` and `AsyncOpenAI` (`chat.completions.create`, streaming and non-streaming).
- Automatic `stream_options={"include_usage": True}` injection on streaming requests
- Exact cached & reasoning token math
- Same-family Smart Degradation (e.g. gpt-4o -> gpt-4o-mini) in <1ms
- Strict fail-open safety on SDK internal errors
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
from ..pricing import calculate_cost, calculate_degradation_savings, extract_openai_usage
from ._tool_fingerprint import format_tool_call_signature


def _extract_tenant_header(kwargs: Dict[str, Any], default_tenant: Optional[str]) -> str:
    """Resolve tenant_id from header override -> active Scope/Trace -> default."""
    extra_headers = kwargs.get("extra_headers")
    if isinstance(extra_headers, dict):
        for k in list(extra_headers.keys()):
            if str(k).lower() == "x-brenducate-tenant":
                val = str(extra_headers[k]).strip()
                # Copy before mutating so caller's dict isn't modified unexpectedly
                copied = dict(extra_headers)
                copied.pop(k, None)
                kwargs["extra_headers"] = copied
                if val:
                    return val
    return Brenducate.get_current_tenant_id() or default_tenant or "default"


def _extract_prompt_preview(args: tuple, kwargs: Dict[str, Any]) -> str:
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
    resp_input = kwargs.get("input")
    if isinstance(resp_input, str):
        return resp_input[:500]
    if isinstance(resp_input, (list, tuple)) and resp_input:
        last_item = resp_input[-1]
        if isinstance(last_item, dict):
            return str(last_item.get("content", last_item))[:500]
        return str(getattr(last_item, "content", last_item))[:500]
    if args:
        return str(args[0])[:500]
    return ""


def _extract_response_preview(response: Any) -> str:
    if hasattr(response, "choices") and response.choices:
        msg = getattr(response.choices[0], "message", None)
        return (getattr(msg, "content", None) or "") if msg else ""
    out_txt = getattr(response, "output_text", None)
    if isinstance(out_txt, str):
        return out_txt[:300]
    return ""


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_openai_tool_calls(response: Any) -> List[Tuple[str, Any]]:
    """Extract emitted tool/function calls from Chat Completions or Responses API objects."""
    if response is None:
        return []
    calls: List[Tuple[str, Any]] = []

    choices = _get_field(response, "choices")
    if isinstance(choices, (list, tuple)) and choices:
        msg = _get_field(choices[0], "message")
        if msg is not None:
            tool_calls = _get_field(msg, "tool_calls")
            if isinstance(tool_calls, (list, tuple)) and tool_calls:
                for tc in tool_calls:
                    fn = _get_field(tc, "function")
                    fn_name = _get_field(fn, "name") if fn is not None else None
                    if fn_name:
                        calls.append((str(fn_name), _get_field(fn, "arguments", "")))
                        continue
                    custom = _get_field(tc, "custom")
                    custom_name = _get_field(custom, "name") if custom is not None else None
                    if custom_name:
                        calls.append((str(custom_name), _get_field(custom, "input", "")))
            else:
                fn_call = _get_field(msg, "function_call")
                fn_name = _get_field(fn_call, "name") if fn_call is not None else None
                if fn_name:
                    calls.append((str(fn_name), _get_field(fn_call, "arguments", "")))

    output = _get_field(response, "output")
    if isinstance(output, (list, tuple)):
        for item in output:
            itype = _get_field(item, "type")
            iname = _get_field(item, "name")
            if itype == "function_call" and iname:
                calls.append((str(iname), _get_field(item, "arguments", "")))
            elif itype == "custom_tool_call" and iname:
                calls.append((str(iname), _get_field(item, "input", "")))

    return calls


def _prepare_openai_call(
    pulse: Brenducate,
    breaker: CircuitBreaker,
    default_tenant: Optional[str],
    args: tuple,
    kwargs: Dict[str, Any],
    inject_stream_usage: bool = True,
) -> Tuple[Dict[str, Any], str, str, str, bool, Optional[str], Any, Optional[ExecutionState], CircuitBreaker]:
    """
    Evaluate pre-call guardrails and Smart Degradation in <1ms.
    Returns: (call_kwargs, tenant_id, requested_model, executed_model, was_degraded, prompt_str, ctx, run_state, effective_breaker)
    """
    call_kwargs = dict(kwargs)
    tenant_id = _extract_tenant_header(call_kwargs, default_tenant)
    requested_model = call_kwargs.get("model", "gpt-4o")
    prompt_str = _extract_prompt_preview(args, call_kwargs)
    ctx = Brenducate.get_current_context()
    run_state = ctx.state if ctx else Brenducate.get_current_tenant_state()
    effective_breaker = pulse._client.policy_store.resolve_breaker(ctx.breaker if ctx else breaker)
    if ctx:
        ctx.breaker = effective_breaker

    # 1. Check synced tenant cap / block status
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

    # 2. Check active run hard limits (supports both trace() and tenant())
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

    # 3. Determine executed_model via sticky Smart Degradation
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

    # 4. Auto-inject stream_options={"include_usage": True} for chat.completions streams
    if inject_stream_usage and call_kwargs.get("stream"):
        stream_opts = dict(call_kwargs.get("stream_options") or {})
        stream_opts["include_usage"] = True
        call_kwargs["stream_options"] = stream_opts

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


def _record_openai_result(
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
    api_label: str = "chat.completions.create",
    tool_calls: Optional[List[Tuple[str, Any]]] = None,
    run_state: Optional[ExecutionState] = None,
    effective_breaker: Optional[CircuitBreaker] = None,
) -> None:
    usage = extract_openai_usage(usage_obj)
    cost = calculate_cost(executed_model, usage)
    savings = calculate_degradation_savings(requested_model, executed_model, usage) if was_degraded else 0.0

    # Record optimistic local spend immediately so subsequent concurrent calls enforce caps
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
            title=f"OpenAI ({executed_model})" + (" [Degraded]" if was_degraded else ""),
            content=step_detail,
            tenant_id=tenant_id,
        )
        # Ensure next hop checks soft cap cleanly
        ctx.state.maybe_activate_degradation(requested_model, ctx.breaker)
    else:
        state = ExecutionState(
            hops=1,
            input_tokens=usage.input_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_creation_tokens=usage.cache_creation_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cost_usd=cost,
            saved_cost_usd=savings,
            original_model=requested_model,
            executed_model=executed_model,
            was_degraded=was_degraded,
        )
        state.add_step(step_type="thought", title="User Prompt", content=safe_prompt)
        state.add_step(
            step_type="degrade" if was_degraded else "final",
            title=f"OpenAI Response ({executed_model})" + (" [Degraded]" if was_degraded else ""),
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
                    title=f"OpenAI ({executed_model})" + (" [Degraded]" if was_degraded else ""),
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
            "reasoning_tokens": state.reasoning_tokens,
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


def _extract_chunk_delta_and_usage(
    chunk: Any,
    current_usage: Any,
    chunks_text: list,
    delta_tool_calls: Optional[Dict[int, Dict[str, str]]] = None,
    resp_tool_calls: Optional[List[Tuple[str, Any]]] = None,
    item_done_tool_calls: Optional[List[Tuple[str, Any]]] = None,
) -> Any:
    usage = _get_field(chunk, "usage")
    if usage is not None:
        current_usage = usage
    ev_type = _get_field(chunk, "type")
    if ev_type == "response.completed":
        resp_obj = _get_field(chunk, "response")
        resp_usage = _get_field(resp_obj, "usage") if resp_obj is not None else None
        if resp_usage is not None:
            current_usage = resp_usage
        if resp_tool_calls is not None and resp_obj is not None:
            extracted = _extract_openai_tool_calls(resp_obj)
            if extracted:
                resp_tool_calls[:] = extracted
    elif ev_type == "response.output_item.done" and item_done_tool_calls is not None:
        item = _get_field(chunk, "item")
        if item is not None:
            itype = _get_field(item, "type")
            iname = _get_field(item, "name")
            if itype == "function_call" and iname:
                item_done_tool_calls.append((str(iname), _get_field(item, "arguments", "")))
            elif itype == "custom_tool_call" and iname:
                item_done_tool_calls.append((str(iname), _get_field(item, "input", "")))
    elif ev_type == "response.output_text.delta":
        delta_txt = _get_field(chunk, "delta")
        if delta_txt and sum(len(x) for x in chunks_text) < 300:
            chunks_text.append(delta_txt)
    choices = _get_field(chunk, "choices")
    if choices and len(choices) > 0:
        delta = _get_field(choices[0], "delta")
        content = _get_field(delta, "content") if delta is not None else None
        if content and sum(len(x) for x in chunks_text) < 300:
            chunks_text.append(content)
        tc_list = _get_field(delta, "tool_calls") if delta is not None else None
        if delta_tool_calls is not None and isinstance(tc_list, (list, tuple)):
            for tc in tc_list:
                idx = _get_field(tc, "index")
                if not isinstance(idx, int):
                    idx = len(delta_tool_calls)
                entry = delta_tool_calls.setdefault(idx, {"name": "", "args": ""})
                fn = _get_field(tc, "function")
                if fn is not None:
                    fn_name = _get_field(fn, "name")
                    fn_args = _get_field(fn, "arguments")
                    if isinstance(fn_name, str):
                        entry["name"] += fn_name
                    if isinstance(fn_args, str):
                        entry["args"] += fn_args
    return current_usage


def _collect_stream_tool_calls(
    delta_tool_calls: Dict[int, Dict[str, str]],
    resp_tool_calls: List[Tuple[str, Any]],
    item_done_tool_calls: List[Tuple[str, Any]],
) -> List[Tuple[str, Any]]:
    if delta_tool_calls:
        return [
            (delta_tool_calls[idx]["name"], delta_tool_calls[idx]["args"])
            for idx in sorted(delta_tool_calls.keys())
            if delta_tool_calls[idx]["name"]
        ]
    if resp_tool_calls:
        return list(resp_tool_calls)
    if item_done_tool_calls:
        return list(item_done_tool_calls)
    return []


class _SyncOpenAIStream:
    """Transparent sync stream proxy capturing final usage chunk without blocking yields."""

    def __init__(self, stream: Any, meta: Dict[str, Any]) -> None:
        self._stream = stream
        self._iter = iter(stream)
        self._meta = meta
        self._usage = None
        self._text: list = []
        self._delta_tool_calls: Dict[int, Dict[str, str]] = {}
        self._resp_tool_calls: List[Tuple[str, Any]] = []
        self._item_done_tool_calls: List[Tuple[str, Any]] = []
        self._finalized = False

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk = next(self._iter)
            try:
                self._usage = _extract_chunk_delta_and_usage(
                    chunk,
                    self._usage,
                    self._text,
                    self._delta_tool_calls,
                    self._resp_tool_calls,
                    self._item_done_tool_calls,
                )
            except Exception:
                pass
            return chunk
        except StopIteration:
            self._finalize()
            raise

    def __enter__(self):
        if hasattr(self._stream, "__enter__"):
            self._stream.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if hasattr(self._stream, "__exit__"):
                self._stream.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._finalize()
        return False

    def close(self):
        try:
            if hasattr(self._stream, "close"):
                self._stream.close()
        finally:
            self._finalize()

    def _finalize(self):
        if self._finalized:
            return
        self._finalized = True
        latency_ms = int((time.monotonic() - self._meta["start_time"]) * 1000)
        tool_calls = _collect_stream_tool_calls(
            self._delta_tool_calls, self._resp_tool_calls, self._item_done_tool_calls
        )
        try:
            _record_openai_result(
                pulse=self._meta["pulse"],
                agent_id=self._meta["agent_id"],
                tenant_id=self._meta["tenant_id"],
                requested_model=self._meta["requested_model"],
                executed_model=self._meta["executed_model"],
                was_degraded=self._meta["was_degraded"],
                prompt_str=self._meta["prompt_str"],
                content_preview="".join(self._text),
                usage_obj=self._usage,
                latency_ms=latency_ms,
                ctx=self._meta["ctx"],
                api_label=self._meta.get("api_label", "chat.completions.create"),
                tool_calls=tool_calls,
                run_state=self._meta.get("run_state"),
                effective_breaker=self._meta.get("effective_breaker"),
            )
        except CircuitBreakerException:
            raise
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class _AsyncOpenAIStream:
    """Transparent async stream proxy capturing final usage chunk without blocking yields."""

    def __init__(self, stream: Any, meta: Dict[str, Any]) -> None:
        self._stream = stream
        self._aiter = stream.__aiter__()
        self._meta = meta
        self._usage = None
        self._text: list = []
        self._delta_tool_calls: Dict[int, Dict[str, str]] = {}
        self._resp_tool_calls: List[Tuple[str, Any]] = []
        self._item_done_tool_calls: List[Tuple[str, Any]] = []
        self._finalized = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = await self._aiter.__anext__()
            try:
                self._usage = _extract_chunk_delta_and_usage(
                    chunk,
                    self._usage,
                    self._text,
                    self._delta_tool_calls,
                    self._resp_tool_calls,
                    self._item_done_tool_calls,
                )
            except Exception:
                pass
            return chunk
        except StopAsyncIteration:
            self._finalize()
            raise

    async def __aenter__(self):
        if hasattr(self._stream, "__aenter__"):
            await self._stream.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
            if hasattr(self._stream, "__aexit__"):
                await self._stream.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self._finalize()
        return False

    async def aclose(self):
        try:
            if hasattr(self._stream, "aclose"):
                await self._stream.aclose()
        finally:
            self._finalize()

    def _finalize(self):
        if self._finalized:
            return
        self._finalized = True
        latency_ms = int((time.monotonic() - self._meta["start_time"]) * 1000)
        tool_calls = _collect_stream_tool_calls(
            self._delta_tool_calls, self._resp_tool_calls, self._item_done_tool_calls
        )
        try:
            _record_openai_result(
                pulse=self._meta["pulse"],
                agent_id=self._meta["agent_id"],
                tenant_id=self._meta["tenant_id"],
                requested_model=self._meta["requested_model"],
                executed_model=self._meta["executed_model"],
                was_degraded=self._meta["was_degraded"],
                prompt_str=self._meta["prompt_str"],
                content_preview="".join(self._text),
                usage_obj=self._usage,
                latency_ms=latency_ms,
                ctx=self._meta["ctx"],
                api_label=self._meta.get("api_label", "chat.completions.create"),
                tool_calls=tool_calls,
                run_state=self._meta.get("run_state"),
                effective_breaker=self._meta.get("effective_breaker"),
            )
        except CircuitBreakerException:
            raise
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _is_async_client(client: Any, method: Any) -> bool:
    if inspect.iscoroutinefunction(method):
        return True
    try:
        if inspect.iscoroutinefunction(inspect.unwrap(method)):
            return True
    except Exception:
        pass
    return any("async" in cls.__name__.lower() for cls in type(client).__mro__)


def _patch_openai_endpoint(
    client: Any,
    resource: Any,
    pulse: Brenducate,
    agent_id: str,
    default_tenant: Optional[str],
    breaker: CircuitBreaker,
    inject_stream_usage: bool,
    api_label: str,
) -> None:
    """Wrap `resource.create` (sync or async) for Chat Completions or Responses API."""
    orig_create = getattr(resource, "create", None)
    if orig_create is None:
        return
    is_async = _is_async_client(client, orig_create)

    if is_async:
        @functools.wraps(orig_create)
        async def wrapped_async_create(*args, **kwargs):
            start_time = time.monotonic()
            try:
                prep = _prepare_openai_call(
                    pulse, breaker, default_tenant, args, kwargs, inject_stream_usage=inject_stream_usage
                )
            except CircuitBreakerException:
                raise
            except Exception:
                return await orig_create(*args, **kwargs)

            call_kwargs, tid, req_model, exec_model, degraded, prompt_str, ctx, run_state, eff_breaker = prep

            try:
                response = await orig_create(*args, **call_kwargs)
            except Exception as e:
                if ctx:
                    try:
                        ctx.state.add_step(
                            step_type="guardrail",
                            title=f"OpenAI Error ({exec_model})",
                            content=str(e),
                        )
                    except Exception:
                        pass
                raise

            if call_kwargs.get("stream"):
                return _AsyncOpenAIStream(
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
                        "api_label": api_label,
                    },
                )

            latency_ms = int((time.monotonic() - start_time) * 1000)
            content_preview = _extract_response_preview(response)
            try:
                _record_openai_result(
                    pulse,
                    agent_id,
                    tid,
                    req_model,
                    exec_model,
                    degraded,
                    prompt_str,
                    content_preview,
                    getattr(response, "usage", None),
                    latency_ms,
                    ctx,
                    api_label=api_label,
                    tool_calls=_extract_openai_tool_calls(response),
                    run_state=run_state,
                    effective_breaker=eff_breaker,
                )
            except CircuitBreakerException:
                raise
            except Exception:
                pass
            return response

        resource.create = wrapped_async_create
    else:
        @functools.wraps(orig_create)
        def wrapped_sync_create(*args, **kwargs):
            start_time = time.monotonic()
            try:
                prep = _prepare_openai_call(
                    pulse, breaker, default_tenant, args, kwargs, inject_stream_usage=inject_stream_usage
                )
            except CircuitBreakerException:
                raise
            except Exception:
                return orig_create(*args, **kwargs)

            call_kwargs, tid, req_model, exec_model, degraded, prompt_str, ctx, run_state, eff_breaker = prep

            try:
                response = orig_create(*args, **call_kwargs)
            except Exception as e:
                if ctx:
                    try:
                        ctx.state.add_step(
                            step_type="guardrail",
                            title=f"OpenAI Error ({exec_model})",
                            content=str(e),
                        )
                    except Exception:
                        pass
                raise

            if call_kwargs.get("stream"):
                return _SyncOpenAIStream(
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
                        "api_label": api_label,
                    },
                )

            latency_ms = int((time.monotonic() - start_time) * 1000)
            content_preview = _extract_response_preview(response)
            try:
                _record_openai_result(
                    pulse,
                    agent_id,
                    tid,
                    req_model,
                    exec_model,
                    degraded,
                    prompt_str,
                    content_preview,
                    getattr(response, "usage", None),
                    latency_ms,
                    ctx,
                    api_label=api_label,
                    tool_calls=_extract_openai_tool_calls(response),
                    run_state=run_state,
                    effective_breaker=eff_breaker,
                )
            except CircuitBreakerException:
                raise
            except Exception:
                pass
            return response

        resource.create = wrapped_sync_create


def wrap_openai(
    client: Any,
    brenducate: Optional[Brenducate] = None,
    pulse: Optional[Brenducate] = None,
    agent_id: str = "openai-agent",
    tenant_id: Optional[str] = None,
    circuit_breaker: Optional[CircuitBreaker] = None,
) -> Any:
    """
    Wrap an OpenAI or AsyncOpenAI client with 1-line Per-Tenant Margin Guardrails.
    Supports both `chat.completions.create` and `responses.create` (sync & async).
    Fail-open on SDK errors; auto-injects `stream_options={"include_usage": True}` on chat streams.
    If neither `brenducate` nor `BRENDUCATE_API_KEY` is provided, runs 100% locally/offline.
    """
    monitor = brenducate or pulse
    if monitor is None:
        monitor = Brenducate()
    pulse = monitor

    breaker = circuit_breaker or CircuitBreaker()

    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        _patch_openai_endpoint(
            client=client,
            resource=client.chat.completions,
            pulse=pulse,
            agent_id=agent_id,
            default_tenant=tenant_id,
            breaker=breaker,
            inject_stream_usage=True,
            api_label="chat.completions.create",
        )

    if hasattr(client, "responses"):
        _patch_openai_endpoint(
            client=client,
            resource=client.responses,
            pulse=pulse,
            agent_id=agent_id,
            default_tenant=tenant_id,
            breaker=breaker,
            inject_stream_usage=False,
            api_label="responses.create",
        )

    return client
