"""
Brenducate SDK — OpenAI Sync & Async Provider Adapter

Pure protocol translator over `CallGuardrail` for `OpenAI` and `AsyncOpenAI`:
  - `client.chat.completions.create(...)` (non-streaming & streaming)
  - `client.responses.create(...)` (non-streaming & streaming)
"""

import functools
from typing import Any, Dict, List, Optional, Tuple

from ..circuit_breaker import CircuitBreaker
from ..guardrail import (
    CompletedCallData,
    extract_messages_prompt,
    get_field,
    is_async_client,
    is_wrapped,
    mark_wrapped,
)
from ..monitor import Brenducate
from ..pricing import extract_openai_usage


def _extract_openai_prompt(kwargs: Dict[str, Any]) -> str:
    from_msgs = extract_messages_prompt(kwargs.get("messages"))
    if from_msgs:
        return from_msgs
    inp = kwargs.get("input")
    if isinstance(inp, str):
        return inp[:500]
    if isinstance(inp, (list, tuple)) and inp:
        last = inp[-1]
        if isinstance(last, dict):
            return str(last.get("content", last))[:500]
        return str(last)[:500]
    return ""


def _extract_response_preview(response: Any) -> str:
    choices = get_field(response, "choices")
    if choices and len(choices) > 0:
        msg = get_field(choices[0], "message")
        content = get_field(msg, "content")
        if content:
            return str(content)[:300]
    output_text = get_field(response, "output_text")
    return str(output_text)[:300] if output_text else ""


def _extract_openai_tool_calls(response: Any) -> List[Tuple[str, Any]]:
    calls: List[Tuple[str, Any]] = []
    choices = get_field(response, "choices")
    if choices and len(choices) > 0:
        msg = get_field(choices[0], "message")
        tool_calls = get_field(msg, "tool_calls")
        if isinstance(tool_calls, (list, tuple)) and tool_calls:
            for tc in tool_calls:
                fn = get_field(tc, "function")
                if fn is not None and get_field(fn, "name"):
                    calls.append((str(get_field(fn, "name")), get_field(fn, "arguments", "")))
                    continue
                custom = get_field(tc, "custom")
                if custom is not None and get_field(custom, "name"):
                    calls.append((str(get_field(custom, "name")), get_field(custom, "input", "")))
        else:
            fn = get_field(msg, "function_call")
            if fn is not None and get_field(fn, "name"):
                calls.append((str(get_field(fn, "name")), get_field(fn, "arguments", "")))

    output = get_field(response, "output")
    if isinstance(output, (list, tuple)):
        for item in output:
            itype = get_field(item, "type")
            iname = get_field(item, "name")
            if itype == "function_call" and iname:
                calls.append((str(iname), get_field(item, "arguments", "")))
            elif itype == "custom_tool_call" and iname:
                calls.append((str(iname), get_field(item, "input", "")))
    return calls


class _OpenAIStreamCollector:
    """Pure OpenAI chunk/event parser for CallGuardrail streams."""

    def __init__(self) -> None:
        self._usage: Any = None
        self._text: List[str] = []
        self._delta_tool_calls: Dict[int, Dict[str, str]] = {}
        self._resp_tool_calls: List[Tuple[str, Any]] = []
        self._item_done_tool_calls: List[Tuple[str, Any]] = []

    def inspect(self, chunk: Any) -> None:
        u = get_field(chunk, "usage")
        if u is not None:
            self._usage = u
        resp_obj = get_field(chunk, "response")
        if resp_obj is not None:
            ru = get_field(resp_obj, "usage")
            if ru is not None:
                self._usage = ru
            if get_field(chunk, "type") == "response.completed":
                extracted = _extract_openai_tool_calls(resp_obj)
                if extracted:
                    self._resp_tool_calls = extracted

        if get_field(chunk, "type") == "response.output_item.done":
            item = get_field(chunk, "item")
            itype, iname = get_field(item, "type"), get_field(item, "name")
            if itype == "function_call" and iname:
                self._item_done_tool_calls.append((str(iname), get_field(item, "arguments", "")))
            elif itype == "custom_tool_call" and iname:
                self._item_done_tool_calls.append((str(iname), get_field(item, "input", "")))

        choices = get_field(chunk, "choices")
        if choices and len(choices) > 0:
            delta = get_field(choices[0], "delta")
            txt = get_field(delta, "content")
            if txt and sum(len(x) for x in self._text) < 300:
                self._text.append(str(txt))
            delta_tcs = get_field(delta, "tool_calls")
            if isinstance(delta_tcs, (list, tuple)):
                for tc in delta_tcs:
                    idx = get_field(tc, "index")
                    if not isinstance(idx, int):
                        idx = len(self._delta_tool_calls)
                    entry = self._delta_tool_calls.setdefault(idx, {"name": "", "args": ""})
                    fn = get_field(tc, "function")
                    if fn is not None:
                        fname = get_field(fn, "name")
                        fargs = get_field(fn, "arguments")
                        if isinstance(fname, str):
                            entry["name"] += fname
                        if isinstance(fargs, str):
                            entry["args"] += fargs
        else:
            delta_txt = get_field(chunk, "delta")
            if isinstance(delta_txt, str) and sum(len(x) for x in self._text) < 300:
                self._text.append(delta_txt)

    def finish(self) -> CompletedCallData:
        if self._delta_tool_calls:
            tool_calls: List[Tuple[str, Any]] = [
                (self._delta_tool_calls[idx]["name"], self._delta_tool_calls[idx]["args"])
                for idx in sorted(self._delta_tool_calls.keys())
                if self._delta_tool_calls[idx].get("name")
            ]
        else:
            tool_calls = list(self._resp_tool_calls or self._item_done_tool_calls)
        return CompletedCallData(
            usage=extract_openai_usage(self._usage),
            content_preview="".join(self._text),
            tool_calls=tool_calls,
        )


def _extract_non_stream_data(response: Any) -> CompletedCallData:
    return CompletedCallData(
        usage=extract_openai_usage(get_field(response, "usage")),
        content_preview=_extract_response_preview(response),
        tool_calls=_extract_openai_tool_calls(response),
    )


def _patch_openai_endpoint(
    client: Any,
    resource: Any,
    guardrail: Any,
    inject_stream_usage: bool,
) -> None:
    orig_create = getattr(resource, "create", None)
    if orig_create is None:
        return

    def prepare_kwargs(ctx: Any) -> None:
        if inject_stream_usage and ctx.call_kwargs.get("stream"):
            stream_opts = dict(ctx.call_kwargs.get("stream_options") or {})
            stream_opts["include_usage"] = True
            ctx.call_kwargs["stream_options"] = stream_opts

    if is_async_client(client, orig_create):
        @functools.wraps(orig_create)
        async def wrapped_async(*args, **kwargs):
            return await guardrail.execute_async(
                raw_kwargs=kwargs,
                default_model="gpt-4o",
                extract_prompt=_extract_openai_prompt,
                prepare_kwargs=prepare_kwargs,
                invoke=lambda ctx: orig_create(*args, **ctx.call_kwargs),
                invoke_raw=lambda: orig_create(*args, **kwargs),
                handle_response=lambda resp, ctx, complete: (
                    guardrail.wrap_async_stream(resp, _OpenAIStreamCollector(), complete)
                    if ctx.call_kwargs.get("stream")
                    else (complete(_extract_non_stream_data(resp)), resp)[1]
                ),
            )

        resource.create = wrapped_async
    else:
        @functools.wraps(orig_create)
        def wrapped_sync(*args, **kwargs):
            return guardrail.execute_sync(
                raw_kwargs=kwargs,
                default_model="gpt-4o",
                extract_prompt=_extract_openai_prompt,
                prepare_kwargs=prepare_kwargs,
                invoke=lambda ctx: orig_create(*args, **ctx.call_kwargs),
                invoke_raw=lambda: orig_create(*args, **kwargs),
                handle_response=lambda resp, ctx, complete: (
                    guardrail.wrap_sync_stream(resp, _OpenAIStreamCollector(), complete)
                    if ctx.call_kwargs.get("stream")
                    else (complete(_extract_non_stream_data(resp)), resp)[1]
                ),
            )

        resource.create = wrapped_sync


def wrap_openai(
    client: Any,
    brenducate: Optional[Brenducate] = None,
    pulse: Optional[Brenducate] = None,
    agent_id: str = "openai-agent",
    tenant_id: Optional[str] = None,
    circuit_breaker: Optional[CircuitBreaker] = None,
) -> Any:
    """
    Wrap an OpenAI or AsyncOpenAI client with in-process Brenducate guardrails.
    Idempotent: calling `wrap_openai(client)` more than once is a safe no-op.
    """
    if is_wrapped(client):
        return client
    monitor = brenducate or pulse or Brenducate()
    guardrail = monitor._create_guardrail(
        agent_id=agent_id,
        provider_label="OpenAI",
        default_tenant=tenant_id,
        breaker=circuit_breaker or CircuitBreaker(),
    )

    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        _patch_openai_endpoint(client, client.chat.completions, guardrail, inject_stream_usage=True)
    if hasattr(client, "responses"):
        _patch_openai_endpoint(client, client.responses, guardrail, inject_stream_usage=False)

    mark_wrapped(client)
    return client
