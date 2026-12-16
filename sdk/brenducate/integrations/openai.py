"""
Brenducate SDK — OpenAI Sync & Async Client Auto-Instrumentation

Supports `OpenAI` and `AsyncOpenAI` across:
  - `client.chat.completions.create(...)` (non-streaming & streaming)
  - `client.responses.create(...)` (non-streaming & streaming)
"""

import functools
import time
from typing import Any, Dict, List, Optional, Tuple

from ..circuit_breaker import CircuitBreaker, CircuitBreakerException
from ..monitor import Brenducate
from ..pricing import extract_openai_usage
from ._guardrail import (
    PreparedCall,
    complete_call,
    evaluate_pre_call_guardrails,
    extract_messages_prompt,
    get_field,
    is_async_client,
    is_wrapped,
    mark_wrapped,
)


def _extract_openai_prompt(args: tuple, kwargs: Dict[str, Any]) -> str:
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


class _OpenAIStreamBase:
    """Shared chunk-inspection, tool-call accumulation, and idempotent finalization."""

    def __init__(
        self,
        stream: Any,
        pulse: Brenducate,
        agent_id: str,
        prepared: PreparedCall,
        start_time: float,
    ) -> None:
        self._stream = stream
        self._pulse = pulse
        self._agent_id = agent_id
        self._prepared = prepared
        self._start_time = start_time
        self._usage: Any = None
        self._text: List[str] = []
        self._delta_tool_calls: Dict[int, Dict[str, str]] = {}
        self._resp_tool_calls: List[Tuple[str, Any]] = []
        self._item_done_tool_calls: List[Tuple[str, Any]] = []
        self._finalized = False

    def _inspect_chunk(self, chunk: Any) -> None:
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

    def _collect_tool_calls(self) -> List[Tuple[str, Any]]:
        if self._delta_tool_calls:
            return [
                (self._delta_tool_calls[idx]["name"], self._delta_tool_calls[idx]["args"])
                for idx in sorted(self._delta_tool_calls.keys())
                if self._delta_tool_calls[idx].get("name")
            ]
        return list(self._resp_tool_calls or self._item_done_tool_calls)

    def _finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        latency_ms = int((time.monotonic() - self._start_time) * 1000)
        try:
            complete_call(
                pulse=self._pulse,
                agent_id=self._agent_id,
                provider_label="OpenAI",
                prepared=self._prepared,
                usage=extract_openai_usage(self._usage),
                content_preview="".join(self._text),
                latency_ms=latency_ms,
                tool_calls=self._collect_tool_calls(),
            )
        except CircuitBreakerException:
            raise
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class _SyncOpenAIStream(_OpenAIStreamBase):
    def __init__(self, stream: Any, pulse: Brenducate, agent_id: str, prepared: PreparedCall, start_time: float) -> None:
        super().__init__(stream, pulse, agent_id, prepared, start_time)
        self._iter = iter(stream)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            chunk = next(self._iter)
            try:
                self._inspect_chunk(chunk)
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


class _AsyncOpenAIStream(_OpenAIStreamBase):
    def __init__(self, stream: Any, pulse: Brenducate, agent_id: str, prepared: PreparedCall, start_time: float) -> None:
        super().__init__(stream, pulse, agent_id, prepared, start_time)
        self._aiter = stream.__aiter__()

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = await self._aiter.__anext__()
            try:
                self._inspect_chunk(chunk)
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


def _patch_openai_endpoint(
    client: Any,
    resource: Any,
    pulse: Brenducate,
    agent_id: str,
    default_tenant: Optional[str],
    breaker: CircuitBreaker,
    inject_stream_usage: bool,
) -> None:
    orig_create = getattr(resource, "create", None)
    if orig_create is None:
        return

    def prepare(args: tuple, kwargs: Dict[str, Any]) -> PreparedCall:
        prep = evaluate_pre_call_guardrails(
            pulse=pulse,
            breaker=breaker,
            default_tenant=default_tenant,
            raw_kwargs=kwargs,
            default_model="gpt-4o",
            prompt_str=_extract_openai_prompt(args, kwargs),
        )
        if inject_stream_usage and prep.call_kwargs.get("stream"):
            stream_opts = dict(prep.call_kwargs.get("stream_options") or {})
            stream_opts["include_usage"] = True
            prep.call_kwargs["stream_options"] = stream_opts
        return prep

    def record_non_stream(prep: PreparedCall, response: Any, start_time: float) -> None:
        try:
            complete_call(
                pulse=pulse,
                agent_id=agent_id,
                provider_label="OpenAI",
                prepared=prep,
                usage=extract_openai_usage(get_field(response, "usage")),
                content_preview=_extract_response_preview(response),
                latency_ms=int((time.monotonic() - start_time) * 1000),
                tool_calls=_extract_openai_tool_calls(response),
            )
        except CircuitBreakerException:
            raise
        except Exception:
            pass

    if is_async_client(client, orig_create):
        @functools.wraps(orig_create)
        async def wrapped_async(*args, **kwargs):
            start_time = time.monotonic()
            try:
                prep = prepare(args, kwargs)
            except CircuitBreakerException:
                raise
            except Exception:
                return await orig_create(*args, **kwargs)
            response = await orig_create(*args, **prep.call_kwargs)
            if prep.call_kwargs.get("stream"):
                return _AsyncOpenAIStream(response, pulse, agent_id, prep, start_time)
            record_non_stream(prep, response, start_time)
            return response

        resource.create = wrapped_async
    else:
        @functools.wraps(orig_create)
        def wrapped_sync(*args, **kwargs):
            start_time = time.monotonic()
            try:
                prep = prepare(args, kwargs)
            except CircuitBreakerException:
                raise
            except Exception:
                return orig_create(*args, **kwargs)
            response = orig_create(*args, **prep.call_kwargs)
            if prep.call_kwargs.get("stream"):
                return _SyncOpenAIStream(response, pulse, agent_id, prep, start_time)
            record_non_stream(prep, response, start_time)
            return response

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
    breaker = circuit_breaker or CircuitBreaker()

    if hasattr(client, "chat") and hasattr(client.chat, "completions"):
        _patch_openai_endpoint(
            client, client.chat.completions, monitor, agent_id, tenant_id, breaker, inject_stream_usage=True
        )
    if hasattr(client, "responses"):
        _patch_openai_endpoint(
            client, client.responses, monitor, agent_id, tenant_id, breaker, inject_stream_usage=False
        )

    mark_wrapped(client)
    return client
