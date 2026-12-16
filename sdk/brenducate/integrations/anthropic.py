"""
Brenducate SDK — Anthropic Sync & Async Client Auto-Instrumentation

Supports `Anthropic` and `AsyncAnthropic` across:
  - `client.messages.create(...)` (non-streaming & `stream=True`)
  - `client.messages.stream(...)` context manager (`with` / `async with`)
"""

import functools
import time
from typing import Any, Dict, List, Optional, Tuple

from ..circuit_breaker import CircuitBreaker, CircuitBreakerException
from ..monitor import Brenducate
from ..pricing import extract_anthropic_usage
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

_DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"


def _extract_anthropic_preview(response: Any) -> str:
    content = get_field(response, "content")
    if not isinstance(content, (list, tuple)):
        return ""
    parts = [str(get_field(b, "text", "") or "") for b in content]
    return " ".join(p for p in parts if p)[:300]


def _extract_anthropic_tool_calls(response: Any) -> List[Tuple[str, Any]]:
    content = get_field(response, "content")
    if not isinstance(content, (list, tuple)):
        return []
    calls: List[Tuple[str, Any]] = []
    for block in content:
        if get_field(block, "type") == "tool_use":
            name = get_field(block, "name")
            if name:
                binput = get_field(block, "input")
                calls.append((str(name), binput if binput is not None else {}))
    return calls


class _AnthropicStreamBase:
    """Shared SSE event accumulation, snapshot fallback, and idempotent finalization."""

    def __init__(
        self,
        target: Any,
        pulse: Brenducate,
        agent_id: str,
        prepared: PreparedCall,
        start_time: float,
        is_manager: bool = False,
    ) -> None:
        self._target = target
        self._stream = None if is_manager else target
        self._pulse = pulse
        self._agent_id = agent_id
        self._prepared = prepared
        self._start_time = start_time
        self._usage_acc = {
            "input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "output_tokens": 0,
        }
        self._text: List[str] = []
        self._tool_blocks: Dict[int, Dict[str, Any]] = {}
        self._snapshot_tool_calls: List[Tuple[str, Any]] = []
        self._finalized = False

    def _merge_usage(self, usage_obj: Any) -> None:
        if usage_obj is None:
            return
        parsed = extract_anthropic_usage(usage_obj)
        self._usage_acc["input_tokens"] = max(self._usage_acc["input_tokens"], parsed.input_tokens)
        self._usage_acc["cache_read_input_tokens"] = max(
            self._usage_acc["cache_read_input_tokens"], parsed.cached_input_tokens
        )
        self._usage_acc["cache_creation_input_tokens"] = max(
            self._usage_acc["cache_creation_input_tokens"], parsed.cache_creation_tokens
        )
        self._usage_acc["output_tokens"] = max(self._usage_acc["output_tokens"], parsed.output_tokens)

    def _inspect_event(self, event: Any) -> None:
        etype = get_field(event, "type")
        if etype == "message_start":
            msg = get_field(event, "message")
            self._merge_usage(get_field(msg, "usage"))
        elif etype == "message_delta":
            self._merge_usage(get_field(event, "usage"))
        elif etype == "content_block_start":
            cb = get_field(event, "content_block")
            if get_field(cb, "type") == "tool_use" and get_field(cb, "name"):
                idx = get_field(event, "index")
                if not isinstance(idx, int):
                    idx = len(self._tool_blocks)
                self._tool_blocks[idx] = {
                    "name": str(get_field(cb, "name")),
                    "partial_json": "",
                    "initial_input": get_field(cb, "input"),
                }
        elif etype == "content_block_delta":
            delta = get_field(event, "delta")
            txt = get_field(delta, "text")
            if txt and sum(len(x) for x in self._text) < 300:
                self._text.append(str(txt))
            if get_field(delta, "type") == "input_json_delta":
                partial = get_field(delta, "partial_json")
                if isinstance(partial, str):
                    idx = get_field(event, "index")
                    if not isinstance(idx, int):
                        idx = max(self._tool_blocks.keys()) if self._tool_blocks else -1
                    if idx in self._tool_blocks:
                        self._tool_blocks[idx]["partial_json"] += partial

    def _snapshot_from_stream(self) -> None:
        snap = getattr(self._stream, "current_message_snapshot", None) if self._stream else None
        if snap is None:
            return
        self._merge_usage(get_field(snap, "usage"))
        if not self._text:
            preview = _extract_anthropic_preview(snap)
            if preview:
                self._text.append(preview)
        if not self._tool_blocks and not self._snapshot_tool_calls:
            self._snapshot_tool_calls = _extract_anthropic_tool_calls(snap)

    def _collect_tool_calls(self) -> List[Tuple[str, Any]]:
        if self._tool_blocks:
            return [
                (
                    self._tool_blocks[idx]["name"],
                    self._tool_blocks[idx]["partial_json"]
                    or self._tool_blocks[idx]["initial_input"]
                    or {},
                )
                for idx in sorted(self._tool_blocks.keys())
            ]
        return list(self._snapshot_tool_calls)

    def _finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        latency_ms = int((time.monotonic() - self._start_time) * 1000)
        try:
            complete_call(
                pulse=self._pulse,
                agent_id=self._agent_id,
                provider_label="Anthropic",
                prepared=self._prepared,
                usage=extract_anthropic_usage(self._usage_acc),
                content_preview="".join(self._text),
                latency_ms=latency_ms,
                tool_calls=self._collect_tool_calls(),
            )
        except CircuitBreakerException:
            raise
        except Exception:
            pass

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream if self._stream is not None else self._target, name)


class _SyncAnthropicStream(_AnthropicStreamBase):
    def __init__(self, target, pulse, agent_id, prepared, start_time, is_manager: bool = False) -> None:
        super().__init__(target, pulse, agent_id, prepared, start_time, is_manager)
        self._iter = None if is_manager else iter(target)

    def __iter__(self):
        if self._iter is None and self._stream is not None:
            self._iter = iter(self._stream)
        return self

    def __next__(self):
        try:
            ev = next(self._iter)
            try:
                self._inspect_event(ev)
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


class _AsyncAnthropicStream(_AnthropicStreamBase):
    def __init__(self, target, pulse, agent_id, prepared, start_time, is_manager: bool = False) -> None:
        super().__init__(target, pulse, agent_id, prepared, start_time, is_manager)
        self._aiter = None if is_manager else target.__aiter__()

    def __aiter__(self):
        if self._aiter is None and self._stream is not None:
            self._aiter = self._stream.__aiter__()
        return self

    async def __anext__(self):
        try:
            ev = await self._aiter.__anext__()
            try:
                self._inspect_event(ev)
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


def wrap_anthropic(
    client: Any,
    brenducate: Optional[Brenducate] = None,
    pulse: Optional[Brenducate] = None,
    agent_id: str = "anthropic-agent",
    tenant_id: Optional[str] = None,
    circuit_breaker: Optional[CircuitBreaker] = None,
) -> Any:
    """
    Wrap an Anthropic or AsyncAnthropic client with in-process Brenducate guardrails.
    Idempotent: calling `wrap_anthropic(client)` more than once is a safe no-op.
    """
    if is_wrapped(client):
        return client
    monitor = brenducate or pulse or Brenducate()
    breaker = circuit_breaker or CircuitBreaker()

    if hasattr(client, "messages"):
        orig_create = getattr(client.messages, "create", None)
        orig_stream = getattr(client.messages, "stream", None)
        is_async = is_async_client(client, orig_create)

        def prepare(kwargs: Dict[str, Any]) -> PreparedCall:
            return evaluate_pre_call_guardrails(
                pulse=monitor,
                breaker=breaker,
                default_tenant=tenant_id,
                raw_kwargs=kwargs,
                default_model=_DEFAULT_ANTHROPIC_MODEL,
                prompt_str=extract_messages_prompt(kwargs.get("messages")),
            )

        def record_non_stream(prep: PreparedCall, response: Any, start_time: float) -> None:
            try:
                complete_call(
                    pulse=monitor,
                    agent_id=agent_id,
                    provider_label="Anthropic",
                    prepared=prep,
                    usage=extract_anthropic_usage(get_field(response, "usage")),
                    content_preview=_extract_anthropic_preview(response),
                    latency_ms=int((time.monotonic() - start_time) * 1000),
                    tool_calls=_extract_anthropic_tool_calls(response),
                )
            except CircuitBreakerException:
                raise
            except Exception:
                pass

        if orig_create is not None:
            if is_async:
                @functools.wraps(orig_create)
                async def wrapped_async_create(*args, **kwargs):
                    start_time = time.monotonic()
                    try:
                        prep = prepare(kwargs)
                    except CircuitBreakerException:
                        raise
                    except Exception:
                        return await orig_create(*args, **kwargs)
                    response = await orig_create(*args, **prep.call_kwargs)
                    if prep.call_kwargs.get("stream"):
                        return _AsyncAnthropicStream(response, monitor, agent_id, prep, start_time, is_manager=False)
                    record_non_stream(prep, response, start_time)
                    return response

                client.messages.create = wrapped_async_create
            else:
                @functools.wraps(orig_create)
                def wrapped_sync_create(*args, **kwargs):
                    start_time = time.monotonic()
                    try:
                        prep = prepare(kwargs)
                    except CircuitBreakerException:
                        raise
                    except Exception:
                        return orig_create(*args, **kwargs)
                    response = orig_create(*args, **prep.call_kwargs)
                    if prep.call_kwargs.get("stream"):
                        return _SyncAnthropicStream(response, monitor, agent_id, prep, start_time, is_manager=False)
                    record_non_stream(prep, response, start_time)
                    return response

                client.messages.create = wrapped_sync_create

        if orig_stream is not None:
            @functools.wraps(orig_stream)
            def wrapped_stream(*args, **kwargs):
                start_time = time.monotonic()
                try:
                    prep = prepare(kwargs)
                except CircuitBreakerException:
                    raise
                except Exception:
                    return orig_stream(*args, **kwargs)
                mgr = orig_stream(*args, **prep.call_kwargs)
                if is_async or (hasattr(mgr, "__aenter__") and not hasattr(mgr, "__enter__")):
                    return _AsyncAnthropicStream(mgr, monitor, agent_id, prep, start_time, is_manager=True)
                return _SyncAnthropicStream(mgr, monitor, agent_id, prep, start_time, is_manager=True)

            client.messages.stream = wrapped_stream

    mark_wrapped(client)
    return client
