"""
Brenducate SDK — Anthropic Sync & Async Provider Adapter

Pure protocol translator over `CallGuardrail` for `Anthropic` and `AsyncAnthropic`:
  - `client.messages.create(...)` (non-streaming & `stream=True`)
  - `client.messages.stream(...)` context manager (`with` / `async with`)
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
from ..pricing import extract_anthropic_usage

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


def _extract_non_stream_data(response: Any) -> CompletedCallData:
    return CompletedCallData(
        usage=extract_anthropic_usage(get_field(response, "usage")),
        content_preview=_extract_anthropic_preview(response),
        tool_calls=_extract_anthropic_tool_calls(response),
    )


class _AnthropicStreamCollector:
    """Pure Anthropic SSE event and message-snapshot parser for CallGuardrail streams."""

    def __init__(self) -> None:
        self._usage_acc = {
            "input_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "output_tokens": 0,
        }
        self._text: List[str] = []
        self._tool_blocks: Dict[int, Dict[str, Any]] = {}
        self._snapshot_tool_calls: List[Tuple[str, Any]] = []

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

    def inspect(self, event: Any) -> None:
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

    def on_exit(self, stream: Any) -> None:
        snap = getattr(stream, "current_message_snapshot", None)
        if snap is None:
            return
        self._merge_usage(get_field(snap, "usage"))
        if not self._text:
            preview = _extract_anthropic_preview(snap)
            if preview:
                self._text.append(preview)
        if not self._tool_blocks and not self._snapshot_tool_calls:
            self._snapshot_tool_calls = _extract_anthropic_tool_calls(snap)

    def finish(self) -> CompletedCallData:
        if self._tool_blocks:
            tool_calls: List[Tuple[str, Any]] = [
                (
                    self._tool_blocks[idx]["name"],
                    self._tool_blocks[idx]["partial_json"]
                    or self._tool_blocks[idx]["initial_input"]
                    or {},
                )
                for idx in sorted(self._tool_blocks.keys())
            ]
        else:
            tool_calls = list(self._snapshot_tool_calls)
        return CompletedCallData(
            usage=extract_anthropic_usage(self._usage_acc),
            content_preview="".join(self._text),
            tool_calls=tool_calls,
        )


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
    guardrail = monitor._create_guardrail(
        agent_id=agent_id,
        provider_label="Anthropic",
        default_tenant=tenant_id,
        breaker=circuit_breaker or CircuitBreaker(),
    )

    if hasattr(client, "messages"):
        orig_create = getattr(client.messages, "create", None)
        orig_stream = getattr(client.messages, "stream", None)
        is_async = is_async_client(client, orig_create)
        extract_prompt = lambda kw: extract_messages_prompt(kw.get("messages"))

        if orig_create is not None:
            if is_async:
                @functools.wraps(orig_create)
                async def wrapped_async_create(*args, **kwargs):
                    return await guardrail.execute_async(
                        raw_kwargs=kwargs,
                        default_model=_DEFAULT_ANTHROPIC_MODEL,
                        extract_prompt=extract_prompt,
                        invoke=lambda ctx: orig_create(*args, **ctx.call_kwargs),
                        invoke_raw=lambda: orig_create(*args, **kwargs),
                        handle_response=lambda resp, ctx, complete: (
                            guardrail.wrap_async_stream(
                                resp, _AnthropicStreamCollector(), complete, is_manager=False
                            )
                            if ctx.call_kwargs.get("stream")
                            else (complete(_extract_non_stream_data(resp)), resp)[1]
                        ),
                    )

                client.messages.create = wrapped_async_create
            else:
                @functools.wraps(orig_create)
                def wrapped_sync_create(*args, **kwargs):
                    return guardrail.execute_sync(
                        raw_kwargs=kwargs,
                        default_model=_DEFAULT_ANTHROPIC_MODEL,
                        extract_prompt=extract_prompt,
                        invoke=lambda ctx: orig_create(*args, **ctx.call_kwargs),
                        invoke_raw=lambda: orig_create(*args, **kwargs),
                        handle_response=lambda resp, ctx, complete: (
                            guardrail.wrap_sync_stream(
                                resp, _AnthropicStreamCollector(), complete, is_manager=False
                            )
                            if ctx.call_kwargs.get("stream")
                            else (complete(_extract_non_stream_data(resp)), resp)[1]
                        ),
                    )

                client.messages.create = wrapped_sync_create

        if orig_stream is not None:
            @functools.wraps(orig_stream)
            def wrapped_stream(*args, **kwargs):
                def wrap_mgr(mgr: Any, _ctx: Any, complete: Any) -> Any:
                    if is_async or (hasattr(mgr, "__aenter__") and not hasattr(mgr, "__enter__")):
                        return guardrail.wrap_async_stream(
                            mgr, _AnthropicStreamCollector(), complete, is_manager=True
                        )
                    return guardrail.wrap_sync_stream(
                        mgr, _AnthropicStreamCollector(), complete, is_manager=True
                    )

                return guardrail.execute_sync(
                    raw_kwargs=kwargs,
                    default_model=_DEFAULT_ANTHROPIC_MODEL,
                    extract_prompt=extract_prompt,
                    invoke=lambda ctx: orig_stream(*args, **ctx.call_kwargs),
                    invoke_raw=lambda: orig_stream(*args, **kwargs),
                    handle_response=wrap_mgr,
                )

            client.messages.stream = wrapped_stream

    mark_wrapped(client)
    return client
