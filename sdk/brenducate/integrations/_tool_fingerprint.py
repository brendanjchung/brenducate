"""
Brenducate SDK — Canonical, Privacy-Safe Tool-Call Fingerprinting

Extracts deterministic signatures from actual LLM tool calls (`name + canonical args`)
so the in-process loop detector catches genuine repetitive tool loops in <1ms without
false-positiving on legitimate multi-step LLM calls using the same model.
"""

import hashlib
import json
from typing import Any, Optional, Sequence, Tuple


def canonicalize_args(raw_args: Any) -> str:
    """Normalize tool-call arguments into a deterministic string regardless of JSON key order."""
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


def hash_string_hex(text: str) -> str:
    """Return a 16-hex-char SHA-256 prefix for collision-free, metadata-only signatures."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def format_tool_call_signature(
    calls: Sequence[Tuple[str, Any]],
    capture_prompts: bool,
) -> Optional[str]:
    """
    Build a deterministic signature for the tool call(s) emitted in an LLM turn.

    - Returns `None` when no tool calls were emitted (plain text turns never trip the loop breaker).
    - When `capture_prompts` is False, emits `name#<sha256_prefix>` so zero raw argument
      text ever leaves the user's servers while preserving exact loop equality.
    - When `capture_prompts` is True, emits `name(canon_args)` (or appends `#<hash>` for
      payloads >200 chars so large arguments differing late in the string never collide).
    """
    if not calls:
        return None

    parts = []
    for raw_name, raw_args in calls:
        name = str(raw_name or "").strip()
        if not name:
            continue
        canon_args = canonicalize_args(raw_args)
        arg_hash = hash_string_hex(canon_args)
        if not capture_prompts:
            parts.append(f"{name}#{arg_hash}")
        else:
            full = f"{name}({canon_args})"
            if len(full) <= 200:
                parts.append(full)
            else:
                parts.append(f"{name}({canon_args[:140]}...#{arg_hash})")

    return "; ".join(parts) if parts else None
