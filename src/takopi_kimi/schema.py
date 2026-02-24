"""Msgspec models for Kimi Code CLI stream-json output."""

from __future__ import annotations

from typing import Any

import msgspec


class ContentPart(msgspec.Struct, frozen=True, omit_defaults=True):
    type: str = ""
    text: str = ""


class ToolCallFunction(msgspec.Struct, frozen=True):
    name: str
    arguments: str = ""


class ToolCall(msgspec.Struct, frozen=True):
    type: str = "function"
    id: str = ""
    function: ToolCallFunction | None = None


class KimiMessage(msgspec.Struct, frozen=True, omit_defaults=True):
    """A single JSONL message from ``kimi --print --output-format stream-json``.

    Kimi emits OpenAI-compatible chat messages:
    - ``role="assistant"`` with optional ``tool_calls``
    - ``role="tool"`` with ``tool_call_id`` referencing a prior tool call
    """

    role: str
    content: str | list[ContentPart] | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


_decoder = msgspec.json.Decoder(KimiMessage)


def decode_kimi_message(line: str | bytes) -> KimiMessage:
    """Decode a single JSONL line into a :class:`KimiMessage`."""
    if isinstance(line, str):
        line = line.encode()
    return _decoder.decode(line)


def extract_text(content: str | list[ContentPart] | None) -> str:
    """Extract plain text from a message content field."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content:
        if part.text:
            parts.append(part.text)
    return "\n".join(parts)
