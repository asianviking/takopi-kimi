"""Tests for Kimi stream-json schema decoding and runner translation."""

from __future__ import annotations

import json

from takopi.events import EventFactory
from takopi.model import (
    ActionEvent,
    CompletedEvent,
    ResumeToken,
    StartedEvent,
)

from takopi_kimi.runner import ENGINE, KimiRunState, translate_kimi_message
from takopi_kimi.schema import (
    ContentPart,
    KimiMessage,
    decode_kimi_message,
    extract_text,
)


# --- Schema decoding ---


def test_decode_simple_assistant_message():
    line = json.dumps({"role": "assistant", "content": "Hello!"})
    msg = decode_kimi_message(line)
    assert msg.role == "assistant"
    assert msg.content == "Hello!"
    assert msg.tool_calls is None


def test_decode_assistant_with_tool_calls():
    line = json.dumps({
        "role": "assistant",
        "content": "Running command...",
        "tool_calls": [
            {
                "type": "function",
                "id": "tc_1",
                "function": {"name": "Shell", "arguments": '{"command":"ls"}'},
            }
        ],
    })
    msg = decode_kimi_message(line)
    assert msg.role == "assistant"
    assert msg.tool_calls is not None
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "tc_1"
    assert msg.tool_calls[0].function is not None
    assert msg.tool_calls[0].function.name == "Shell"


def test_decode_tool_message():
    line = json.dumps({
        "role": "tool",
        "content": [{"type": "system", "text": "file1.py\nfile2.py"}],
        "tool_call_id": "tc_1",
    })
    msg = decode_kimi_message(line)
    assert msg.role == "tool"
    assert msg.tool_call_id == "tc_1"
    assert isinstance(msg.content, list)
    assert len(msg.content) == 1
    assert msg.content[0].text == "file1.py\nfile2.py"


def test_decode_bytes():
    raw = b'{"role":"assistant","content":"hi"}'
    msg = decode_kimi_message(raw)
    assert msg.role == "assistant"
    assert msg.content == "hi"


# --- extract_text ---


def test_extract_text_string():
    assert extract_text("hello") == "hello"


def test_extract_text_none():
    assert extract_text(None) == ""


def test_extract_text_parts():
    parts = [ContentPart(type="text", text="line1"), ContentPart(type="text", text="line2")]
    assert extract_text(parts) == "line1\nline2"


def test_extract_text_empty_parts():
    parts = [ContentPart(type="image_url")]
    assert extract_text(parts) == ""


# --- Runner translation ---


def _make_state(session_id: str = "test-session") -> KimiRunState:
    return KimiRunState(
        factory=EventFactory(ENGINE),
        session_id=session_id,
    )


def test_translate_assistant_updates_answer():
    state = _make_state()
    msg = KimiMessage(role="assistant", content="The answer is 42.")
    events = translate_kimi_message(msg, state=state)
    assert events == []
    assert state.last_assistant_text == "The answer is 42."


def test_translate_tool_call_emits_action_started():
    state = _make_state()
    # Need a started event on the factory first
    state.factory.started(
        ResumeToken(engine=ENGINE, value="test-session"),
        title="kimi",
    )
    msg = KimiMessage(
        role="assistant",
        content="Let me check.",
        tool_calls=[
            {
                "type": "function",
                "id": "tc_1",
                "function": {"name": "Bash", "arguments": '{"command":"ls -la"}'},
            }
        ],
    )
    # Decode through msgspec to get proper types
    raw = json.dumps({
        "role": "assistant",
        "content": "Let me check.",
        "tool_calls": [
            {
                "type": "function",
                "id": "tc_1",
                "function": {"name": "Bash", "arguments": '{"command":"ls -la"}'},
            }
        ],
    })
    parsed = decode_kimi_message(raw)
    events = translate_kimi_message(parsed, state=state)
    assert len(events) == 1
    assert isinstance(events[0], ActionEvent)
    assert events[0].phase == "started"
    assert events[0].action.kind == "command"
    assert "tc_1" in state.pending_tools


def test_translate_tool_result_emits_action_completed():
    state = _make_state()
    state.factory.started(
        ResumeToken(engine=ENGINE, value="test-session"),
        title="kimi",
    )
    from takopi.model import Action

    state.pending_tools["tc_1"] = Action(
        id="tc_1",
        kind="command",
        title="ls -la",
        detail={"tool": "Bash", "arguments": {"command": "ls -la"}},
    )
    raw = json.dumps({
        "role": "tool",
        "content": "file1.py\nfile2.py",
        "tool_call_id": "tc_1",
    })
    parsed = decode_kimi_message(raw)
    events = translate_kimi_message(parsed, state=state)
    assert len(events) == 1
    assert isinstance(events[0], ActionEvent)
    assert events[0].phase == "completed"
    assert events[0].ok is True
    assert "tc_1" not in state.pending_tools


def test_translate_tool_error_sets_ok_false():
    state = _make_state()
    state.factory.started(
        ResumeToken(engine=ENGINE, value="test-session"),
        title="kimi",
    )
    from takopi.model import Action

    state.pending_tools["tc_2"] = Action(
        id="tc_2",
        kind="command",
        title="bad-cmd",
        detail={},
    )
    raw = json.dumps({
        "role": "tool",
        "content": "ERROR: command not found",
        "tool_call_id": "tc_2",
    })
    parsed = decode_kimi_message(raw)
    events = translate_kimi_message(parsed, state=state)
    assert len(events) == 1
    assert events[0].ok is False


def test_translate_multiple_messages_tracks_final_answer():
    state = _make_state()
    translate_kimi_message(
        KimiMessage(role="assistant", content="thinking..."), state=state
    )
    assert state.last_assistant_text == "thinking..."
    translate_kimi_message(
        KimiMessage(role="assistant", content="The final answer."), state=state
    )
    assert state.last_assistant_text == "The final answer."
