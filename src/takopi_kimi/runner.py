"""Kimi Code CLI engine runner for Takopi."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgspec

from takopi.backends import EngineBackend, EngineConfig
from takopi.config import ConfigError
from takopi.events import EventFactory
from takopi.logging import get_logger
from takopi.model import Action, EngineId, ResumeToken, TakopiEvent
from takopi.runner import JsonlSubprocessRunner, ResumeTokenMixin, Runner
from takopi.runners.run_options import get_run_options
from takopi.runners.tool_actions import tool_kind_and_title

from . import schema as kimi_schema

logger = get_logger(__name__)

ENGINE: EngineId = "kimi"

__all__ = [
    "ENGINE",
    "KimiRunner",
    "translate_kimi_message",
]

_RESUME_RE = re.compile(
    r"(?im)^\s*`?kimi\s+(?:-S|--session|resume)\s+(?P<token>[^`\s]+)`?\s*$"
)

_TOOL_PATH_KEYS = ("file_path", "path", "notebook_path")


def _parse_tool_arguments(arguments: str) -> dict[str, Any]:
    try:
        parsed = json.loads(arguments)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return {}


def translate_kimi_message(
    message: kimi_schema.KimiMessage,
    *,
    state: KimiRunState,
) -> list[TakopiEvent]:
    """Translate a Kimi stream-json message into Takopi events."""
    factory = state.factory
    events: list[TakopiEvent] = []

    if message.role == "assistant":
        text = kimi_schema.extract_text(message.content)
        if text:
            state.last_assistant_text = text

        if message.tool_calls:
            for tc in message.tool_calls:
                if tc.function is None or not tc.id:
                    continue
                tool_input = _parse_tool_arguments(tc.function.arguments)
                kind, title = tool_kind_and_title(
                    tc.function.name,
                    tool_input,
                    path_keys=_TOOL_PATH_KEYS,
                )
                action = Action(
                    id=tc.id,
                    kind=kind,
                    title=title,
                    detail={
                        "tool": tc.function.name,
                        "arguments": tool_input,
                    },
                )
                state.pending_tools[tc.id] = action
                events.append(
                    factory.action_started(
                        action_id=tc.id,
                        kind=kind,
                        title=title,
                        detail=action.detail,
                    )
                )

    elif message.role == "tool" and message.tool_call_id:
        action = state.pending_tools.pop(message.tool_call_id, None)
        output = kimi_schema.extract_text(message.content)
        is_error = output.startswith("ERROR:") if output else False

        if action is not None:
            detail = dict(action.detail) if action.detail else {}
            detail["output_len"] = len(output)
            if is_error:
                detail["error"] = output[:200]
            events.append(
                factory.action_completed(
                    action_id=action.id,
                    kind=action.kind,
                    title=action.title,
                    detail=detail,
                    ok=not is_error,
                )
            )
        else:
            events.append(
                factory.action_completed(
                    action_id=message.tool_call_id,
                    kind="tool",
                    title="tool",
                    detail={"output_len": len(output)},
                    ok=not is_error,
                )
            )

    return events


@dataclass(slots=True)
class KimiRunState:
    factory: EventFactory
    session_id: str
    started: bool = False
    pending_tools: dict[str, Action] = field(default_factory=dict)
    last_assistant_text: str | None = None
    note_seq: int = 0


class KimiRunner(ResumeTokenMixin, JsonlSubprocessRunner):
    engine: EngineId = ENGINE
    resume_re = _RESUME_RE
    logger = logger

    def __init__(
        self,
        *,
        kimi_cmd: str = "kimi",
        model: str | None = None,
        extra_args: list[str] | None = None,
        title: str = "kimi",
    ) -> None:
        self.kimi_cmd = kimi_cmd
        self.model = model
        self.extra_args = extra_args or []
        self.session_title = title

    def command(self) -> str:
        return self.kimi_cmd

    def build_args(
        self,
        prompt: str,
        resume: ResumeToken | None,
        *,
        state: Any,
    ) -> list[str]:
        args = list(self.extra_args)

        # Model override: per-run > config
        model = self.model
        run_options = get_run_options()
        if run_options is not None and run_options.model:
            model = run_options.model

        if model:
            args.extend(["-m", model])

        args.extend([
            "--print",
            "--output-format", "stream-json",
            "--session", state.session_id,
        ])

        return args

    def stdin_payload(
        self,
        prompt: str,
        resume: ResumeToken | None,
        *,
        state: Any,
    ) -> bytes | None:
        return prompt.encode()

    def new_state(
        self, prompt: str, resume: ResumeToken | None
    ) -> KimiRunState:
        session_id = resume.value if resume else str(uuid.uuid4())
        return KimiRunState(
            factory=EventFactory(ENGINE),
            session_id=session_id,
        )

    def start_run(
        self,
        prompt: str,
        resume: ResumeToken | None,
        *,
        state: KimiRunState,
    ) -> None:
        pass

    def decode_jsonl(self, *, line: bytes) -> kimi_schema.KimiMessage:
        return kimi_schema.decode_kimi_message(line)

    def decode_error_events(
        self,
        *,
        raw: str,
        line: str,
        error: Exception,
        state: KimiRunState,
    ) -> list[TakopiEvent]:
        if isinstance(error, msgspec.DecodeError):
            self.get_logger().warning(
                "jsonl.msgspec.invalid",
                tag=self.tag(),
                error=str(error),
            )
            return []
        return super().decode_error_events(
            raw=raw, line=line, error=error, state=state
        )

    def invalid_json_events(
        self,
        *,
        raw: str,
        line: str,
        state: KimiRunState,
    ) -> list[TakopiEvent]:
        # Kimi may emit plain-text error lines; ignore them.
        return []

    def translate(
        self,
        data: kimi_schema.KimiMessage,
        *,
        state: KimiRunState,
        resume: ResumeToken | None,
        found_session: ResumeToken | None,
    ) -> list[TakopiEvent]:
        events: list[TakopiEvent] = []

        # Emit StartedEvent on first message.
        if not state.started:
            token = ResumeToken(engine=ENGINE, value=state.session_id)
            events.append(
                state.factory.started(token, title=self.session_title)
            )
            state.started = True

        events.extend(translate_kimi_message(data, state=state))
        return events

    def format_resume(self, token: ResumeToken) -> str:
        if token.engine != self.engine:
            raise RuntimeError(f"resume token is for engine {token.engine!r}")
        return f"`kimi -S {token.value}`"

    def process_error_events(
        self,
        rc: int,
        *,
        resume: ResumeToken | None,
        found_session: ResumeToken | None,
        state: KimiRunState,
    ) -> list[TakopiEvent]:
        message = f"kimi failed (rc={rc})."
        resume_for_completed = found_session or resume
        return [
            self.note_event(message, state=state, ok=False),
            state.factory.completed_error(
                error=message,
                answer=state.last_assistant_text or "",
                resume=resume_for_completed,
            ),
        ]

    def stream_end_events(
        self,
        *,
        resume: ResumeToken | None,
        found_session: ResumeToken | None,
        state: KimiRunState,
    ) -> list[TakopiEvent]:
        resume_for_completed = found_session or resume
        answer = state.last_assistant_text or ""
        if not found_session:
            return [
                state.factory.completed_error(
                    error="kimi finished but no session was captured",
                    answer=answer,
                    resume=resume_for_completed,
                )
            ]
        return [
            state.factory.completed_ok(
                answer=answer,
                resume=resume_for_completed,
            )
        ]


def build_runner(config: EngineConfig, config_path: Path) -> Runner:
    """Build a :class:`KimiRunner` from ``[kimi]`` config."""
    kimi_cmd = shutil.which("kimi") or "kimi"

    model = config.get("model")
    if model is not None and not isinstance(model, str):
        raise ConfigError(
            f"Invalid `kimi.model` in {config_path}; expected a string."
        )

    extra_args_value = config.get("extra_args")
    if extra_args_value is None:
        extra_args: list[str] = []
    elif isinstance(extra_args_value, list) and all(
        isinstance(item, str) for item in extra_args_value
    ):
        extra_args = list(extra_args_value)
    else:
        raise ConfigError(
            f"Invalid `kimi.extra_args` in {config_path}; expected a list of strings."
        )

    return KimiRunner(
        kimi_cmd=kimi_cmd,
        model=model,
        extra_args=extra_args,
    )


BACKEND = EngineBackend(
    id="kimi",
    build_runner=build_runner,
    cli_cmd="kimi",
    install_cmd="pip install kimi-cli",
)
