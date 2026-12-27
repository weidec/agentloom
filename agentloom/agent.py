"""The AgentLoom loop: model -> policy/tool -> observation -> repeat."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .config import Config
from .errors import ProviderProtocolError, UsageError
from .policy import PermissionPolicy
from .prompts import build_system_prompt, json_tool_protocol
from .provider import (
    AssistantTurn,
    OpenAICompatibleProvider,
    parse_json_fallback,
)
from .sessions import Session
from .tools import ToolContext, ToolOutcome, ToolRegistry
from .util import clip_text, compact_json, shorten
from .workspace import Workspace

EventCallback = Callable[[str, dict[str, Any]], None]


@dataclass
class RunResult:
    session_id: str
    status: str
    final: str | None
    steps: int
    usage: dict[str, int]
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "completed"


def _message_size(message: dict[str, Any]) -> int:
    return len(json.dumps(message, ensure_ascii=False, separators=(",", ":")))


def _messages_size(messages: Sequence[dict[str, Any]]) -> int:
    return len(json.dumps(list(messages), ensure_ascii=False, separators=(",", ":")))


def _group_units(messages: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group assistant tool_calls with their immediately following tool results."""

    units: list[list[dict[str, Any]]] = []
    index = 0
    total = len(messages)
    while index < total:
        message = messages[index]
        role = message.get("role")
        if role == "assistant" and isinstance(message.get("tool_calls"), list):
            unit = [message]
            index += 1
            while index < total and messages[index].get("role") == "tool":
                unit.append(messages[index])
                index += 1
            units.append(unit)
        elif role == "tool":
            unit = []
            while index < total and messages[index].get("role") == "tool":
                unit.append(messages[index])
                index += 1
            units.append(unit)
        else:
            units.append([message])
            index += 1
    return units


def _fit_unit(unit: list[dict[str, Any]], allowance: int) -> list[dict[str, Any]]:
    """Clip text fields in one atomic unit until it fits the char allowance."""

    fitted = copy.deepcopy(unit)
    if allowance < 2:
        allowance = 2
    while _messages_size(fitted) > allowance:
        candidates: list[tuple[dict[str, Any], str]] = []
        for message in fitted:
            content = message.get("content")
            if isinstance(content, str) and len(content) > 32:
                candidates.append((message, "content"))
            calls = message.get("tool_calls")
            if isinstance(calls, list):
                for call in calls:
                    if not isinstance(call, dict):
                        continue
                    function = call.get("function")
                    if not isinstance(function, dict):
                        continue
                    arguments = function.get("arguments")
                    if isinstance(arguments, str) and len(arguments) > 32:
                        candidates.append((function, "arguments"))
        if not candidates:
            break
        container, key = max(candidates, key=lambda item: len(item[0][item[1]]))
        current = container[key]
        overflow = _messages_size(fitted) - allowance
        target = len(current) - overflow - 32
        if target < 16:
            container[key] = ""
        else:
            container[key], _ = clip_text(current, target)
    return fitted


class Agent:
    """Stateful loop driver for one session and one workspace."""

    def __init__(
        self,
        *,
        provider: OpenAICompatibleProvider,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        session: Session,
        workspace: Workspace,
        config: Config,
        on_event: EventCallback | None = None,
    ) -> None:
        self.provider = provider
        self.registry = registry
        self.policy = policy
        self.session = session
        self.workspace = workspace
        self.config = config
        self.on_event = on_event
        self.tool_context = ToolContext(
            workspace=workspace,
            session=session,
            config=config,
            secrets=(config.api_key,) if config.api_key else (),
            secret_env_names=(config.api_key_env,) if config.api_key and config.api_key_env else (),
        )
        self.system_prompt = build_system_prompt(
            workspace.root,
            permission_mode=policy.mode,
            tool_names=registry.names(),
        )

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event, data)

    def _base_system_text(self) -> str:
        text = self.system_prompt
        if self.config.tool_mode == "json":
            text += json_tool_protocol(self.registry.schemas())
        return text

    def _compaction_notice(
        self, dropped_units: list[list[dict[str, Any]]], max_context_chars: int
    ) -> str:
        dropped_messages = [message for unit in dropped_units for message in unit]
        user_snippets: list[str] = []
        tool_names: list[str] = []
        for message in dropped_messages:
            if message.get("role") == "user" and isinstance(message.get("content"), str):
                snippet = shorten(message["content"], 140)
                if snippet and snippet not in user_snippets:
                    user_snippets.append(snippet)
            calls = message.get("tool_calls")
            if message.get("role") == "assistant" and isinstance(calls, list):
                for call in calls:
                    if isinstance(call, dict) and isinstance(call.get("name"), str):
                        tool_names.append(call["name"])
                    elif isinstance(call, dict) and isinstance(call.get("function"), dict):
                        name = call["function"].get("name")
                        if isinstance(name, str):
                            tool_names.append(name)
        parts = [
            "[AgentLoom context note]",
            f"{len(dropped_messages)} earlier message(s) were omitted from this request to fit "
            f"max_context_chars={max_context_chars}.",
            "The full transcript is still stored in the session JSONL and can be inspected or resumed.",
        ]
        if user_snippets:
            shown = user_snippets[:3]
            parts.append("Omitted user request(s): " + " | ".join(f'"{item}"' for item in shown))
            if len(user_snippets) > len(shown):
                parts.append(f"(+{len(user_snippets) - len(shown)} more)")
        if tool_names:
            unique_tools = list(dict.fromkeys(tool_names))
            shown_tools = ", ".join(unique_tools[:12])
            if len(unique_tools) > 12:
                shown_tools += ", ..."
            parts.append(f"Omitted tool call(s): {shown_tools}.")
        return " ".join(parts)

    def build_model_messages(self) -> list[dict[str, Any]]:
        """Build a bounded request view of the system prompt and transcript."""

        system_text = self._base_system_text()
        base_system = {"role": "system", "content": system_text}
        raw_messages = self.session.messages
        if not raw_messages:
            return [base_system]

        full = [base_system, *raw_messages]
        budget = self.config.max_context_chars
        if _messages_size(full) <= budget:
            return full

        units = _group_units(raw_messages)
        unit_count = len(units)
        chosen: tuple[list[list[dict[str, Any]]], str, dict[str, Any]] | None = None

        for keep in range(unit_count - 1, 0, -1):
            dropped = units[: unit_count - keep]
            notice = self._compaction_notice(dropped, budget)
            system = {"role": "system", "content": system_text + "\n\n" + notice}
            candidate = [system, *[message for unit in units[unit_count - keep :] for message in unit]]
            if _messages_size(candidate) <= budget:
                chosen = (units[unit_count - keep :], notice, system)
                break

        if chosen is not None:
            kept_units, notice, system = chosen
            self._emit(
                "compaction",
                {
                    "omitted_units": unit_count - len(kept_units),
                    "kept_units": len(kept_units),
                    "notice_chars": len(notice),
                },
            )
            messages: list[dict[str, Any]] = [system]
            for unit in kept_units:
                messages.extend(copy.deepcopy(unit))
            return messages

        # Even the newest atomic unit does not fit with the notice. Keep that
        # unit and clip its largest text fields for the request view only.
        dropped = units[:-1]
        notice = self._compaction_notice(dropped, budget) if dropped else ""
        system_content = system_text + ("\n\n" + notice if notice else "")
        system = {"role": "system", "content": system_content}
        allowance = budget - _message_size(system) - 1
        fitted = _fit_unit(units[-1], max(2, allowance))
        self._emit(
            "compaction",
            {
                "omitted_units": len(dropped),
                "kept_units": 1,
                "clipped_newest_unit": True,
                "notice_chars": len(notice),
            },
        )
        return [system, *fitted]

    def _can_continue(self) -> bool:
        if not self.session.messages:
            return False
        last = self.session.messages[-1]
        if last.get("role") in ("user", "tool"):
            return True
        if last.get("role") == "assistant" and last.get("tool_calls"):
            return True
        return False

    def _call_provider(self, messages: list[dict[str, Any]]) -> AssistantTurn:
        tools = None if self.config.tool_mode == "json" else self.registry.schemas()
        turn = self.provider.complete(messages, tools)
        if not isinstance(turn, AssistantTurn):
            raise ProviderProtocolError("provider returned an unexpected result object")
        return turn

    def _apply_json_fallback(self, turn: AssistantTurn) -> AssistantTurn:
        if self.config.tool_mode not in ("auto", "json"):
            return turn
        strict = self.config.tool_mode == "json"
        if not turn.tool_calls:
            fallback = parse_json_fallback(turn.content, strict=strict)
            if fallback is not None:
                fallback.usage = turn.usage
                fallback.finish_reason = turn.finish_reason
                return fallback
        return turn

    def run(self, user_input: str | None = None) -> RunResult:
        self.session.repair_incomplete_tail()
        if user_input is not None:
            if not isinstance(user_input, str) or not user_input.strip():
                raise UsageError("prompt must not be blank")
            self.session.append_message({"role": "user", "content": user_input})
        elif not self._can_continue():
            raise UsageError("session has no pending work; provide a follow-up prompt")

        trace: list[dict[str, Any]] = []
        steps = 0

        while steps < self.config.max_steps:
            steps += 1
            self._emit("step_start", {"step": steps})
            messages = self.build_model_messages()
            turn = self._call_provider(messages)
            self.session.record_usage(turn.usage)
            turn = self._apply_json_fallback(turn)
            self.session.append_message(turn.to_message())

            if not turn.tool_calls:
                content = turn.content or ""
                if not content.strip():
                    raise ProviderProtocolError("model returned an empty final message")
                self._emit("final", {"step": steps, "chars": len(content)})
                return RunResult(
                    session_id=self.session.id,
                    status="completed",
                    final=content,
                    steps=steps,
                    usage=self.session.usage_snapshot(),
                    trace=trace,
                )

            finished = False
            final_text: str | None = None
            for call in turn.tool_calls:
                if finished:
                    skipped = compact_json(
                        {
                            "ok": False,
                            "error": "Tool call was not executed because an earlier finish call ended the run.",
                            "skipped": True,
                        }
                    )
                    self.session.append_message(
                        {"role": "tool", "tool_call_id": call.id, "content": skipped}
                    )
                    continue

                if call.argument_error:
                    message = (
                        f"invalid arguments for tool '{call.name}': {call.argument_error}"
                    )
                    outcome = ToolOutcome(
                        content=compact_json({"ok": False, "error": message}),
                        is_error=True,
                        error=message,
                    )
                else:
                    outcome = self.registry.invoke(
                        call.name, call.arguments, self.tool_context, self.policy
                    )

                trace_entry: dict[str, Any] = {
                    "step": steps,
                    "tool": call.name,
                    "ok": not outcome.is_error,
                    "denied": outcome.denied,
                    "truncated": outcome.truncated,
                    "terminal": outcome.terminal,
                    "error": shorten(outcome.error, 300) if outcome.error else None,
                }
                trace.append(trace_entry)
                self.session.append_message(
                    {"role": "tool", "tool_call_id": call.id, "content": outcome.content}
                )
                self._emit(
                    "tool",
                    {
                        **trace_entry,
                        "arguments": call.arguments,
                        "argument_error": call.argument_error,
                    },
                )
                if outcome.terminal:
                    finished = True
                    final_text = outcome.content

            if finished:
                self._emit("final", {"step": steps, "chars": len(final_text or "")})
                return RunResult(
                    session_id=self.session.id,
                    status="completed",
                    final=final_text,
                    steps=steps,
                    usage=self.session.usage_snapshot(),
                    trace=trace,
                )

        message = (
            f"maximum steps ({self.config.max_steps}) reached without a final answer; "
            f"continue with --resume {self.session.id} or raise --max-steps"
        )
        self._emit("max_steps", {"step": steps, "message": message})
        return RunResult(
            session_id=self.session.id,
            status="max_steps",
            final=None,
            steps=steps,
            usage=self.session.usage_snapshot(),
            trace=trace,
        )


__all__ = ["Agent", "RunResult"]
