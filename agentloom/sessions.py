"""Append-only JSONL sessions that can be resumed and inspected by hand."""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

from .errors import SessionError
from .util import compact_json, new_session_id, utc_now

SESSION_VERSION = 1
SESSION_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$")
USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def new_usage() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
        "reported_calls": 0,
    }


def normalise_usage(usage: Any) -> dict[str, Any]:
    """Return token deltas plus a ``reported`` flag from provider usage."""

    delta: dict[str, Any] = {key: 0 for key in USAGE_KEYS}
    delta["reported"] = False
    if not isinstance(usage, Mapping):
        return delta
    if "reported" in usage and not bool(usage.get("reported")):
        return delta
    present = False
    for key in USAGE_KEYS:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            delta[key] = value
            present = True
    if present:
        delta["reported"] = True
        if delta["total_tokens"] == 0:
            delta["total_tokens"] = delta["prompt_tokens"] + delta["completion_tokens"]
    return delta


class Session:
    """One run's conversation, plan memory, and cumulative usage."""

    def __init__(
        self,
        *,
        store: "SessionStore",
        session_id: str,
        path: Path,
        created_at: str,
        task: str = "",
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        todos: list[dict[str, str]] | None = None,
        todo_note: str = "",
        usage: dict[str, int] | None = None,
    ) -> None:
        self.store = store
        self.id = session_id
        self.path = path
        self.created_at = created_at
        self.task = task
        self.model = model
        self.messages: list[dict[str, Any]] = messages or []
        self.todos: list[dict[str, str]] = todos or []
        self.todo_note = todo_note
        self.usage: dict[str, int] = usage or new_usage()

    def _append(self, event: dict[str, Any]) -> None:
        line = compact_json(event) + "\n"
        try:
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise SessionError(f"cannot append to session file: {self.path}") from exc

    def append_message(self, message: dict[str, Any]) -> None:
        if not isinstance(message, dict) or message.get("role") not in {
            "user",
            "assistant",
            "tool",
        }:
            raise SessionError("session messages must be objects with role user, assistant, or tool")
        try:
            copied = json.loads(json.dumps(message, ensure_ascii=False))
        except (TypeError, ValueError) as exc:
            raise SessionError("session message is not JSON serializable") from exc
        event = {"type": "message", "ts": utc_now(), "message": copied}
        self._append(event)
        self.messages.append(copied)

    def set_todos(self, todos: list[dict[str, str]], note: str) -> None:
        copied = [
            {"content": str(item["content"]), "status": str(item["status"])}
            for item in todos
        ]
        note = str(note)
        event = {
            "type": "todos",
            "ts": utc_now(),
            "todos": copied,
            "note": note,
        }
        self._append(event)
        self.todos = copy.deepcopy(copied)
        self.todo_note = note

    def record_usage(self, provider_usage: Any) -> dict[str, int]:
        delta = normalise_usage(provider_usage)
        event = {"type": "usage", "ts": utc_now(), "usage": delta}
        self._append(event)
        self.usage["calls"] += 1
        if delta["reported"]:
            self.usage["reported_calls"] += 1
            for key in USAGE_KEYS:
                self.usage[key] += int(delta[key])
        return dict(self.usage)

    def usage_snapshot(self) -> dict[str, int]:
        return dict(self.usage)

    def repair_incomplete_tail(self) -> list[str]:
        """Add error observations for tool calls cut off by a crash.

        Only the tail is repaired: an assistant message with tool_calls must
        be followed by one tool message per call before any later message.
        Normal loop shutdown (max steps, keyboard interrupt, errors) keeps the
        log well-formed; this handles an abrupt process exit between appends.
        """

        index = len(self.messages) - 1
        while index >= 0 and self.messages[index].get("role") == "tool":
            index -= 1
        if index < 0:
            return []
        assistant = self.messages[index]
        if assistant.get("role") != "assistant":
            return []
        calls = assistant.get("tool_calls")
        if not isinstance(calls, list):
            return []
        expected = [
            call.get("id")
            for call in calls
            if isinstance(call, dict) and isinstance(call.get("id"), str)
        ]
        answered = {
            message.get("tool_call_id")
            for message in self.messages[index + 1 :]
            if message.get("role") == "tool"
        }
        missing = [call_id for call_id in expected if call_id not in answered]
        for call_id in missing:
            self.append_message(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": compact_json(
                        {
                            "ok": False,
                            "error": "Tool call was interrupted before a result was recorded.",
                            "interrupted": True,
                        }
                    ),
                }
            )
        return missing


class SessionStore:
    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.directory = self.workspace_root / ".agentloom" / "sessions"

    def _path_for(self, session_id: str) -> Path:
        if not isinstance(session_id, str) or not SESSION_ID_RE.fullmatch(session_id):
            raise SessionError(
                f"invalid session id {session_id!r}; expected YYYYMMDD-HHMMSS-<8 hex chars>"
            )
        return self.directory / f"{session_id}.jsonl"

    def create(self, *, task: str = "", model: str | None = None) -> Session:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SessionError(f"cannot create session directory: {self.directory}") from exc
        path: Path | None = None
        session_id = ""
        for _ in range(10):
            session_id = new_session_id()
            path = self.directory / f"{session_id}.jsonl"
            if not path.exists():
                break
        else:  # pragma: no cover
            raise SessionError("could not allocate a unique session id")
        created_at = utc_now()
        header = {
            "type": "session",
            "version": SESSION_VERSION,
            "id": session_id,
            "created_at": created_at,
            "task": task[:200],
            "model": model,
        }
        try:
            with path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(compact_json(header) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise SessionError(f"cannot create session file: {path}") from exc
        return Session(
            store=self,
            session_id=session_id,
            path=path,
            created_at=created_at,
            task=task[:200],
            model=model,
        )

    def load(self, session_id: str) -> Session:
        path = self._path_for(session_id)
        if not path.is_file():
            raise SessionError(f"session not found in this workspace: {session_id}")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise SessionError(f"cannot read session file: {path}") from exc
        if not lines:
            raise SessionError(f"session file is empty: {path}")

        parsed: list[tuple[int, dict[str, Any]]] = []
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SessionError(f"invalid JSON in session file {path.name} at line {number}") from exc
            if not isinstance(event, dict):
                raise SessionError(f"session event is not an object at line {number}")
            parsed.append((number, event))
        if not parsed:
            raise SessionError(f"session file has no events: {path}")

        _, header = parsed[0]
        if header.get("type") != "session":
            raise SessionError(f"session file does not start with a session header: {path.name}")
        if header.get("version") != SESSION_VERSION:
            raise SessionError(
                f"unsupported session version {header.get('version')!r} in {path.name}"
            )
        if header.get("id") != session_id:
            raise SessionError(f"session id mismatch in {path.name}")

        messages: list[dict[str, Any]] = []
        todos: list[dict[str, str]] = []
        todo_note = ""
        usage = new_usage()
        for number, event in parsed[1:]:
            kind = event.get("type")
            if kind == "message":
                message = event.get("message")
                if not isinstance(message, dict) or message.get("role") not in {
                    "user",
                    "assistant",
                    "tool",
                }:
                    raise SessionError(f"invalid message event at line {number}")
                messages.append(message)
            elif kind == "todos":
                raw_todos = event.get("todos")
                if not isinstance(raw_todos, list):
                    raise SessionError(f"invalid todos event at line {number}")
                todos = []
                for item in raw_todos:
                    if (
                        not isinstance(item, dict)
                        or not isinstance(item.get("content"), str)
                        or not isinstance(item.get("status"), str)
                    ):
                        raise SessionError(f"invalid todo item at line {number}")
                    todos.append({"content": item["content"], "status": item["status"]})
                note = event.get("note", "")
                todo_note = note if isinstance(note, str) else ""
            elif kind == "usage":
                raw_usage = event.get("usage")
                delta = normalise_usage(raw_usage)
                usage["calls"] += 1
                if delta["reported"]:
                    usage["reported_calls"] += 1
                    for key in USAGE_KEYS:
                        usage[key] += int(delta[key])

        return Session(
            store=self,
            session_id=session_id,
            path=path,
            created_at=str(header.get("created_at", "")),
            task=str(header.get("task", "")),
            model=header.get("model") if isinstance(header.get("model"), str) else None,
            messages=messages,
            todos=todos,
            todo_note=todo_note,
            usage=usage,
        )

    def latest(self) -> Session:
        if not self.directory.is_dir():
            raise SessionError("no saved sessions in this workspace")
        candidates: list[Path] = []
        for path in self.directory.glob("*.jsonl"):
            if SESSION_ID_RE.fullmatch(path.stem) and path.is_file():
                candidates.append(path)
        if not candidates:
            raise SessionError("no saved sessions in this workspace")
        try:
            latest = max(candidates, key=lambda path: path.stat().st_mtime_ns)
        except OSError as exc:
            raise SessionError("cannot inspect saved sessions") from exc
        return self.load(latest.stem)

    def exists(self, session_id: str) -> bool:
        try:
            path = self._path_for(session_id)
        except SessionError:
            return False
        return path.is_file()
