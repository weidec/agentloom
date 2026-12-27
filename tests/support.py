"""Shared test helpers: a local mock chat-completions server and fixtures."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable

from agentloom.agent import Agent
from agentloom.config import Config
from agentloom.policy import PermissionPolicy
from agentloom.provider import AssistantTurn, ToolCall
from agentloom.sessions import Session, SessionStore
from agentloom.tools import ToolContext, build_default_registry
from agentloom.util import compact_json
from agentloom.workspace import Workspace

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
MOCK_KEY = "sk-test-only-not-a-real-secret-0123456789"


def usage(prompt: int = 11, completion: int = 7) -> dict[str, int]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def make_tool_call(
    call_id: str,
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    argument_error: str | None = None,
    raw_arguments: str | None = None,
) -> ToolCall:
    args = {} if arguments is None else arguments
    raw = raw_arguments if raw_arguments is not None else compact_json(args)
    return ToolCall(
        id=call_id,
        name=name,
        arguments=None if argument_error else args,
        raw_arguments=raw,
        argument_error=argument_error,
    )


def tool_turn(
    *calls: ToolCall,
    content: str | None = None,
    usage_data: dict[str, int] | None = None,
    finish_reason: str | None = "tool_calls",
) -> AssistantTurn:
    return AssistantTurn(
        content=content,
        tool_calls=list(calls),
        usage=usage() if usage_data is None else usage_data,
        finish_reason=finish_reason,
    )


def text_turn(
    content: str,
    *,
    usage_data: dict[str, int] | None = None,
    finish_reason: str | None = "stop",
) -> AssistantTurn:
    return AssistantTurn(
        content=content,
        tool_calls=[],
        usage=usage() if usage_data is None else usage_data,
        finish_reason=finish_reason,
    )


class ScriptedProvider:
    """In-process provider double that records every request."""

    def __init__(self, turns: Iterable[AssistantTurn | BaseException | Callable[..., AssistantTurn]]) -> None:
        self.turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, Any]], tools: Any = None) -> AssistantTurn:
        import copy

        self.calls.append({"messages": copy.deepcopy(messages), "tools": copy.deepcopy(tools)})
        if not self.turns:
            raise AssertionError("mock provider ran out of scripted turns")
        turn = self.turns.pop(0)
        if isinstance(turn, BaseException):
            raise turn
        if callable(turn):
            turn = turn(messages, tools)
        return turn


def make_runtime(
    workspace_dir: Path,
    turns: Iterable[AssistantTurn | BaseException | Callable[..., AssistantTurn]] | None = None,
    *,
    config: Config | None = None,
    task: str = "test task",
) -> tuple[Agent, ScriptedProvider, Session, Workspace, Config]:
    workspace = Workspace(workspace_dir)
    settings = config or Config(permission_mode="auto")
    session = SessionStore(workspace.root).create(task=task, model=settings.model)
    registry = build_default_registry()
    policy = PermissionPolicy(settings.permission_mode, settings.allow, settings.deny)
    policy.validate_tool_names(registry.names())
    provider = ScriptedProvider(turns or [])
    agent = Agent(
        provider=provider,  # type: ignore[arg-type]
        registry=registry,
        policy=policy,
        session=session,
        workspace=workspace,
        config=settings,
    )
    return agent, provider, session, workspace, settings


def make_tool_context(
    workspace_dir: Path,
    *,
    config: Config | None = None,
    session: Session | None = None,
) -> tuple[ToolContext, Workspace, Session, Config]:
    workspace = Workspace(workspace_dir)
    settings = config or Config(permission_mode="auto")
    sess = session or SessionStore(workspace.root).create(task="tool test", model=settings.model)
    ctx = ToolContext(workspace=workspace, session=sess, config=settings)
    return ctx, workspace, sess, settings


def replace_config(config: Config | None = None, **changes: Any) -> Config:
    return replace(config or Config(permission_mode="auto"), **changes)


class MockOpenAIServer:
    """Local HTTP server returning a scripted list of chat-completions replies."""

    def __init__(self, responses: Iterable[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw_body = self.rfile.read(length)
                try:
                    parsed_body: Any = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    parsed_body = raw_body
                record = {
                    "method": "POST",
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "body": parsed_body,
                    "raw_body": raw_body,
                }
                with outer._lock:
                    outer.requests.append(record)
                    if not outer.responses:
                        item: Any = (500, {"error": {"message": "mock server script exhausted"}}, {})
                    else:
                        item = outer.responses.pop(0)
                if callable(item):
                    item = item(record)
                status = 200
                headers: dict[str, str] = {}
                body = item
                if isinstance(item, tuple) and len(item) == 3:
                    status, body, headers = item
                if isinstance(body, (dict, list)):
                    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
                    headers = {"Content-Type": "application/json", **headers}
                elif isinstance(body, str):
                    payload = body.encode("utf-8")
                    headers = {"Content-Type": "application/json", **headers}
                else:
                    payload = body
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True  # type: ignore[attr-defined]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> "MockOpenAIServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def chat_reply(
    *,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    usage_data: dict[str, int] | None = None,
    finish_reason: str = "stop",
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": "mock-model",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage_data if usage_data is not None else usage(),
    }


def native_call(call_id: str, name: str, arguments: dict[str, Any] | str | None = None) -> dict[str, Any]:
    raw = arguments if isinstance(arguments, str) else compact_json(arguments or {})
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": raw},
    }


def cli_environment(home: Path) -> dict[str, str]:
    """A clean environment for subprocess CLI tests (no host secrets/config)."""

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("AGENTLOOM_")
        and key not in {"OPENAI_API_KEY", "DEEPSEEK_API_KEY", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}
    }
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_cli(
    args: list[str],
    *,
    home: Path,
    input_text: str | None = None,
    timeout: float = 120.0,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    environment = cli_environment(home)
    if extra_env:
        environment.update(extra_env)
    return subprocess.run(
        [PYTHON, "-m", "agentloom", *args],
        cwd=str(REPO_ROOT),
        env=environment,
        input=input_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
    )
