"""Command-line entry point for AgentLoom."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from . import __version__
from .agent import Agent, RunResult
from .config import Config, load_config
from .errors import (
    AgentLoomError,
    ConfigError,
    ProviderError,
    SessionError,
    UsageError,
    WorkspaceError,
)
from .policy import PermissionPolicy
from .provider import OpenAICompatibleProvider
from .sessions import Session, SessionStore
from .tools import build_default_registry, load_plugins
from .util import compact_json, redact_secrets, shorten
from .workspace import Workspace

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_PROVIDER = 3
EXIT_MAX_STEPS = 4
EXIT_INTERRUPTED = 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentloom",
        description=(
            "AgentLoom - a small, inspectable, general-purpose local agent harness. "
            "Runs one task non-interactively against an OpenAI-compatible chat-completions provider."
        ),
        epilog=(
            "Examples:\n"
            "  agentloom --permission-mode auto \"Create hello.py, verify it, and summarize.\"\n"
            "  agentloom --config examples/config.deepseek.json --permission-mode auto --json \"Fix the failing test\"\n"
            "  agentloom --resume 20260101-120000-a1b2c3d4 \"Now add a regression test\"\n"
            "  agentloom --continue\n"
            "  echo \"List the TODO markers\" | agentloom -\n\n"
            "Exit codes: 0 final answer, 1 unexpected error, 2 usage/config/session error, "
            "3 provider error, 4 max steps reached, 130 interrupted.\n"
            "Prefer --api-key-env or AGENTLOOM_CONFIG over passing secrets on the command line."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        metavar="PROMPT",
        help="Task text. Use a single '-' to read the prompt from stdin.",
    )
    parser.add_argument("--config", metavar="PATH", help="Path to a JSON config file.")
    parser.add_argument("--profile", metavar="NAME", help="Profile to select from the config file.")
    parser.add_argument("--workspace", metavar="DIR", help="Workspace root (default: current directory).")
    parser.add_argument("--base-url", metavar="URL", help="OpenAI-compatible base URL (or full /chat/completions URL).")
    parser.add_argument("--model", metavar="MODEL", help="Model name.")
    parser.add_argument(
        "--api-key",
        metavar="KEY",
        help="Provider API key. Prefer --api-key-env or a config file: command lines can be logged.",
    )
    parser.add_argument(
        "--api-key-env",
        metavar="VAR",
        help="Environment variable holding the API key; pass an empty string to disable env lookup.",
    )
    parser.add_argument(
        "--permission-mode",
        choices=("safe", "auto"),
        help="safe (default): deny mutating tools unless allowed; auto: allow all non-denied tools.",
    )
    parser.add_argument(
        "--allow",
        action="append",
        metavar="TOOL[,TOOL...]",
        help="Allow a mutating tool in safe mode; repeatable and comma-separated values accepted.",
    )
    parser.add_argument(
        "--deny",
        action="append",
        metavar="TOOL[,TOOL...]",
        help="Deny a tool even in auto mode; repeatable and comma-separated values accepted.",
    )
    parser.add_argument(
        "--tool-mode",
        choices=("native", "auto", "json"),
        help="native tools/tool_calls (default), opportunistic strict JSON fallback, or text-only JSON protocol.",
    )
    parser.add_argument("--max-steps", type=int, metavar="N", help="Maximum model calls for this run.")
    parser.add_argument(
        "--max-output", type=int, metavar="CHARS", help="Maximum characters kept from one tool observation."
    )
    parser.add_argument(
        "--max-context", type=int, metavar="CHARS", help="Approximate character budget for one model request."
    )
    parser.add_argument(
        "--plugin-dir",
        action="append",
        metavar="PATH",
        help="Directory of *.py tool plugins (or one .py file); repeatable.",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", metavar="SESSION_ID", help="Resume a specific saved session.")
    resume_group.add_argument(
        "--continue",
        dest="continue_session",
        action="store_true",
        help="Resume the most recently modified saved session in this workspace.",
    )
    parser.add_argument("--json", dest="json_output", action="store_true", help="Emit one JSON result object on stdout.")
    parser.add_argument("--version", action="version", version=f"AgentLoom {__version__}")
    return parser


def _read_prompt(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    if tokens == ["-"]:
        return sys.stdin.read()
    return " ".join(tokens)


def _format_usage(usage: dict[str, int]) -> str:
    calls = int(usage.get("calls", 0))
    reported = int(usage.get("reported_calls", 0))
    if reported:
        return (
            f"prompt_tokens={usage.get('prompt_tokens', 0)} "
            f"completion_tokens={usage.get('completion_tokens', 0)} "
            f"total_tokens={usage.get('total_tokens', 0)} "
            f"(model_calls={calls}, reported_by_provider={reported})"
        )
    return f"model_calls={calls}; provider did not report token usage"


def _success_payload(result: RunResult) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": result.status == "completed",
        "status": result.status,
        "session_id": result.session_id,
        "final": result.final,
        "steps": result.steps,
        "usage": result.usage,
        "tool_calls": result.trace,
    }
    if result.status == "max_steps":
        payload["error"] = {
            "type": "MaxStepsReached",
            "message": (
                f"maximum steps ({result.steps}) reached without a final answer; "
                f"continue with --resume {result.session_id} or raise --max-steps"
            ),
        }
    return payload


def _error_payload(exc: BaseException, session: Session | None, message: str) -> dict[str, Any]:
    return {
        "ok": False,
        "status": "error",
        "session_id": session.id if session is not None else None,
        "error": {"type": type(exc).__name__, "message": message},
        "usage": session.usage_snapshot() if session is not None else None,
    }


def _exit_code_for(exc: BaseException) -> int:
    if isinstance(exc, (ConfigError, UsageError, SessionError, WorkspaceError)):
        return EXIT_USAGE
    if isinstance(exc, ProviderError):
        return EXIT_PROVIDER
    return EXIT_INTERNAL


def _preview_value(value: Any, limit: int = 70) -> str:
    if isinstance(value, str):
        return repr(shorten(value, limit))
    try:
        return shorten(compact_json(value), limit)
    except (TypeError, ValueError):
        return shorten(str(value), limit)


def _progress_callback(event: str, data: dict[str, Any]) -> None:
    if event == "tool":
        step = data["step"]
        name = data["tool"]
        arguments = data.get("arguments")
        if isinstance(arguments, dict):
            pieces = []
            for key, value in list(arguments.items())[:3]:
                pieces.append(f"{key}={_preview_value(value)}")
            if len(arguments) > 3:
                pieces.append("...")
            rendered = "(" + ", ".join(pieces) + ")" if pieces else "()"
        elif data.get("argument_error"):
            rendered = "(invalid arguments)"
        else:
            rendered = ""
        if data.get("denied"):
            status = "DENIED"
        elif data.get("ok"):
            status = "ok" + (" [truncated]" if data.get("truncated") else "")
        else:
            status = "error"
        line = f"[step {step}] {name}{rendered} -> {status}"
        if data.get("error") and not data.get("ok"):
            line += f": {shorten(str(data['error']), 180)}"
        print(line, file=sys.stderr, flush=True)
    elif event == "compaction":
        if data.get("clipped_newest_unit"):
            note = f"kept the newest unit, clipped for the request; omitted {data.get('omitted_units', 0)} older unit(s)"
        else:
            note = f"omitted {data.get('omitted_units', 0)} older unit(s), kept {data.get('kept_units', 0)}"
        print(
            f"[context] max_context_chars reached: {note}; full transcript remains in the session",
            file=sys.stderr,
            flush=True,
        )


def _write_stdout(text: str) -> None:
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")
    sys.stdout.flush()


def _run(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    json_mode = bool(args.json_output)
    session: Session | None = None
    known_secrets: list[str] = []
    config: Config | None = None

    try:
        workspace = Workspace(args.workspace or os.getcwd())
        prompt = _read_prompt(args.prompt or [])

        overrides: dict[str, Any] = {}
        for attribute, key in (
            ("base_url", "base_url"),
            ("model", "model"),
            ("api_key", "api_key"),
            ("api_key_env", "api_key_env"),
            ("permission_mode", "permission_mode"),
            ("tool_mode", "tool_mode"),
            ("max_steps", "max_steps"),
            ("max_output", "max_output_chars"),
            ("max_context", "max_context_chars"),
        ):
            value = getattr(args, attribute)
            if value is not None:
                overrides[key] = value

        loaded = load_config(
            workspace=workspace.root,
            config_path=args.config,
            profile=args.profile,
            env=os.environ,
            overrides=overrides,
            allow_extra=args.allow or [],
            deny_extra=args.deny or [],
            plugin_dirs_extra=args.plugin_dir or [],
        )
        config = loaded.config
        if config.api_key:
            known_secrets.append(config.api_key)

        registry = build_default_registry()
        load_plugins(config.plugin_dirs, registry)
        policy = PermissionPolicy(config.permission_mode, config.allow, config.deny)
        policy.validate_tool_names(registry.names())

        provider = OpenAICompatibleProvider(
            base_url=config.base_url,
            model=config.model,
            api_key=config.api_key,
            timeout=config.request_timeout,
            max_retries=config.max_retries,
            temperature=config.temperature,
        )
        store = SessionStore(workspace.root)

        if args.resume:
            session = store.load(args.resume)
        elif args.continue_session:
            session = store.latest()
        else:
            if prompt is None or not prompt.strip():
                raise UsageError(
                    "a prompt is required for a new session; pass task text, '-' to read stdin, "
                    "or use --resume/--continue"
                )
            session = store.create(task=prompt, model=config.model)

        if prompt is not None and not prompt.strip():
            raise UsageError("prompt must not be blank")

        agent = Agent(
            provider=provider,
            registry=registry,
            policy=policy,
            session=session,
            workspace=workspace,
            config=config,
            on_event=None if json_mode else _progress_callback,
        )
        result = agent.run(prompt)

        if json_mode:
            _write_stdout(json.dumps(_success_payload(result), ensure_ascii=False, indent=2))
        elif result.status == "completed":
            _write_stdout(result.final or "")
            print(f"[usage] {_format_usage(result.usage)}", file=sys.stderr, flush=True)
        else:
            message = (
                f"maximum steps ({result.steps}) reached without a final answer; "
                f"continue with --resume {result.session_id} or raise --max-steps"
            )
            print(f"agentloom: error: {message}", file=sys.stderr, flush=True)
            print(f"[usage] {_format_usage(result.usage)}", file=sys.stderr, flush=True)
        return EXIT_OK if result.status == "completed" else EXIT_MAX_STEPS

    except AgentLoomError as exc:
        message = redact_secrets(str(exc), known_secrets)
        if json_mode:
            _write_stdout(json.dumps(_error_payload(exc, session, message), ensure_ascii=False, indent=2))
        print(f"agentloom: error: {message}", file=sys.stderr, flush=True)
        return _exit_code_for(exc)
    except KeyboardInterrupt:
        message = "interrupted by user"
        if json_mode:
            _write_stdout(
                json.dumps(_error_payload(KeyboardInterrupt(), session, message), ensure_ascii=False, indent=2)
            )
        print(f"agentloom: error: {message}", file=sys.stderr, flush=True)
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        return EXIT_OK
    except Exception as exc:
        message = redact_secrets(f"{type(exc).__name__}: {exc}", known_secrets)
        if json_mode:
            _write_stdout(json.dumps(_error_payload(exc, session, message), ensure_ascii=False, indent=2))
        print(f"agentloom: unexpected error: {message}", file=sys.stderr, flush=True)
        return EXIT_INTERNAL


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _run(argv)
    except BrokenPipeError:
        return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
