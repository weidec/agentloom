"""Shell command execution with a workspace cwd, timeout, and output bounds."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from typing import Any

from ..errors import ToolError
from .base import Tool, ToolContext, ToolResult


def _windows_descendant_pids(root_pid: int) -> list[int]:
    """Return descendant PIDs using a Toolhelp process snapshot."""

    import ctypes
    from ctypes import wintypes

    class ProcessEntry32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    invalid_handle = ctypes.c_void_p(-1).value
    if snapshot == invalid_handle:
        raise OSError(ctypes.get_last_error(), "CreateToolhelp32Snapshot failed")
    parent_by_pid: dict[int, int] = {}
    try:
        entry = ProcessEntry32W()
        entry.dwSize = ctypes.sizeof(ProcessEntry32W)
        ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while ok:
            parent_by_pid[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(snapshot)

    children: dict[int, list[int]] = {}
    for pid, parent_pid in parent_by_pid.items():
        children.setdefault(parent_pid, []).append(pid)
    descendants: list[int] = []
    queue = [root_pid]
    while queue:
        current = queue.pop(0)
        for child in children.get(current, []):
            descendants.append(child)
            queue.append(child)
    return descendants


def _terminate_pid(pid: int) -> None:
    try:
        # On Windows os.kill with any signal other than CTRL_* calls
        # TerminateProcess. On POSIX this branch is only used for trees.
        os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _terminate_process_tree(process: subprocess.Popen[bytes]) -> None:
    """Best-effort termination of the shell and its children."""

    if os.name == "nt":
        own_pid = os.getpid()
        try:
            descendants = _windows_descendant_pids(process.pid)
        except Exception:
            descendants = []
        for pid in reversed(descendants):
            if pid != own_pid:
                _terminate_pid(pid)
        if process.poll() is None:
            _terminate_pid(process.pid)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            # Last-resort fallback for hosts where Toolhelp is unavailable.
            try:
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                    check=False,
                    startupinfo=startupinfo,
                )
            except (OSError, subprocess.SubprocessError):
                pass
    else:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def _read_spool(handle: Any, byte_cap: int) -> tuple[str, bool]:
    handle.seek(0)
    raw = handle.read(byte_cap + 1)
    truncated = len(raw) > byte_cap
    raw = raw[:byte_cap]
    return raw.decode("utf-8", errors="replace"), truncated


def run_shell(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    command = args["command"]
    if not command.strip():
        raise ToolError("command must not be blank")
    config = ctx.config
    raw_cwd = args.get("cwd", ".")
    cwd = ctx.workspace.resolve(raw_cwd, allow_root=True)
    if not cwd.exists():
        raise ToolError(f"working directory does not exist: '{raw_cwd}'")
    if not cwd.is_dir():
        raise ToolError(f"working directory is not a directory: '{raw_cwd}'")

    timeout = float(args.get("timeout_seconds", config.shell_timeout))
    if timeout > config.max_shell_timeout:
        raise ToolError(
            f"timeout_seconds={timeout:g} is above max_shell_timeout={config.max_shell_timeout:g}"
        )

    # Do not hand the provider key (or env vars holding the same value) to
    # model-chosen commands. This is targeted hygiene, not environment isolation.
    env = os.environ.copy()
    for name in ctx.secret_env_names:
        env.pop(name, None)
    for name, value in list(env.items()):
        if value and any(secret and value == secret for secret in ctx.secrets):
            env.pop(name, None)

    popen_kwargs: dict[str, Any] = {}
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    stream_byte_cap = max(1024, config.max_output_chars // 2)
    with tempfile.TemporaryFile() as stdout_spool, tempfile.TemporaryFile() as stderr_spool:
        try:
            process = subprocess.Popen(
                command,
                shell=True,
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=stdout_spool,
                stderr=stderr_spool,
                env=env,
                **popen_kwargs,
            )
        except OSError as exc:
            raise ToolError(f"could not start shell command: {exc}") from exc

        started = time.monotonic()
        timed_out = False
        try:
            returncode: int | None = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _terminate_process_tree(process)
            returncode = process.poll()
        duration_ms = int((time.monotonic() - started) * 1000)

        stdout, stdout_truncated = _read_spool(stdout_spool, stream_byte_cap)
        stderr, stderr_truncated = _read_spool(stderr_spool, stream_byte_cap)

    is_error = timed_out or returncode != 0
    error: str | None = None
    if timed_out:
        error = f"command timed out after {timeout:g}s"
    elif returncode != 0:
        error = f"command exited with code {returncode}"

    payload = {
        "ok": not is_error,
        "exit_code": None if timed_out else returncode,
        "timed_out": timed_out,
        "duration_ms": duration_ms,
        "cwd": ctx.workspace.relative(cwd),
        "stdout": stdout,
        "stderr": stderr,
        "stdout_truncated": stdout_truncated,
        "stderr_truncated": stderr_truncated,
    }
    return ToolResult(
        json.dumps(payload, ensure_ascii=False, indent=2),
        is_error=is_error,
        error=error,
    )


def _shell_tools() -> list[Tool]:
    return [
        Tool(
            name="run_shell",
            description=(
                "Run a shell command (cmd.exe on Windows, /bin/sh on POSIX) non-interactively. "
                "cwd must resolve inside the workspace; stdin is closed and a timeout is enforced. "
                "Returns JSON with exit_code, timed_out, duration_ms, stdout and stderr. "
                "The working-directory guard is NOT an OS sandbox: commands can still access "
                "host paths under your user account, so use safe mode for untrusted tasks."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "minLength": 1, "description": "Shell command line to execute."},
                    "cwd": {
                        "type": "string",
                        "default": ".",
                        "description": "Workspace-relative working directory; must exist.",
                    },
                    "timeout_seconds": {
                        "type": "number",
                        "minimum": 0.1,
                        "description": "Optional timeout; defaults to config shell_timeout and is capped by max_shell_timeout.",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
            handler=run_shell,
            mutating=True,
            tags=("shell", "write"),
        )
    ]
