"""Workspace-confined file listing, reading, writing, editing, and search."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterator

from ..errors import ToolError
from .base import Tool, ToolContext, ToolResult

ALWAYS_SKIP_SEARCH_DIRS = {
    ".git",
    ".agentloom",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _existing_file(ctx: ToolContext, raw_path: str) -> Path:
    path = ctx.workspace.resolve(raw_path)
    if not path.exists():
        raise ToolError(f"file does not exist: '{raw_path}'")
    if not path.is_file():
        raise ToolError(f"path is not a regular file: '{raw_path}'")
    return path


def _write_atomic(path: Path, content: str) -> None:
    """Write UTF-8 text through a same-directory temporary file."""

    parent = path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(f"cannot create parent directory for '{path.name}': {exc}") from exc
    if path.exists() and path.is_dir():
        raise ToolError(f"cannot write '{path.name}': it is a directory")

    tmp_name: str | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".agentloom-write-", dir=str(parent))
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            try:
                shutil.copymode(path, tmp_name)
            except OSError:
                pass
        elif os.name != "nt":
            os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
        tmp_name = None
    except OSError as exc:
        raise ToolError(f"cannot write file: {exc}") from exc
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def list_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    raw_path = args.get("path", ".")
    base = ctx.workspace.resolve(raw_path, allow_root=True)
    if not base.exists():
        raise ToolError(f"directory does not exist: '{raw_path}'")
    if not base.is_dir():
        raise ToolError(f"not a directory: '{raw_path}'")

    depth = args.get("depth", 2)
    include_hidden = bool(args.get("include_hidden", False))
    max_entries = args.get("max_entries", 500)
    entries: list[str] = []
    truncated = False

    def walk(directory: Path, relative_dir: str, level: int) -> None:
        nonlocal truncated
        if truncated:
            return
        try:
            children = sorted(
                os.scandir(directory), key=lambda entry: entry.name.casefold()
            )
        except OSError as exc:
            if level == 1:
                raise ToolError(f"cannot list directory '{relative_dir or raw_path}': {exc}") from exc
            return
        for entry in children:
            if len(entries) >= max_entries:
                truncated = True
                return
            name = entry.name
            if name.casefold() == ".agentloom":
                continue
            if not include_hidden and name.startswith("."):
                continue
            entry_path = Path(entry.path)
            relative = f"{relative_dir}{name}"
            try:
                is_symlink = entry.is_symlink()
                if is_symlink and not ctx.workspace.contains_real_path(entry_path):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    entries.append(relative + "/")
                    if level < depth:
                        walk(entry_path, relative + "/", level + 1)
                elif entry.is_file(follow_symlinks=True):
                    entries.append(relative)
            except OSError:
                continue

    walk(base, "", 1)
    display = ctx.workspace.relative(base)
    return ToolResult(
        _json(
            {
                "path": display,
                "entries": entries,
                "count": len(entries),
                "truncated": truncated,
            }
        )
    )


def read_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    raw_path = args["path"]
    path = _existing_file(ctx, raw_path)
    limit = ctx.config.max_read_bytes
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ToolError(f"cannot stat file '{raw_path}': {exc}") from exc
    if size > limit:
        raise ToolError(
            f"file '{raw_path}' is {size} bytes, above max_read_bytes={limit}; "
            "read a smaller file, use search_files, or raise the config limit"
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ToolError(f"cannot read file '{raw_path}': {exc}") from exc
    if b"\x00" in data[:8192]:
        raise ToolError(f"file '{raw_path}' appears to be binary; read_file handles UTF-8 text only")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"file '{raw_path}' is not valid UTF-8 text") from exc

    lines = text.splitlines()
    total = len(lines)
    start = args.get("start_line", 1)
    max_lines = args.get("max_lines", 200)
    if total == 0:
        payload = {
            "path": raw_path,
            "start_line": start,
            "end_line": None,
            "total_lines": 0,
            "has_more": False,
            "content": "",
        }
        return ToolResult(_json(payload))

    if start > total:
        payload = {
            "path": raw_path,
            "start_line": start,
            "end_line": None,
            "total_lines": total,
            "has_more": False,
            "content": "",
        }
        return ToolResult(_json(payload))

    end = min(total, start + max_lines - 1)
    numbered = [f"{number:>6}\t{lines[number - 1]}" for number in range(start, end + 1)]
    payload = {
        "path": raw_path,
        "start_line": start,
        "end_line": end,
        "total_lines": total,
        "has_more": end < total,
        "content": "\n".join(numbered),
    }
    return ToolResult(_json(payload))


def write_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    raw_path = args["path"]
    content = args["content"]
    path = ctx.workspace.resolve(raw_path)
    if len(content) > ctx.config.max_write_chars:
        raise ToolError(
            f"content is {len(content)} characters, above max_write_chars={ctx.config.max_write_chars}"
        )
    if path.exists() and path.is_dir():
        raise ToolError(f"cannot write '{raw_path}': it is a directory")
    existed = path.exists()
    _write_atomic(path, content)
    encoded = len(content.encode("utf-8"))
    return ToolResult(
        _json(
            {
                "ok": True,
                "path": raw_path,
                "bytes_written": encoded,
                "characters": len(content),
                "overwritten": existed,
                "created_dirs": True,
            }
        )
    )


def edit_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    raw_path = args["path"]
    old_string = args["old_string"]
    new_string = args["new_string"]
    replace_all = bool(args.get("replace_all", False))
    if old_string == "":
        raise ToolError("old_string must not be empty")
    path = _existing_file(ctx, raw_path)
    limit = ctx.config.max_read_bytes
    try:
        size = path.stat().st_size
        if size > limit:
            raise ToolError(
                f"file '{raw_path}' is {size} bytes, above max_read_bytes={limit}; cannot edit safely"
            )
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"file '{raw_path}' is not valid UTF-8 text") from exc
    except OSError as exc:
        raise ToolError(f"cannot read file '{raw_path}': {exc}") from exc

    occurrences = text.count(old_string)
    if occurrences == 0:
        raise ToolError(f"old_string was not found in '{raw_path}'")
    if occurrences > 1 and not replace_all:
        raise ToolError(
            f"old_string occurs {occurrences} times in '{raw_path}'; add surrounding context "
            "or pass replace_all=true"
        )
    updated = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
    if len(updated) > ctx.config.max_write_chars:
        raise ToolError(
            f"edited file would be {len(updated)} characters, above "
            f"max_write_chars={ctx.config.max_write_chars}"
        )
    _write_atomic(path, updated)
    return ToolResult(
        _json(
            {
                "ok": True,
                "path": raw_path,
                "replacements": occurrences if replace_all else 1,
                "characters": len(updated),
                "bytes_written": len(updated.encode("utf-8")),
            }
        )
    )


def _glob_matches(pattern: str, relative: str, name: str) -> bool:
    if "/" in pattern or "\\" in pattern:
        return fnmatch.fnmatchcase(relative, pattern)
    return fnmatch.fnmatchcase(name, pattern)


def search_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    raw_path = args.get("path", ".")
    pattern = args["pattern"]
    glob_pattern = args.get("include_glob")
    include_hidden = bool(args.get("include_hidden", False))
    max_results = args.get("max_results", 100)
    try:
        regex = re.compile(pattern, 0 if args.get("case_sensitive", True) else re.IGNORECASE)
    except re.error as exc:
        raise ToolError(f"invalid regular expression: {exc}") from exc

    base = ctx.workspace.resolve(raw_path, allow_root=True)
    if not base.exists():
        raise ToolError(f"search path does not exist: '{raw_path}'")

    matches: list[dict[str, Any]] = []
    truncated = False
    skipped_large = 0
    skipped_unreadable = 0

    if base.is_file():
        candidates: Iterator[Path] = iter([base])
    elif base.is_dir():
        def walk() -> Iterator[Path]:
            for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
                kept: list[str] = []
                for name in sorted(dirnames):
                    if name.casefold() in ALWAYS_SKIP_SEARCH_DIRS:
                        continue
                    if name.startswith(".") and not include_hidden:
                        continue
                    kept.append(name)
                dirnames[:] = kept
                for filename in sorted(filenames):
                    if filename.startswith(".") and not include_hidden:
                        continue
                    yield Path(dirpath) / filename

        candidates = walk()
    else:
        raise ToolError(f"search path is not a file or directory: '{raw_path}'")

    for candidate in candidates:
        if len(matches) >= max_results:
            truncated = True
            break
        try:
            real = candidate.resolve()
        except (OSError, RuntimeError):
            continue
        if not ctx.workspace.contains_real_path(real):
            continue
        try:
            rel_parts = real.relative_to(ctx.workspace.root).parts
        except ValueError:
            continue
        if rel_parts and rel_parts[0].casefold() == ".agentloom":
            continue
        if not real.is_file():
            continue
        relative = real.relative_to(ctx.workspace.root).as_posix()
        if glob_pattern and not _glob_matches(glob_pattern, relative, candidate.name):
            continue
        try:
            if real.stat().st_size > ctx.config.max_read_bytes:
                skipped_large += 1
                continue
            data = real.read_bytes()
        except OSError:
            skipped_unreadable += 1
            continue
        if b"\x00" in data[:8192]:
            continue
        text = data.decode("utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                if len(matches) >= max_results:
                    truncated = True
                    break
                preview = line[:500] + ("..." if len(line) > 500 else "")
                matches.append({"file": relative, "line": line_number, "text": preview})
        if truncated:
            break

    return ToolResult(
        _json(
            {
                "pattern": pattern,
                "path": raw_path,
                "matches": matches,
                "match_count": len(matches),
                "truncated": truncated,
                "skipped_large_files": skipped_large,
                "skipped_unreadable_files": skipped_unreadable,
            }
        )
    )


def _file_tools() -> list[Tool]:
    return [
        Tool(
            name="list_files",
            description=(
                "List files and directories inside the workspace. Paths are relative to the workspace "
                "root; directories end with '/'. The reserved .agentloom directory is always hidden. "
                "Use depth and include_hidden to widen the view."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": ".", "description": "Workspace-relative directory."},
                    "depth": {"type": "integer", "minimum": 1, "maximum": 8, "default": 2},
                    "include_hidden": {"type": "boolean", "default": False},
                    "max_entries": {"type": "integer", "minimum": 1, "maximum": 5000, "default": 500},
                },
                "additionalProperties": False,
            },
            handler=list_files,
            mutating=False,
            tags=("files", "read"),
        ),
        Tool(
            name="read_file",
            description=(
                "Read UTF-8 text from a workspace file with line numbers. Use start_line and max_lines "
                "to page through larger files; the result reports total_lines and has_more. "
                "Files above max_read_bytes and binary files are rejected; paths outside the workspace are blocked."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "start_line": {"type": "integer", "minimum": 1, "default": 1},
                    "max_lines": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 200},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=read_file,
            mutating=False,
            tags=("files", "read"),
        ),
        Tool(
            name="write_file",
            description=(
                "Create or replace an entire UTF-8 text file in the workspace, creating parent directories "
                "as needed. The write is atomic. Prefer edit_file for small changes to existing files. "
                "Path traversal and the reserved .agentloom directory are blocked."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "content": {"type": "string", "description": "Complete new file contents."},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=write_file,
            mutating=True,
            tags=("files", "write"),
        ),
        Tool(
            name="edit_file",
            description=(
                "Replace an exact literal substring in a workspace text file. old_string must match "
                "exactly once unless replace_all is true. Include enough surrounding context to make the "
                "match unique. Fails if old_string is missing, ambiguous, or empty."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Workspace-relative file path."},
                    "old_string": {"type": "string", "minLength": 1, "description": "Exact text to replace."},
                    "new_string": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "default": False},
                },
                "required": ["path", "old_string", "new_string"],
                "additionalProperties": False,
            },
            handler=edit_file,
            mutating=True,
            tags=("files", "write"),
        ),
        Tool(
            name="search_files",
            description=(
                "Search workspace text files line by line with a Python regular expression. "
                "Optionally filter with an include_glob such as '*.py' or 'src/**/*.py'. "
                "Always skips .git, .agentloom, __pycache__, node_modules, and virtualenv dirs; "
                "hidden files/dirs are skipped unless include_hidden is true. Files above "
                "max_read_bytes are skipped and counted."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "minLength": 1, "description": "Python regular expression."},
                    "path": {"type": "string", "default": ".", "description": "Workspace-relative file or directory."},
                    "include_glob": {"type": "string", "description": "Optional glob filter on file name or relative path."},
                    "case_sensitive": {"type": "boolean", "default": True},
                    "include_hidden": {"type": "boolean", "default": False},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
            handler=search_files,
            mutating=False,
            tags=("files", "read"),
        ),
    ]
