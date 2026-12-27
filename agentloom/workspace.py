"""Workspace boundary checks shared by the built-in file tools."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath

from .errors import ToolError, WorkspaceError


class Workspace:
    """A resolved workspace root and safe relative-path resolution.

    ``resolve`` follows symlinks before checking containment, so a symlink
    inside the workspace cannot be used to read or write a target outside it.
    """

    def __init__(self, path: str | Path) -> None:
        candidate = Path(path).expanduser()
        try:
            resolved = candidate.resolve()
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError(f"cannot resolve workspace path: {candidate}") from exc
        if not resolved.exists():
            raise WorkspaceError(f"workspace does not exist: {candidate}")
        if not resolved.is_dir():
            raise WorkspaceError(f"workspace is not a directory: {candidate}")
        self.root = resolved

    @property
    def sessions_dir(self) -> Path:
        return self.root / ".agentloom" / "sessions"

    def resolve(
        self,
        raw_path: str,
        *,
        allow_root: bool = False,
        allow_internal: bool = False,
    ) -> Path:
        """Resolve a user/model supplied relative path inside the workspace.

        Rejects absolute paths, drive-qualified paths, NUL bytes, traversal
        through ``..``, symlink escapes, and (unless explicitly allowed) the
        reserved ``.agentloom`` harness-state directory.
        """

        if not isinstance(raw_path, str):
            raise ToolError("path must be a string")
        if not raw_path.strip():
            raise ToolError("path must not be empty")
        if "\x00" in raw_path:
            raise ToolError("path must not contain NUL bytes")

        posix = PurePosixPath(raw_path)
        windows = PureWindowsPath(raw_path)
        if (
            raw_path.startswith(("/", "\\"))
            or posix.is_absolute()
            or windows.is_absolute()
            or bool(windows.drive)
        ):
            raise ToolError(
                f"path '{raw_path}' is absolute or drive-qualified; use a path relative to the workspace"
            )

        try:
            candidate = (self.root / raw_path).resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise ToolError(f"cannot resolve path '{raw_path}'") from exc

        if candidate != self.root and not candidate.is_relative_to(self.root):
            raise ToolError(
                f"path '{raw_path}' escapes the workspace; path traversal is not allowed"
            )
        relative = candidate.relative_to(self.root)
        if relative.parts and relative.parts[0].casefold() == ".agentloom" and not allow_internal:
            raise ToolError(
                f"path '{raw_path}' is inside the reserved .agentloom harness-state directory"
            )
        if candidate == self.root and not allow_root:
            raise ToolError(
                f"path '{raw_path}' resolves to the workspace root; a file or subdirectory is required"
            )
        return candidate

    def contains_real_path(self, path: Path) -> bool:
        """Return True when ``path`` resolves inside the workspace root."""

        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            return False
        return resolved == self.root or resolved.is_relative_to(self.root)

    def relative(self, path: Path) -> str:
        """Return a stable, POSIX-style workspace-relative display path."""

        try:
            rel = path.resolve().relative_to(self.root)
        except (OSError, RuntimeError, ValueError):
            rel = path
        text = rel.as_posix()
        return text if text else "."
