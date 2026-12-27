"""Static, non-interactive permission policy for tool calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .errors import ConfigError

PERMISSION_MODES = ("safe", "auto")


@dataclass(frozen=True)
class PermissionDecision:
    allowed: bool
    reason: str


class PermissionPolicy:
    """Decide whether a tool may run.

    ``safe`` allows non-mutating tools and denies mutating tools unless the
    tool name is explicitly listed in ``allow``. ``auto`` allows every tool
    that is not in ``deny``. ``deny`` always wins. There is no interactive
    prompt: a denial is returned to the model as a tool error it can react to.
    """

    def __init__(
        self,
        mode: str = "safe",
        allow: Iterable[str] = (),
        deny: Iterable[str] = (),
    ) -> None:
        if mode not in PERMISSION_MODES:
            raise ConfigError(
                f"invalid permission mode {mode!r}; expected one of: {', '.join(PERMISSION_MODES)}"
            )
        self.mode = mode
        self.allow = tuple(dict.fromkeys(str(name) for name in allow))
        self.deny = tuple(dict.fromkeys(str(name) for name in deny))

    def validate_tool_names(self, available: Iterable[str]) -> None:
        known = set(available)
        unknown = sorted((set(self.allow) | set(self.deny)) - known)
        if unknown:
            raise ConfigError(
                "unknown tool name(s) in allow/deny policy: " + ", ".join(unknown)
            )

    def check(self, name: str, *, mutating: bool) -> PermissionDecision:
        if name in self.deny:
            return PermissionDecision(
                False, f"permission denied for tool '{name}': it is listed in the deny policy"
            )
        if self.mode == "auto":
            return PermissionDecision(True, "allowed by auto permission mode")
        if name in self.allow:
            return PermissionDecision(True, f"tool '{name}' is explicitly allowed")
        if mutating:
            return PermissionDecision(
                False,
                f"permission denied for tool '{name}': safe mode blocks mutating tools; "
                f"use --permission-mode auto or add --allow {name}",
            )
        return PermissionDecision(True, "allowed by safe mode (non-mutating tool)")
