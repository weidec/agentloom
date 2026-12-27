"""Tool primitives, schema validation, and the execution registry."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from ..policy import PermissionPolicy
from ..util import clip_text, compact_json, redact_secrets

if TYPE_CHECKING:  # pragma: no cover
    from ..config import Config
    from ..sessions import Session
    from ..workspace import Workspace

TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass
class ToolResult:
    """What a tool handler returns."""

    content: str
    is_error: bool = False
    terminal: bool = False
    error: str | None = None


@dataclass
class ToolOutcome:
    """The fully processed observation for one tool call."""

    content: str
    is_error: bool = False
    denied: bool = False
    terminal: bool = False
    truncated: bool = False
    error: str | None = None


@dataclass
class ToolContext:
    workspace: "Workspace"
    session: "Session"
    config: "Config"
    secrets: tuple[str, ...] = ()
    secret_env_names: tuple[str, ...] = ()


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], ToolResult]
    mutating: bool = True
    tags: tuple[str, ...] = field(default_factory=tuple)


class SchemaValidationError(ValueError):
    pass


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def validate_arguments(schema: dict[str, Any], value: Any, path: str = "$") -> None:
    """Validate the JSON-Schema subset used by built-in and plugin tools.

    Supported keywords: type (string or list), enum, const, properties,
    required, additionalProperties (boolean or schema), items, minItems,
    maxItems, minLength, maxLength, minimum, maximum, pattern.
    Unknown keywords are ignored.
    """

    if not isinstance(schema, dict):
        return

    expected = schema.get("type")
    if expected is not None:
        options = expected if isinstance(expected, list) else [expected]
        if not any(_matches_type(value, option) for option in options if isinstance(option, str)):
            raise SchemaValidationError(f"{path}: expected {' or '.join(str(o) for o in options)}")

    if "const" in schema and value != schema["const"]:
        raise SchemaValidationError(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and isinstance(schema["enum"], list) and value not in schema["enum"]:
        allowed = ", ".join(repr(item) for item in schema["enum"])
        raise SchemaValidationError(f"{path}: must be one of {allowed}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaValidationError(f"{path}: must be at least {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaValidationError(f"{path}: must be at most {schema['maxLength']} characters")
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            try:
                matched = re.search(pattern, value) is not None
            except re.error as exc:
                raise SchemaValidationError(f"{path}: tool schema has an invalid pattern") from exc
            if not matched:
                raise SchemaValidationError(f"{path}: does not match pattern {pattern!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaValidationError(f"{path}: must be at least {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaValidationError(f"{path}: must be at most {schema['maximum']}")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise SchemaValidationError(f"{path}: must contain at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaValidationError(f"{path}: must contain at most {schema['maxItems']} items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                validate_arguments(item_schema, item, f"{path}[{index}]")

    if isinstance(value, dict):
        required = schema.get("required", [])
        if isinstance(required, list):
            for key in required:
                if key not in value:
                    raise SchemaValidationError(f"{path}: missing required property '{key}'")
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            properties = {}
        for key, item in value.items():
            if key in properties:
                validate_arguments(properties[key], item, f"{path}.{key}")
            else:
                additional = schema.get("additionalProperties", True)
                if additional is False:
                    raise SchemaValidationError(f"{path}: unknown property '{key}'")
                if isinstance(additional, dict):
                    validate_arguments(additional, item, f"{path}.{key}")


def _error_outcome(message: str) -> ToolOutcome:
    return ToolOutcome(
        content=compact_json({"ok": False, "error": message}),
        is_error=True,
        error=message,
    )


def _denied_outcome(message: str) -> ToolOutcome:
    return ToolOutcome(
        content=compact_json({"ok": False, "error": message, "denied": True}),
        is_error=True,
        denied=True,
        error=message,
    )


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not isinstance(tool, Tool):
            raise TypeError("registry.register expects a Tool instance")
        if not TOOL_NAME_RE.fullmatch(tool.name):
            raise ValueError(
                f"invalid tool name {tool.name!r}: use 1-64 letters, digits, '_' or '-'"
            )
        if not isinstance(tool.description, str) or not tool.description.strip():
            raise ValueError(f"tool '{tool.name}' needs a non-empty description")
        if not isinstance(tool.parameters, dict) or tool.parameters.get("type") != "object":
            raise ValueError(f"tool '{tool.name}' needs an object JSON schema")
        if not callable(tool.handler):
            raise ValueError(f"tool '{tool.name}' needs a callable handler")
        if tool.name in self._tools:
            raise ValueError(f"tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    def __len__(self) -> int:
        return len(self._tools)

    def invoke(
        self,
        name: str,
        arguments: Any,
        ctx: ToolContext,
        policy: PermissionPolicy,
    ) -> ToolOutcome:
        """Check policy, validate arguments, run, and bound one tool call."""

        outcome = self._invoke_unbounded(name, arguments, ctx, policy)
        if not outcome.terminal and len(outcome.content) > ctx.config.max_output_chars:
            clipped, _ = clip_text(outcome.content, ctx.config.max_output_chars)
            outcome.content = clipped
            outcome.truncated = True
        return outcome

    def _invoke_unbounded(
        self,
        name: str,
        arguments: Any,
        ctx: ToolContext,
        policy: PermissionPolicy,
    ) -> ToolOutcome:
        tool = self.get(name)
        if tool is None:
            return _error_outcome(
                f"unknown tool '{name}'; available tools: {', '.join(self._tools) or '(none)'}"
            )

        decision = policy.check(name, mutating=tool.mutating)
        if not decision.allowed:
            return _denied_outcome(decision.reason)

        if not isinstance(arguments, dict):
            return _error_outcome(
                f"invalid arguments for tool '{name}': arguments must be a JSON object"
            )
        try:
            validate_arguments(tool.parameters, arguments)
        except SchemaValidationError as exc:
            return _error_outcome(f"invalid arguments for tool '{name}': {exc}")

        try:
            result = tool.handler(arguments, ctx)
            if not isinstance(result, ToolResult):
                raise TypeError("tool handler must return a ToolResult")
        except Exception as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            message = redact_secrets(f"{type(exc).__name__}: {exc}", ctx.secrets)
            return _error_outcome(f"tool '{name}' failed: {message}")

        content = result.content if isinstance(result.content, str) else str(result.content)
        error_text = redact_secrets(result.error or "", ctx.secrets) or None
        return ToolOutcome(
            content=content,
            is_error=result.is_error,
            terminal=result.terminal,
            truncated=False,
            error=error_text,
        )
