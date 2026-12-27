"""Built-in tools and the public plugin API."""

from ..errors import ToolError
from .base import (
    SchemaValidationError,
    Tool,
    ToolContext,
    ToolOutcome,
    ToolRegistry,
    ToolResult,
    validate_arguments,
)
from .plugins import load_plugins

__all__ = [
    "SchemaValidationError",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolOutcome",
    "ToolRegistry",
    "ToolResult",
    "build_default_registry",
    "load_plugins",
    "validate_arguments",
]


def build_default_registry() -> ToolRegistry:
    """Return a fresh registry containing the ten built-in tools."""

    from .control import control_tools
    from .files import _file_tools
    from .shell import _shell_tools
    from .web import _web_tools

    registry = ToolRegistry()
    for tool in [
        *_file_tools(),
        *_shell_tools(),
        *_web_tools(),
        *control_tools(),
    ]:
        registry.register(tool)
    return registry
