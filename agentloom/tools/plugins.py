"""Load small local Python tool plugins without third-party dependencies."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Iterable

from ..errors import ConfigError
from .base import ToolRegistry


def _plugin_files(entry: Path) -> list[Path]:
    if entry.is_file():
        return [entry] if entry.suffix == ".py" else []
    if entry.is_dir():
        return sorted(
            path
            for path in entry.glob("*.py")
            if path.is_file() and not path.name.startswith("_")
        )
    return []


def load_plugins(paths: Iterable[str], registry: ToolRegistry) -> list[str]:
    """Import each plugin and call its ``register(registry)`` function.

    Plugin code runs in-process with the user's full privileges. Policy and
    workspace checks do not sandbox arbitrary Python.
    """

    loaded: list[str] = []
    for raw_entry in paths:
        entry = Path(raw_entry)
        files = _plugin_files(entry)
        if not files:
            raise ConfigError(f"no .py plugin files found at: {entry}")
        for path in files:
            resolved = path.resolve()
            digest = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:12]
            module_name = f"agentloom_plugin_{digest}"
            spec = importlib.util.spec_from_file_location(module_name, resolved)
            if spec is None or spec.loader is None:
                raise ConfigError(f"cannot import plugin file: {resolved}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as exc:
                sys.modules.pop(module_name, None)
                raise ConfigError(
                    f"failed to import plugin {resolved}: {type(exc).__name__}: {exc}"
                ) from exc
            register = getattr(module, "register", None)
            if not callable(register):
                sys.modules.pop(module_name, None)
                raise ConfigError(
                    f"plugin {resolved} must define a callable register(registry)"
                )
            before = set(registry.names())
            try:
                register(registry)
            except Exception as exc:
                raise ConfigError(
                    f"plugin {resolved} failed to register tools: {type(exc).__name__}: {exc}"
                ) from exc
            added = [name for name in registry.names() if name not in before]
            if not added:
                raise ConfigError(f"plugin {resolved} did not register any tools")
            loaded.extend(added)
    return loaded
