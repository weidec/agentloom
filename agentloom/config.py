"""JSON configuration, profiles, and precedence rules."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

from .errors import ConfigError
from .policy import PERMISSION_MODES

TOOL_MODES = ("native", "auto", "json")
TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class Config:
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    api_key: str | None = field(default=None, repr=False)
    api_key_env: str | None = "OPENAI_API_KEY"
    temperature: float | None = 0.2
    request_timeout: float = 120.0
    max_retries: int = 2
    max_steps: int = 20
    max_output_chars: int = 12000
    max_context_chars: int = 60000
    max_write_chars: int = 500_000
    max_read_bytes: int = 2_000_000
    shell_timeout: float = 30.0
    max_shell_timeout: float = 600.0
    fetch_timeout: float = 15.0
    max_fetch_bytes: int = 200_000
    permission_mode: str = "safe"
    tool_mode: str = "native"
    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    plugin_dirs: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoadedConfig:
    config: Config
    path: Path | None = None
    profile: str | None = None


CONFIG_KEYS = {item.name for item in fields(Config)} - {"allow", "deny"} | {
    "allow",
    "deny",
    "profiles",
}
PROFILE_KEYS = CONFIG_KEYS - {"profiles"} | {"extends"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_str(value: Any, key: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"config key '{key}' must be a string")
    if not allow_empty and not value.strip():
        raise ConfigError(f"config key '{key}' must not be empty")
    return value


def _require_number(
    data: dict[str, Any],
    key: str,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    value = data.get(key)
    if not _is_number(value):
        raise ConfigError(f"config key '{key}' must be a number")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise ConfigError(f"config key '{key}' must be {bound}")
    return float(value)


def _require_int(
    data: dict[str, Any],
    key: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    value = data.get(key)
    if not _is_int(value):
        raise ConfigError(f"config key '{key}' must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise ConfigError(f"config key '{key}' must be {bound}")
    return value


def _normalise_tool_list(value: Any, key: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [item.strip() for item in value.split(",") if item.strip()]
    if not isinstance(value, list):
        raise ConfigError(f"config key '{key}' must be a list of tool names")
    names: list[str] = []
    for item in value:
        candidates = item.split(",") if isinstance(item, str) and "," in item else [item]
        for candidate in candidates:
            candidate = candidate.strip() if isinstance(candidate, str) else candidate
            if not isinstance(candidate, str) or not TOOL_NAME_RE.fullmatch(candidate):
                raise ConfigError(
                    f"config key '{key}' contains an invalid tool name; "
                    "tool names use 1-64 letters, digits, '_' or '-'"
                )
            if candidate not in names:
                names.append(candidate)
    return names


def _normalise_allow_deny(value: Any, key: str) -> list[str]:
    return _normalise_tool_list(value, key)


def _validate_url_shape(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError("config key 'base_url' must be a non-empty http(s) URL")
    try:
        parts = urlsplit(value.strip())
        hostname = parts.hostname
        _ = parts.port
    except ValueError as exc:
        raise ConfigError("config key 'base_url' is not a valid URL") from exc
    if parts.scheme not in ("http", "https") or not hostname:
        raise ConfigError("config key 'base_url' must be an absolute http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise ConfigError("config key 'base_url' must not contain embedded credentials")
    return value.strip()


def _validate_plugin_dirs(value: Any, *, base_dir: Path) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ConfigError("config key 'plugin_dirs' must be a list of non-empty paths")
    resolved: list[str] = []
    for item in value:
        path = Path(item).expanduser()
        if not path.is_absolute():
            path = base_dir / path
        path = path.resolve()
        if not path.exists():
            raise ConfigError(f"plugin path does not exist: {path}")
        if not (path.is_dir() or path.suffix == ".py"):
            raise ConfigError(f"plugin path must be a directory or a .py file: {path}")
        text = str(path)
        if text not in resolved:
            resolved.append(text)
    return resolved


def _check_unknown_keys(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(f"unknown config key(s) in {where}: {', '.join(unknown)}")


def _profile_values(profiles: Mapping[str, Any], name: str, stack: list[str]) -> dict[str, Any]:
    if name in stack:
        cycle = " -> ".join(stack + [name])
        raise ConfigError(f"profile inheritance cycle: {cycle}")
    if name not in profiles:
        available = ", ".join(sorted(profiles)) or "(none)"
        raise ConfigError(f"unknown profile '{name}'; available profiles: {available}")
    raw = profiles[name]
    if not isinstance(raw, dict):
        raise ConfigError(f"profile '{name}' must be a JSON object")
    _check_unknown_keys(raw, PROFILE_KEYS, f"profile '{name}'")
    values: dict[str, Any] = {}
    parent = raw.get("extends")
    if parent is not None:
        if not isinstance(parent, str) or not parent:
            raise ConfigError(f"profile '{name}' has an invalid 'extends' value")
        values.update(_profile_values(profiles, parent, stack + [name]))
    values.update({key: value for key, value in raw.items() if key != "extends"})
    return values


def _load_json_file(path: Path) -> dict[str, Any]:
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ConfigError(f"cannot read config file: {path}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"config file is not valid JSON: {path} (line {exc.lineno}, column {exc.colno})"
        ) from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a JSON object: {path}")
    return data


def _discover_config_path(
    workspace: Path,
    config_path: str | None,
    env: Mapping[str, str],
    home: Path,
) -> tuple[Path | None, bool]:
    """Return ``(path, explicit)`` for the selected config file."""

    if config_path:
        return Path(config_path).expanduser().resolve(), True
    env_path = env.get("AGENTLOOM_CONFIG", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve(), True
    local = workspace / ".agentloom" / "config.json"
    if local.is_file():
        return local.resolve(), False
    global_path = home / ".config" / "agentloom" / "config.json"
    if global_path.is_file():
        return global_path.resolve(), False
    return None, False


def load_config(
    *,
    workspace: str | Path,
    config_path: str | None = None,
    profile: str | None = None,
    env: Mapping[str, str] | None = None,
    home: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    allow_extra: Iterable[str] = (),
    deny_extra: Iterable[str] = (),
    plugin_dirs_extra: Iterable[str] = (),
) -> LoadedConfig:
    """Load defaults, a config file, a profile, environment, and CLI values.

    Precedence (low to high): built-in defaults, config file top level,
    selected profile chain, environment (base URL/model), CLI overrides.
    API-key resolution is documented separately because the key can come from
    a file value or from the env var named by ``api_key_env``.
    """

    env_map = os.environ if env is None else env
    home_path = Path(home) if home is not None else Path.home()
    workspace_path = Path(workspace).resolve()
    selected_path, explicit = _discover_config_path(workspace_path, config_path, env_map, home_path)

    file_data: dict[str, Any] = {}
    config_dir = Path.cwd()
    if selected_path is not None:
        if not selected_path.is_file():
            if explicit:
                raise ConfigError(f"config file does not exist: {selected_path}")
        else:
            file_data = _load_json_file(selected_path)
            config_dir = selected_path.parent

    _check_unknown_keys(file_data, CONFIG_KEYS, "config file")
    profiles = file_data.get("profiles", {})
    if not isinstance(profiles, dict):
        raise ConfigError("config key 'profiles' must be a JSON object")
    for name, value in profiles.items():
        if not isinstance(value, dict):
            raise ConfigError(f"profile '{name}' must be a JSON object")
        _check_unknown_keys(value, PROFILE_KEYS, f"profile '{name}'")
        parent = value.get("extends")
        if parent is not None and (not isinstance(parent, str) or not parent):
            raise ConfigError(f"profile '{name}' has an invalid 'extends' value")

    selected_profile = profile if profile is not None else env_map.get("AGENTLOOM_PROFILE", "").strip() or None
    # Start from every Config default, then overlay file top-level values and
    # the selected profile chain. Mutable container defaults are copied.
    merged: dict[str, Any] = {
        item.name: getattr(Config, item.name) for item in fields(Config)
    }
    merged["allow"] = []
    merged["deny"] = []
    merged["plugin_dirs"] = []
    merged.update({key: value for key, value in file_data.items() if key != "profiles"})
    if selected_profile is not None:
        if selected_path is None:
            raise ConfigError(f"profile '{selected_profile}' requested, but no config file was found")
        merged.update(_profile_values(profiles, selected_profile, []))

    # Environment overrides for endpoint/model; secrets are resolved below.
    if env_map.get("AGENTLOOM_BASE_URL", "").strip():
        merged["base_url"] = env_map["AGENTLOOM_BASE_URL"].strip()
    if env_map.get("AGENTLOOM_MODEL", "").strip():
        merged["model"] = env_map["AGENTLOOM_MODEL"].strip()

    overrides = dict(overrides or {})
    for key, value in overrides.items():
        if key not in CONFIG_KEYS or key in {"profiles", "allow", "deny", "plugin_dirs"}:
            raise ConfigError(f"unsupported CLI override: {key}")
        merged[key] = value

    # Lists from the file and CLI are additive; profile lists replace the
    # top-level list during merging above.
    raw_allow = merged.get("allow", [])
    raw_deny = merged.get("deny", [])
    allow = _normalise_allow_deny(raw_allow, "allow")
    deny = _normalise_allow_deny(raw_deny, "deny")
    for name in _normalise_tool_list(list(allow_extra), "allow"):
        if name not in allow:
            allow.append(name)
    for name in _normalise_tool_list(list(deny_extra), "deny"):
        if name not in deny:
            deny.append(name)

    raw_plugins = merged.get("plugin_dirs", [])
    plugin_dirs = _validate_plugin_dirs(raw_plugins, base_dir=config_dir)
    cli_plugins = _validate_plugin_dirs(list(plugin_dirs_extra), base_dir=Path.cwd())
    for item in cli_plugins:
        if item not in plugin_dirs:
            plugin_dirs.append(item)

    base_url = _validate_url_shape(merged.get("base_url", Config.base_url))
    model = _require_str(merged.get("model", Config.model), "model")

    raw_api_key_env = merged.get("api_key_env", Config.api_key_env)
    if raw_api_key_env is None or raw_api_key_env == "":
        api_key_env: str | None = None
    else:
        if not isinstance(raw_api_key_env, str):
            raise ConfigError("config key 'api_key_env' must be a string or null")
        api_key_env = raw_api_key_env.strip() or None

    raw_file_api_key = merged.get("api_key")
    if raw_file_api_key is not None and not isinstance(raw_file_api_key, str):
        raise ConfigError("config key 'api_key' must be a string or null")

    # CLI --api-key > env var named by api_key_env > api_key in the config.
    cli_api_key = overrides.get("api_key")
    env_api_key = env_map.get(api_key_env, "") if api_key_env else ""
    resolved_api_key = cli_api_key or env_api_key or raw_file_api_key or None
    if resolved_api_key is not None and not isinstance(resolved_api_key, str):
        raise ConfigError("api_key must be a string or null")
    if resolved_api_key == "":
        resolved_api_key = None

    temperature = merged.get("temperature", Config.temperature)
    if temperature is not None:
        if not _is_number(temperature) or not (0.0 <= float(temperature) <= 2.0):
            raise ConfigError("config key 'temperature' must be null or a number between 0 and 2")
        temperature = float(temperature)

    request_timeout = _require_number(merged, "request_timeout", minimum=0.1, maximum=3600.0)
    max_retries = _require_int(merged, "max_retries", minimum=0, maximum=10)
    max_steps = _require_int(merged, "max_steps", minimum=1, maximum=1000)
    max_output_chars = _require_int(merged, "max_output_chars", minimum=64, maximum=5_000_000)
    max_context_chars = _require_int(merged, "max_context_chars", minimum=512, maximum=100_000_000)
    max_write_chars = _require_int(merged, "max_write_chars", minimum=1, maximum=50_000_000)
    max_read_bytes = _require_int(merged, "max_read_bytes", minimum=1, maximum=100_000_000)
    max_shell_timeout = _require_number(merged, "max_shell_timeout", minimum=0.1, maximum=3600.0)
    shell_timeout = _require_number(merged, "shell_timeout", minimum=0.1, maximum=max_shell_timeout)
    fetch_timeout = _require_number(merged, "fetch_timeout", minimum=0.1, maximum=300.0)
    max_fetch_bytes = _require_int(merged, "max_fetch_bytes", minimum=1, maximum=20_000_000)

    permission_mode = merged.get("permission_mode", Config.permission_mode)
    if permission_mode not in PERMISSION_MODES:
        raise ConfigError(
            "config key 'permission_mode' must be one of: " + ", ".join(PERMISSION_MODES)
        )
    tool_mode = merged.get("tool_mode", Config.tool_mode)
    if tool_mode not in TOOL_MODES:
        raise ConfigError("config key 'tool_mode' must be one of: " + ", ".join(TOOL_MODES))

    config = Config(
        base_url=base_url,
        model=model,
        api_key=resolved_api_key,
        api_key_env=api_key_env,
        temperature=temperature,
        request_timeout=request_timeout,
        max_retries=max_retries,
        max_steps=max_steps,
        max_output_chars=max_output_chars,
        max_context_chars=max_context_chars,
        max_write_chars=max_write_chars,
        max_read_bytes=max_read_bytes,
        shell_timeout=shell_timeout,
        max_shell_timeout=max_shell_timeout,
        fetch_timeout=fetch_timeout,
        max_fetch_bytes=max_fetch_bytes,
        permission_mode=permission_mode,
        tool_mode=tool_mode,
        allow=tuple(allow),
        deny=tuple(deny),
        plugin_dirs=tuple(plugin_dirs),
    )
    return LoadedConfig(
        config=config,
        path=selected_path if selected_path and selected_path.is_file() else None,
        profile=selected_profile,
    )
