from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentloom.config import Config, load_config
from agentloom.errors import ConfigError


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.workspace = self.base / "workspace"
        self.workspace.mkdir()
        self.home = self.base / "home"
        self.home.mkdir()
        self.config_path = self.base / "agentloom.json"

    def write_config(self, data, path: Path | None = None) -> Path:
        target = path or self.config_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            target.write_text(data, encoding="utf-8")
        else:
            target.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return target

    def load(self, **kwargs):
        options = {
            "workspace": self.workspace,
            "config_path": str(self.config_path) if self.config_path.exists() else None,
            "env": {},
            "home": self.home,
        }
        options.update(kwargs)
        return load_config(**options)

    def test_defaults_are_safe_and_env_key_is_resolved(self) -> None:
        config = self.load().config
        self.assertEqual(config.base_url, "https://api.openai.com/v1")
        self.assertEqual(config.model, "gpt-4o-mini")
        self.assertEqual(config.api_key_env, "OPENAI_API_KEY")
        self.assertIsNone(config.api_key)
        self.assertEqual(config.permission_mode, "safe")
        self.assertEqual(config.tool_mode, "native")
        self.assertEqual(config.max_steps, 20)
        self.assertEqual(config.max_output_chars, 12000)
        self.assertEqual(config.max_context_chars, 60000)

        with_key = self.load(env={"OPENAI_API_KEY": "sk-default-env-key"}).config
        self.assertEqual(with_key.api_key, "sk-default-env-key")
        self.assertNotIn("sk-default-env-key", repr(with_key))
        self.assertIsNone(self.load(env={"OPENAI_API_KEY": ""}).config.api_key)
        no_env_lookup = self.load(env={"OPENAI_API_KEY": "ignored"}, overrides={"api_key_env": ""}).config
        self.assertIsNone(no_env_lookup.api_key_env)
        self.assertIsNone(no_env_lookup.api_key)

    def test_precedence_defaults_file_env_cli(self) -> None:
        self.write_config(
            {
                "base_url": "https://file.example/v1",
                "model": "file-model",
                "api_key": "file-key",
                "api_key_env": "OPENAI_API_KEY",
                "temperature": 0.4,
                "permission_mode": "auto",
                "max_steps": 7,
                "allow": ["write_file"],
                "deny": ["fetch_url"],
            }
        )
        from_file = self.load(env={}).config
        self.assertEqual(from_file.base_url, "https://file.example/v1")
        self.assertEqual(from_file.model, "file-model")
        self.assertEqual(from_file.api_key, "file-key")
        self.assertEqual(from_file.temperature, 0.4)
        self.assertEqual(from_file.permission_mode, "auto")
        self.assertEqual(from_file.allow, ("write_file",))
        self.assertEqual(from_file.deny, ("fetch_url",))

        from_env = self.load(
            env={
                "AGENTLOOM_BASE_URL": "https://env.example/v1",
                "AGENTLOOM_MODEL": "env-model",
                "OPENAI_API_KEY": "env-key",
            }
        ).config
        self.assertEqual(from_env.base_url, "https://env.example/v1")
        self.assertEqual(from_env.model, "env-model")
        self.assertEqual(from_env.api_key, "env-key")
        self.assertEqual(from_env.allow, ("write_file",))

        from_cli = self.load(
            env={"AGENTLOOM_BASE_URL": "https://env.example/v1", "AGENTLOOM_MODEL": "env-model", "OPENAI_API_KEY": "env-key"},
            overrides={
                "base_url": "https://cli.example/v1",
                "model": "cli-model",
                "api_key": "cli-key",
                "temperature": 0.8,
                "permission_mode": "safe",
                "max_steps": 2,
                "max_output_chars": 1000,
                "max_context_chars": 20000,
            },
        ).config
        self.assertEqual(from_cli.base_url, "https://cli.example/v1")
        self.assertEqual(from_cli.model, "cli-model")
        self.assertEqual(from_cli.api_key, "cli-key")
        self.assertEqual(from_cli.temperature, 0.8)
        self.assertEqual(from_cli.permission_mode, "safe")
        self.assertEqual(from_cli.max_steps, 2)
        self.assertEqual(from_cli.allow, ("write_file",))
        self.assertEqual(from_cli.deny, ("fetch_url",))
        self.assertNotIn("cli-key", repr(from_cli))
        self.assertNotIn("env-key", repr(from_cli))

        disabled = self.load(
            env={"OPENAI_API_KEY": "env-key"},
            overrides={"api_key_env": ""},
        ).config
        self.assertIsNone(disabled.api_key_env)
        self.assertEqual(disabled.api_key, "file-key")

    def test_env_key_only_used_from_the_named_variable(self) -> None:
        self.write_config(
            {
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-chat",
                "api_key_env": "DEEPSEEK_API_KEY",
            }
        )
        unrelated = self.load(env={"OPENAI_API_KEY": "openai-key", "AGENTLOOM_API_KEY": "generic-key"}).config
        self.assertIsNone(unrelated.api_key)
        resolved = self.load(env={"DEEPSEEK_API_KEY": "deepseek-key"}).config
        self.assertEqual(resolved.api_key, "deepseek-key")
        self.assertNotIn("deepseek-key", repr(resolved))

    def test_profiles_extends_and_env_profile_selection(self) -> None:
        self.write_config(
            {
                "temperature": 0.1,
                "allow": ["write_file"],
                "profiles": {
                    "deepseek": {
                        "base_url": "https://api.deepseek.com",
                        "model": "deepseek-chat",
                        "api_key_env": "DEEPSEEK_API_KEY",
                    },
                    "fast": {"extends": "deepseek", "max_steps": 3, "temperature": None, "allow": ["edit_file"]},
                    "cycle_a": {"extends": "cycle_b"},
                    "cycle_b": {"extends": "cycle_a"},
                },
            }
        )
        loaded = self.load(profile="fast", env={})
        self.assertEqual(loaded.profile, "fast")
        config = loaded.config
        self.assertEqual(config.model, "deepseek-chat")
        self.assertEqual(config.base_url, "https://api.deepseek.com")
        self.assertEqual(config.api_key_env, "DEEPSEEK_API_KEY")
        self.assertEqual(config.max_steps, 3)
        self.assertIsNone(config.temperature)
        self.assertEqual(config.allow, ("edit_file",))

        self.assertEqual(self.load(env={"AGENTLOOM_PROFILE": "deepseek"}).config.model, "deepseek-chat")
        cli_beats_env = self.load(
            profile="fast", env={"AGENTLOOM_PROFILE": "deepseek", "AGENTLOOM_MODEL": "env-model"}
        ).config
        self.assertEqual(cli_beats_env.model, "env-model")
        with self.assertRaises(ConfigError) as caught:
            self.load(profile="cycle_a", env={})
        self.assertIn("inheritance cycle", str(caught.exception))
        with self.assertRaises(ConfigError) as caught:
            self.load(profile="missing", env={})
        self.assertIn("available profiles", str(caught.exception))

    def test_profile_without_config_file_is_an_error(self) -> None:
        with self.assertRaises(ConfigError) as caught:
            self.load(profile="deepseek", env={})
        self.assertIn("no config file", str(caught.exception))

    def test_discovery_order_workspace_then_home_then_env_then_explicit(self) -> None:
        workspace_config = self.workspace / ".agentloom" / "config.json"
        home_config = self.home / ".config" / "agentloom" / "config.json"
        self.write_config({"model": "workspace-model"}, workspace_config)
        self.write_config({"model": "home-model"}, home_config)
        discovered_ws = self.load(config_path=None, env={})
        self.assertEqual(discovered_ws.config.model, "workspace-model")
        workspace_config.unlink()
        discovered_home = self.load(config_path=None, env={})
        self.assertEqual(discovered_home.config.model, "home-model")
        env_config = self.write_config({"model": "env-path-model"}, self.base / "env-path.json")
        from_env = self.load(config_path=None, env={"AGENTLOOM_CONFIG": str(env_config)})
        self.assertEqual(from_env.config.model, "env-path-model")
        explicit_config = self.write_config({"model": "explicit-model"}, self.base / "explicit.json")
        explicit = self.load(config_path=str(explicit_config), env={"AGENTLOOM_CONFIG": str(env_config)})
        self.assertEqual(explicit.config.model, "explicit-model")

    def test_explicit_missing_config_files_are_errors(self) -> None:
        missing = self.base / "nope.json"
        with self.assertRaises(ConfigError):
            self.load(config_path=str(missing), env={})
        with self.assertRaises(ConfigError):
            self.load(config_path=None, env={"AGENTLOOM_CONFIG": str(missing)})

    def test_allow_deny_cli_extras_are_additive_and_split_commas(self) -> None:
        self.write_config({"allow": ["write_file"], "deny": ["fetch_url"]})
        config = self.load(
            allow_extra=["edit_file,run_shell", "write_file"],
            deny_extra=["run_shell, fetch_url", "finish"],
        ).config
        self.assertEqual(config.allow, ("write_file", "edit_file", "run_shell"))
        self.assertEqual(config.deny, ("fetch_url", "run_shell", "finish"))

    def test_plugin_dirs_resolve_relative_to_config_and_extra_cli_paths(self) -> None:
        cfg_dir = self.base / "cfg"
        plugin_dir = cfg_dir / "plugins"
        plugin_dir.mkdir(parents=True)
        cfg = self.write_config({"plugin_dirs": ["plugins"]}, cfg_dir / "agentloom.json")
        extra_file = self.base / "extra" / "tool.py"
        extra_file.parent.mkdir(parents=True)
        extra_file.write_text("# plugin placeholder\n", encoding="utf-8")
        config = self.load(config_path=str(cfg), plugin_dirs_extra=[str(extra_file)]).config
        self.assertEqual(config.plugin_dirs, (str(plugin_dir.resolve()), str(extra_file.resolve())))

    def test_invalid_values_are_rejected_and_never_echo_api_keys(self) -> None:
        invalid_cases = [
            {"unknown_key": 1},
            {"model": ""},
            {"model": 7},
            {"base_url": "ftp://example.com/v1"},
            {"base_url": "https://user:url-password@example.com/v1"},
            {"temperature": 2.5},
            {"temperature": "hot"},
            {"request_timeout": 0},
            {"request_timeout": True},
            {"max_retries": 11},
            {"max_steps": 0},
            {"max_steps": 1.5},
            {"max_output_chars": 10},
            {"max_context_chars": 100},
            {"max_write_chars": 0},
            {"max_read_bytes": 0},
            {"max_shell_timeout": 0.01},
            {"shell_timeout": 10, "max_shell_timeout": 5},
            {"fetch_timeout": 500},
            {"max_fetch_bytes": 0},
            {"permission_mode": "yolo"},
            {"tool_mode": "streaming"},
            {"allow": ["not a valid tool name!"]},
            {"deny": 7},
            {"api_key_env": 5},
            {"api_key": 5},
            {"plugin_dirs": ["does-not-exist"]},
            {"profiles": []},
            {"profiles": {"broken": {"unknown": 1}}},
        ]
        for updates in invalid_cases:
            self.write_config({"api_key": "SUPERSECRET-VALUE", **updates})
            with self.subTest(updates=updates):
                with self.assertRaises(ConfigError) as caught:
                    self.load(env={})
                self.assertNotIn("SUPERSECRET-VALUE", str(caught.exception))
                self.assertNotIn("url-password", str(caught.exception))

    def test_malformed_json_and_non_object_config_errors(self) -> None:
        self.write_config("{not json")
        with self.assertRaises(ConfigError) as caught:
            self.load(env={})
        self.assertIn("not valid JSON", str(caught.exception))
        self.write_config("[]")
        with self.assertRaises(ConfigError):
            self.load(env={})
        self.write_config('{"model": "ok", "profiles": {"x": []}}')
        with self.assertRaises(ConfigError):
            self.load(env={})


if __name__ == "__main__":
    unittest.main()
