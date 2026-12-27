from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentloom.config import load_config
from agentloom.policy import PermissionPolicy
from agentloom.tools import build_default_registry, load_plugins

from tests.support import make_tool_context

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ExampleArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.workspace = self.base / "workspace"
        self.workspace.mkdir()
        self.home = self.base / "home"
        self.home.mkdir()

    def test_shipped_configs_are_valid_json_and_load(self) -> None:
        for name in ("config.openai.json", "config.deepseek.json", "config.ollama.json", "config.profiles.json"):
            with self.subTest(config=name):
                path = EXAMPLES / name
                json.loads(path.read_text(encoding="utf-8"))
                loaded = load_config(workspace=self.workspace, config_path=str(path), env={}, home=self.home)
                self.assertIsNotNone(loaded.config.model)
        ollama = load_config(
            workspace=self.workspace, config_path=str(EXAMPLES / "config.ollama.json"),
            env={"OPENAI_API_KEY": "must-not-be-picked-up"}, home=self.home,
        ).config
        self.assertIsNone(ollama.api_key_env)
        self.assertIsNone(ollama.api_key)
        self.assertEqual(ollama.base_url, "http://127.0.0.1:11434/v1")

    def test_profile_example_loads_and_extends(self) -> None:
        path = str(EXAMPLES / "config.profiles.json")
        deepseek = load_config(workspace=self.workspace, config_path=path, profile="deepseek", env={}, home=self.home).config
        self.assertEqual(deepseek.base_url, "https://api.deepseek.com")
        self.assertEqual(deepseek.model, "deepseek-chat")
        self.assertEqual(deepseek.api_key_env, "DEEPSEEK_API_KEY")
        extended = load_config(workspace=self.workspace, config_path=path, profile="deepseek-write", env={}, home=self.home).config
        self.assertEqual(extended.model, "deepseek-chat")
        self.assertEqual(extended.permission_mode, "auto")
        self.assertEqual(extended.max_steps, 30)
        self.assertEqual(extended.api_key_env, "DEEPSEEK_API_KEY")

    def test_example_plugin_loads_and_is_safe_by_default(self) -> None:
        (self.workspace / "sample.txt").write_text("one two three\n", encoding="utf-8")
        ctx, _, _, _ = make_tool_context(self.workspace)
        registry = build_default_registry()
        loaded = load_plugins([str(EXAMPLES / "plugins")], registry)
        self.assertEqual(loaded, ["word_count"])
        self.assertFalse(registry.get("word_count").mutating)
        policy = PermissionPolicy("safe")
        outcome = registry.invoke("word_count", {"path": "sample.txt"}, ctx, policy)
        self.assertFalse(outcome.is_error, outcome.content)
        self.assertEqual(json.loads(outcome.content)["words"], 3)
        self.assertTrue(registry.invoke("word_count", {"path": "missing.txt"}, ctx, policy).is_error)
        self.assertTrue(registry.invoke("word_count", {"path": "../outside.txt"}, ctx, policy).is_error)

    def test_project_metadata_and_legal_files_exist(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for name in ("LICENSE", "README.md", "pyproject.toml", ".gitignore", "docs/DESIGN.md"):
            with self.subTest(file=name):
                self.assertTrue((root / name).is_file(), name)
        license_text = (root / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", license_text)
        self.assertIn("Copyright (c) 2026 AgentLoom contributors", license_text)
        pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('name = "agentloom"', pyproject)
        self.assertIn('agentloom = "agentloom.cli:main"', pyproject)
        self.assertIn('requires-python = ">=3.10"', pyproject)


if __name__ == "__main__":
    unittest.main()
