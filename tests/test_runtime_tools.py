from __future__ import annotations

import json
import os
import shlex
import socket
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from agentloom.errors import ConfigError, ToolError
from agentloom.policy import PermissionPolicy
from agentloom.tools import ToolRegistry, build_default_registry, load_plugins
from agentloom.tools.web import (
    _CheckedRedirectHandler,
    _is_textual_content_type,
    fetch_url,
    validate_public_url,
)

from tests.support import make_tool_context, replace_config


def python_command(code: str) -> str:
    executable = sys.executable
    if os.name == "nt":
        return f'"{executable}" -c "{code}"'
    return f"{shlex.quote(executable)} -c {shlex.quote(code)}"


class ShellToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "workspace"
        self.root.mkdir()
        (self.root / "sub").mkdir()
        self.ctx, self.ws, self.session, self.config = make_tool_context(self.root)
        self.registry = build_default_registry()
        self.policy = PermissionPolicy("auto")

    def invoke(self, arguments: dict, ctx=None):
        # Real Python subprocesses can start slowly on a loaded machine. The
        # explicit timeout test passes its own short timeout.
        arguments = dict(arguments)
        arguments.setdefault("timeout_seconds", 120.0)
        return self.registry.invoke("run_shell", arguments, ctx or self.ctx, self.policy)

    def test_shell_runs_in_workspace_cwd_and_captures_output(self) -> None:
        outcome = self.invoke(
            {"command": python_command("import os; print('hello-shell'); print(os.getcwd())"), "cwd": "sub"}
        )
        self.assertFalse(outcome.is_error, outcome.content)
        data = json.loads(outcome.content)
        self.assertTrue(data["ok"])
        self.assertEqual(data["exit_code"], 0)
        self.assertEqual(data["cwd"], "sub")
        lines = data["stdout"].splitlines()
        self.assertEqual(lines[0], "hello-shell")
        self.assertEqual(Path(lines[1]).resolve(), (self.root / "sub").resolve())

    def test_shell_nonzero_exit_is_an_error_observation(self) -> None:
        outcome = self.invoke(
            {"command": python_command("import sys; print('oops', file=sys.stderr); sys.exit(3)")}
        )
        self.assertTrue(outcome.is_error)
        data = json.loads(outcome.content)
        self.assertFalse(data["ok"])
        self.assertEqual(data["exit_code"], 3)
        self.assertIn("oops", data["stderr"])
        self.assertIn("exited with code 3", outcome.error or "")

    def test_shell_cwd_guards_and_missing_commands(self) -> None:
        for cwd, fragment in (("..", "escapes"), ("missing", "does not exist")):
            with self.subTest(cwd=cwd):
                outcome = self.invoke({"command": "echo nope", "cwd": cwd})
                self.assertTrue(outcome.is_error)
                self.assertIn(fragment, outcome.content)
        (self.root / "a-file.txt").write_text("x", encoding="utf-8")
        outcome = self.invoke({"command": "echo nope", "cwd": "a-file.txt"})
        self.assertTrue(outcome.is_error)
        self.assertIn("not a directory", outcome.content)
        self.assertTrue(self.invoke({"command": "   "}).is_error)
        too_long = self.invoke({"command": "echo x", "timeout_seconds": self.config.max_shell_timeout + 10})
        self.assertTrue(too_long.is_error)
        self.assertIn("max_shell_timeout", too_long.content)

    def test_shell_timeout_is_bounded_and_reported(self) -> None:
        ctx = type(self.ctx)(
            workspace=self.ctx.workspace, session=self.ctx.session,
            config=replace_config(self.config, shell_timeout=0.5, max_shell_timeout=5.0),
        )
        started = time.monotonic()
        outcome = self.invoke(
            {"command": python_command("import time; time.sleep(20)"), "timeout_seconds": 0.5},
            ctx=ctx,
        )
        self.assertLess(time.monotonic() - started, 8.0)
        self.assertTrue(outcome.is_error)
        data = json.loads(outcome.content)
        self.assertTrue(data["timed_out"])
        self.assertIsNone(data["exit_code"])
        self.assertFalse(data["ok"])
        self.assertIn("timed out after 0.5s", outcome.error or "")
        after = self.invoke(
            {"command": python_command("print('alive')"), "timeout_seconds": 5.0}, ctx=ctx
        )
        self.assertFalse(after.is_error, after.content)
        self.assertEqual(json.loads(after.content)["stdout"].strip(), "alive")

    def test_large_shell_output_is_truncated_by_the_central_clipper(self) -> None:
        ctx = type(self.ctx)(
            workspace=self.ctx.workspace, session=self.ctx.session,
            config=replace_config(self.config, max_output_chars=300),
        )
        outcome = self.invoke({"command": python_command("print('x' * 6000)")}, ctx=ctx)
        self.assertFalse(outcome.is_error, outcome.content)
        self.assertTrue(outcome.truncated)
        self.assertLessEqual(len(outcome.content), 300)
        self.assertIn("AgentLoom truncated", outcome.content)

    def test_provider_secret_is_removed_from_shell_environment(self) -> None:
        secret = "test-shell-secret-value-123"
        ctx = type(self.ctx)(
            workspace=self.ctx.workspace, session=self.ctx.session, config=self.ctx.config,
            secrets=(secret,), secret_env_names=("AGENTLOOM_TEST_SECRET",),
        )
        code = (
            "import os; print('AGENTLOOM_TEST_SECRET' in os.environ, "
            "'AGENTLOOM_COPY_OF_SECRET' in os.environ, 'SAFE_VALUE' in os.environ)"
        )
        with mock.patch.dict(
            os.environ,
            {"AGENTLOOM_TEST_SECRET": secret, "AGENTLOOM_COPY_OF_SECRET": secret, "SAFE_VALUE": "visible"},
            clear=False,
        ):
            outcome = self.invoke({"command": python_command(code)}, ctx=ctx)
        self.assertFalse(outcome.is_error, outcome.content)
        data = json.loads(outcome.content)
        self.assertEqual(data["stdout"].strip(), "False False True")
        self.assertNotIn(secret, outcome.content)


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "workspace"
        self.root.mkdir()
        self.ctx, self.ws, self.session, self.config = make_tool_context(self.root)
        self.registry = build_default_registry()

    def test_safe_mode_denies_mutations_but_allows_reads_and_plan(self) -> None:
        policy = PermissionPolicy("safe")
        write = self.registry.invoke("write_file", {"path": "denied.txt", "content": "nope"}, self.ctx, policy)
        self.assertTrue(write.is_error)
        self.assertTrue(write.denied)
        self.assertIn("--permission-mode auto", write.content)
        self.assertFalse((self.root / "denied.txt").exists())
        shell = self.registry.invoke(
            "run_shell",
            {"command": python_command("from pathlib import Path; Path('shell-denied.txt').write_text('x')")},
            self.ctx, policy,
        )
        self.assertTrue(shell.denied)
        self.assertFalse((self.root / "shell-denied.txt").exists())
        (self.root / "readable.txt").write_text("hello", encoding="utf-8")
        self.assertFalse(self.registry.invoke("read_file", {"path": "readable.txt"}, self.ctx, policy).is_error)
        todos = self.registry.invoke(
            "update_todos", {"todos": [{"content": "read file", "status": "in_progress"}]}, self.ctx, policy
        )
        self.assertFalse(todos.is_error)
        finished = self.registry.invoke("finish", {"answer": "done"}, self.ctx, policy)
        self.assertTrue(finished.terminal)

    def test_safe_mode_allow_list_only_opens_named_tools(self) -> None:
        policy = PermissionPolicy("safe", allow=["write_file"])
        self.assertFalse(self.registry.invoke("write_file", {"path": "allowed.txt", "content": "yes"}, self.ctx, policy).is_error)
        edit = self.registry.invoke(
            "edit_file", {"path": "allowed.txt", "old_string": "yes", "new_string": "no"}, self.ctx, policy
        )
        self.assertTrue(edit.denied)
        self.assertEqual((self.root / "allowed.txt").read_text(encoding="utf-8"), "yes")

    def test_auto_mode_allows_and_deny_always_wins(self) -> None:
        auto = PermissionPolicy("auto")
        self.assertFalse(self.registry.invoke("write_file", {"path": "auto.txt", "content": "yes"}, self.ctx, auto).is_error)
        deny = PermissionPolicy("auto", deny=["write_file"])
        blocked = self.registry.invoke("write_file", {"path": "deny.txt", "content": "no"}, self.ctx, deny)
        self.assertTrue(blocked.denied)
        self.assertFalse((self.root / "deny.txt").exists())
        both = PermissionPolicy("safe", allow=["write_file"], deny=["write_file"])
        blocked = self.registry.invoke("write_file", {"path": "both.txt", "content": "no"}, self.ctx, both)
        self.assertTrue(blocked.denied)
        self.assertIn("deny policy", blocked.content)

    def test_unknown_tools_and_unknown_policy_names(self) -> None:
        unknown = self.registry.invoke("made_up_tool", {}, self.ctx, PermissionPolicy("auto"))
        self.assertTrue(unknown.is_error)
        self.assertFalse(unknown.denied)
        self.assertIn("unknown tool", unknown.content)
        with self.assertRaises(ConfigError):
            PermissionPolicy("safe", allow=["typo_tool"]).validate_tool_names(self.registry.names())
        with self.assertRaises(ConfigError):
            PermissionPolicy("sometimes")

    def test_argument_parse_errors_are_observations_not_exceptions(self) -> None:
        policy = PermissionPolicy("auto")
        outcome = self.registry.invoke("read_file", None, self.ctx, policy)
        self.assertIn("must be a JSON object", outcome.content)
        outcome = self.registry.invoke("read_file", {"path": 123}, self.ctx, policy)
        self.assertIn("expected string", outcome.content)


class WebGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "workspace"
        self.root.mkdir()
        self.ctx, self.ws, self.session, self.config = make_tool_context(self.root)

    def test_private_loopback_link_local_and_bad_schemes_are_blocked(self) -> None:
        blocked = [
            "http://127.0.0.1/", "http://127.1/", "http://0.0.0.0/", "http://10.0.0.1/",
            "http://172.16.0.1/", "http://192.168.1.1/", "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/", "http://[::1]/", "http://[::ffff:127.0.0.1]/",
            "http://[::ffff:7f00:1]/", "http://[fe80::1]/", "http://[fc00::1]/",
            "http://localhost:11434/", "http://api.localhost/", "http://printer.local/",
            "http://metadata.google.internal/", "file:///etc/passwd", "ftp://example.com/file",
            "http://user:pass@example.com/", "http:///missing-host", "https://example.com:notaport/",
            "http://example.com/path with spaces", "",
        ]
        for url in blocked:
            with self.subTest(url=url):
                with self.assertRaises(ToolError):
                    validate_public_url(url)

    def test_public_literal_addresses_pass_validation_without_network(self) -> None:
        self.assertEqual(validate_public_url("http://93.184.216.34/path").hostname, "93.184.216.34")
        self.assertEqual(
            validate_public_url("https://[2606:4700:4700::1111]/dns-query").hostname,
            "2606:4700:4700::1111",
        )

    def test_every_resolved_address_is_checked(self) -> None:
        mixed = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 80)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 80)),
        ]
        with mock.patch("agentloom.tools.web.socket.getaddrinfo", return_value=mixed) as resolver:
            with self.assertRaises(ToolError) as caught:
                validate_public_url("http://mixed.example/path")
            self.assertIn("10.0.0.5", str(caught.exception))
            resolver.assert_called_once()
        public_only = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", 443)),
        ]
        with mock.patch("agentloom.tools.web.socket.getaddrinfo", return_value=public_only):
            self.assertEqual(validate_public_url("https://public.example/x").hostname, "public.example")

    def test_dns_failure_is_reported(self) -> None:
        with mock.patch("agentloom.tools.web.socket.getaddrinfo", side_effect=socket.gaierror("no such host")):
            with self.assertRaises(ToolError) as caught:
                validate_public_url("http://does-not-resolve.example/")
            self.assertIn("could not resolve hostname", str(caught.exception))

    def test_redirect_target_is_checked_before_following(self) -> None:
        handler = _CheckedRedirectHandler()
        with self.assertRaises(ToolError):
            handler.redirect_request(None, None, 302, "Found", {}, "http://127.0.0.1/internal")
        with self.assertRaises(ToolError):
            handler.redirect_request(None, None, 302, "Found", {}, "http://169.254.169.254/latest")

    def test_fetch_url_blocks_private_addresses_before_opening(self) -> None:
        with mock.patch("agentloom.tools.web.urllib.request.build_opener") as build:
            with self.assertRaises(ToolError):
                fetch_url({"url": "http://127.0.0.1:8080/admin"}, self.ctx)
            build.assert_not_called()
        with self.assertRaises(ToolError):
            fetch_url({"url": "http://localhost/private"}, self.ctx)

    def test_textual_content_type_allow_list(self) -> None:
        for value in ("text/html", "text/plain", "application/json", "application/problem+json", "application/atom+xml", "application/javascript"):
            self.assertTrue(_is_textual_content_type(value), value)
        for value in ("image/png", "application/octet-stream", "video/mp4", "application/pdf"):
            self.assertFalse(_is_textual_content_type(value), value)


WORD_COUNT_PLUGIN = textwrap.dedent(
    """
    import json
    from pathlib import Path
    from agentloom.tools import Tool, ToolResult

    def word_count(args, ctx):
        path = ctx.workspace.resolve(args["path"])
        text = Path(path).read_text(encoding="utf-8")
        return ToolResult(json.dumps({"words": len(text.split())}))

    def register(registry):
        registry.register(Tool(
            name="word_count", description="Count words in a workspace text file.",
            parameters={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False},
            handler=word_count, mutating=False,
        ))
    """
)

WRITE_MARKER_PLUGIN = textwrap.dedent(
    """
    import json
    from pathlib import Path
    from agentloom.tools import Tool, ToolResult

    def write_marker(args, ctx):
        path = ctx.workspace.resolve("plugin-marker.txt")
        Path(path).write_text(args["text"], encoding="utf-8")
        return ToolResult(json.dumps({"ok": True, "written": args["text"]}))

    def register(registry):
        registry.register(Tool(
            name="write_marker", description="Write the fixed workspace marker file.",
            parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            handler=write_marker,
        ))
    """
)


class PluginTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.plugins = self.base / "plugins"
        self.plugins.mkdir()
        (self.plugins / "word_count.py").write_text(WORD_COUNT_PLUGIN, encoding="utf-8")
        (self.plugins / "write_marker.py").write_text(WRITE_MARKER_PLUGIN, encoding="utf-8")
        self.ctx, self.ws, self.session, self.config = make_tool_context(self.root)

    def test_plugins_register_tools_and_respect_policy(self) -> None:
        registry = build_default_registry()
        loaded = load_plugins([str(self.plugins)], registry)
        self.assertEqual(sorted(loaded), ["word_count", "write_marker"])
        self.assertFalse(registry.get("word_count").mutating)
        self.assertTrue(registry.get("write_marker").mutating)
        (self.root / "words.txt").write_text("one two three\n", encoding="utf-8")
        safe = PermissionPolicy("safe")
        words = registry.invoke("word_count", {"path": "words.txt"}, self.ctx, safe)
        self.assertEqual(json.loads(words.content)["words"], 3)
        denied = registry.invoke("write_marker", {"text": "denied"}, self.ctx, safe)
        self.assertTrue(denied.denied)
        self.assertFalse((self.root / "plugin-marker.txt").exists())
        self.assertTrue(registry.invoke("word_count", {"path": "../outside.txt"}, self.ctx, safe).is_error)
        allowed = registry.invoke(
            "write_marker", {"text": "allowed"}, self.ctx, PermissionPolicy("safe", allow=["write_marker"])
        )
        self.assertFalse(allowed.is_error)
        self.assertEqual((self.root / "plugin-marker.txt").read_text(encoding="utf-8"), "allowed")
        auto = registry.invoke("write_marker", {"text": "auto"}, self.ctx, PermissionPolicy("auto"))
        self.assertFalse(auto.is_error)
        self.assertEqual((self.root / "plugin-marker.txt").read_text(encoding="utf-8"), "auto")

    def test_bad_plugins_raise_config_errors(self) -> None:
        bad_dir = self.base / "bad_plugins"
        bad_dir.mkdir()
        (bad_dir / "no_register.py").write_text("VALUE = 1\n", encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_plugins([str(bad_dir)], ToolRegistry())
        dup_dir = self.base / "dup_plugins"
        dup_dir.mkdir()
        dup_source = textwrap.dedent(
            """
            from agentloom.tools import Tool, ToolResult
            def register(registry):
                registry.register(Tool(name="same_name", description="x", parameters={"type": "object"}, handler=lambda a, c: ToolResult("ok")))
            """
        )
        (dup_dir / "one.py").write_text(dup_source, encoding="utf-8")
        (dup_dir / "two.py").write_text(dup_source, encoding="utf-8")
        with self.assertRaises(ConfigError):
            load_plugins([str(dup_dir)], ToolRegistry())
        empty = self.base / "empty_plugins"
        empty.mkdir()
        with self.assertRaises(ConfigError):
            load_plugins([str(empty)], ToolRegistry())


if __name__ == "__main__":
    unittest.main()
