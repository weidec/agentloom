from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from agentloom.errors import ToolError, WorkspaceError
from agentloom.policy import PermissionPolicy
from agentloom.tools import build_default_registry, validate_arguments
from agentloom.workspace import Workspace

from tests.support import make_tool_context, replace_config


def _json(content: str) -> dict:
    return json.loads(content)


def make_directory_link(link: Path, target: Path) -> None:
    """Create a directory symlink, or a Windows junction where symlinks need admin."""

    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError) as exc:
        if os.name != "nt":
            raise
        try:
            result = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            raise exc
        if result.returncode != 0:
            raise exc


class WorkspaceBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.root = self.base / "workspace"
        self.root.mkdir()
        self.outside_file = self.base / "outside.txt"
        self.outside_file.write_text("TOPSECRET outside content\n", encoding="utf-8")
        self.outside_dir = self.base / "outside_dir"
        self.outside_dir.mkdir()
        (self.outside_dir / "secret.txt").write_text("TOPSECRET dir content\n", encoding="utf-8")
        self.ctx, self.ws, self.session, self.config = make_tool_context(self.root)
        self.registry = build_default_registry()
        self.policy = PermissionPolicy("auto")

    def invoke(self, name: str, arguments: dict):
        return self.registry.invoke(name, arguments, self.ctx, self.policy)

    def test_parent_traversal_is_blocked_for_read(self) -> None:
        outcome = self.invoke("read_file", {"path": "../outside.txt"})
        self.assertTrue(outcome.is_error)
        self.assertIn("escapes the workspace", outcome.content)
        self.assertNotIn("TOPSECRET", outcome.content)

    def test_nested_traversal_and_backslash_traversal_are_blocked(self) -> None:
        for raw in ("sub/../../outside.txt", "..\\outside.txt", "a/../../../outside.txt"):
            with self.subTest(path=raw):
                outcome = self.invoke("read_file", {"path": raw})
                self.assertTrue(outcome.is_error)
                self.assertNotIn("TOPSECRET", outcome.content)

    def test_absolute_and_drive_qualified_paths_are_blocked(self) -> None:
        for raw in (str(self.outside_file), "/etc/passwd", "C:\\Windows\\win.ini", "\\\\server\\share\\file"):
            with self.subTest(path=raw):
                outcome = self.invoke("read_file", {"path": raw})
                self.assertTrue(outcome.is_error)
                self.assertIn("absolute or drive-qualified", outcome.content)
                self.assertNotIn("TOPSECRET", outcome.content)

    def test_write_and_edit_cannot_escape(self) -> None:
        escape = self.base / "escape.txt"
        outcome = self.invoke("write_file", {"path": "../escape.txt", "content": "pwned"})
        self.assertTrue(outcome.is_error)
        self.assertFalse(escape.exists())
        outcome = self.invoke(
            "edit_file", {"path": "../outside.txt", "old_string": "TOPSECRET", "new_string": "CHANGED"}
        )
        self.assertTrue(outcome.is_error)
        self.assertEqual(self.outside_file.read_text(encoding="utf-8"), "TOPSECRET outside content\n")

    def test_list_search_and_shell_cwd_cannot_escape(self) -> None:
        for tool, args in (
            ("list_files", {"path": ".."}),
            ("search_files", {"path": "..", "pattern": "TOPSECRET"}),
            ("run_shell", {"command": "echo nope", "cwd": ".."}),
            ("list_files", {"path": str(self.base)}),
        ):
            with self.subTest(tool=tool, args=args):
                outcome = self.invoke(tool, args)
                self.assertTrue(outcome.is_error)
                self.assertNotIn("TOPSECRET", outcome.content)

    def test_reserved_harness_state_is_blocked_from_file_tools(self) -> None:
        for tool, args in (
            ("write_file", {"path": ".agentloom/evil.txt", "content": "nope"}),
            ("read_file", {"path": ".agentloom/sessions/x.jsonl"}),
            ("list_files", {"path": ".agentloom"}),
            ("search_files", {"path": ".agentloom", "pattern": "x"}),
            ("write_file", {"path": ".AgentLoom/CONFIG.json", "content": "nope"}),
        ):
            with self.subTest(tool=tool, args=args):
                outcome = self.invoke(tool, args)
                self.assertTrue(outcome.is_error)
                self.assertIn("reserved .agentloom", outcome.content)
        self.assertFalse((self.root / ".agentloom" / "evil.txt").exists())

    def test_list_hides_reserved_directory_even_when_hidden_files_are_included(self) -> None:
        session_dir = self.root / ".agentloom" / "sessions"
        (self.root / ".secret").write_text("hidden", encoding="utf-8")
        (self.root / "visible.txt").write_text("visible", encoding="utf-8")
        self.assertTrue(session_dir.is_dir())
        data = _json(self.invoke("list_files", {"include_hidden": True, "depth": 3}).content)
        self.assertIn(".secret", data["entries"])
        self.assertIn("visible.txt", data["entries"])
        self.assertFalse(any(".agentloom" in entry for entry in data["entries"]))

    def test_file_symlink_to_outside_is_rejected_or_skipped(self) -> None:
        link = self.root / "link.txt"
        try:
            os.symlink(self.outside_file, link)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"symlink creation unavailable: {exc}")
        outcome = self.invoke("read_file", {"path": "link.txt"})
        self.assertTrue(outcome.is_error)
        self.assertNotIn("TOPSECRET", outcome.content)
        self.assertNotIn("link.txt", _json(self.invoke("list_files", {}).content)["entries"])
        self.assertEqual(_json(self.invoke("search_files", {"pattern": "TOPSECRET"}).content)["matches"], [])
        (self.root / "inside.txt").write_text("inside data", encoding="utf-8")
        os.symlink(self.root / "inside.txt", self.root / "inside-link.txt")
        read_back = _json(self.invoke("read_file", {"path": "inside-link.txt"}).content)
        self.assertIn("inside data", read_back["content"])

    def test_directory_symlink_escape_is_blocked(self) -> None:
        link = self.root / "linkdir"
        try:
            make_directory_link(link, self.outside_dir)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"directory link creation unavailable: {exc}")
        outcome = self.invoke("read_file", {"path": "linkdir/secret.txt"})
        self.assertTrue(outcome.is_error)
        self.assertNotIn("TOPSECRET", outcome.content)
        outcome = self.invoke("write_file", {"path": "linkdir/new.txt", "content": "nope"})
        self.assertTrue(outcome.is_error)
        self.assertFalse((self.outside_dir / "new.txt").exists())
        found = _json(self.invoke("search_files", {"pattern": "TOPSECRET", "include_hidden": True}).content)
        self.assertEqual(found["matches"], [])

    def test_workspace_resolve_root_and_invalid_inputs(self) -> None:
        self.assertEqual(self.ws.resolve(".", allow_root=True), self.root.resolve())
        for raw in ("", "   ", "a\x00b", "."):
            with self.subTest(raw=raw):
                with self.assertRaises(ToolError):
                    self.ws.resolve(raw)
        with self.assertRaises(WorkspaceError):
            Workspace(self.base / "missing")
        with self.assertRaises(WorkspaceError):
            Workspace(self.outside_file)


class FileToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "workspace"
        self.root.mkdir()
        self.ctx, self.ws, self.session, self.config = make_tool_context(self.root)
        self.registry = build_default_registry()
        self.policy = PermissionPolicy("auto")

    def invoke(self, name: str, arguments: dict, ctx=None):
        return self.registry.invoke(name, arguments, ctx or self.ctx, self.policy)

    def test_write_read_round_trip_and_paging(self) -> None:
        outcome = self.invoke("write_file", {"path": "nested/deep/notes.txt", "content": "alpha\nbeta\ngamma\ndelta\n"})
        self.assertFalse(outcome.is_error)
        data = _json(outcome.content)
        self.assertTrue(data["created_dirs"])
        self.assertFalse(data["overwritten"])
        target = self.root / "nested" / "deep" / "notes.txt"
        self.assertEqual(target.read_text(encoding="utf-8"), "alpha\nbeta\ngamma\ndelta\n")
        first = _json(self.invoke("read_file", {"path": "nested/deep/notes.txt", "start_line": 2, "max_lines": 2}).content)
        self.assertEqual((first["start_line"], first["end_line"], first["total_lines"]), (2, 3, 4))
        self.assertTrue(first["has_more"])
        self.assertEqual(len(first["content"].splitlines()), 2)
        self.assertNotIn("alpha", first["content"])
        after_end = _json(self.invoke("read_file", {"path": "nested/deep/notes.txt", "start_line": 99}).content)
        self.assertEqual(after_end["content"], "")
        self.assertIsNone(after_end["end_line"])
        overwrite = _json(self.invoke("write_file", {"path": "nested/deep/notes.txt", "content": "replaced\n"}).content)
        self.assertTrue(overwrite["overwritten"])
        self.assertEqual(target.read_text(encoding="utf-8"), "replaced\n")

    def test_read_empty_file(self) -> None:
        (self.root / "empty.txt").write_text("", encoding="utf-8")
        data = _json(self.invoke("read_file", {"path": "empty.txt"}).content)
        self.assertEqual(data["total_lines"], 0)
        self.assertIsNone(data["end_line"])

    def test_edit_requires_unique_nonempty_exact_match(self) -> None:
        target = self.root / "code.py"
        target.write_text("foo bar foo\n", encoding="utf-8")
        ambiguous = self.invoke("edit_file", {"path": "code.py", "old_string": "foo", "new_string": "x"})
        self.assertTrue(ambiguous.is_error)
        self.assertIn("occurs 2 times", ambiguous.content)
        unique = _json(self.invoke("edit_file", {"path": "code.py", "old_string": "bar", "new_string": "BAZ"}).content)
        self.assertEqual(unique["replacements"], 1)
        replaced_all = _json(
            self.invoke("edit_file", {"path": "code.py", "old_string": "foo", "new_string": "qux", "replace_all": True}).content
        )
        self.assertEqual(replaced_all["replacements"], 2)
        self.assertEqual(target.read_text(encoding="utf-8"), "qux BAZ qux\n")
        self.assertTrue(self.invoke("edit_file", {"path": "code.py", "old_string": "zzz", "new_string": "y"}).is_error)
        self.assertTrue(self.invoke("edit_file", {"path": "code.py", "old_string": "", "new_string": "y"}).is_error)

    def test_read_limits_binary_and_invalid_utf8(self) -> None:
        (self.root / "binary.bin").write_bytes(b"abc\x00def")
        self.assertTrue(self.invoke("read_file", {"path": "binary.bin"}).is_error)
        (self.root / "invalid.txt").write_bytes(b"\xff\xfe\xfa")
        self.assertIn("not valid UTF-8", self.invoke("read_file", {"path": "invalid.txt"}).content)
        (self.root / "large.txt").write_text("0123456789" * 5, encoding="utf-8")
        small_ctx = type(self.ctx)(
            workspace=self.ctx.workspace, session=self.ctx.session,
            config=replace_config(self.config, max_read_bytes=10),
        )
        outcome = self.invoke("read_file", {"path": "large.txt"}, ctx=small_ctx)
        self.assertTrue(outcome.is_error)
        self.assertIn("max_read_bytes=10", outcome.content)
        write_ctx = type(self.ctx)(
            workspace=self.ctx.workspace, session=self.ctx.session,
            config=replace_config(self.config, max_write_chars=5),
        )
        self.assertTrue(self.invoke("write_file", {"path": "too-big.txt", "content": "x" * 20}, ctx=write_ctx).is_error)

    def test_write_size_limit_and_directory_error(self) -> None:
        small_ctx = type(self.ctx)(
            workspace=self.ctx.workspace, session=self.ctx.session,
            config=replace_config(self.config, max_write_chars=5),
        )
        self.assertTrue(self.invoke("write_file", {"path": "big.txt", "content": "123456"}, ctx=small_ctx).is_error)
        self.assertFalse((self.root / "big.txt").exists())
        (self.root / "adir").mkdir()
        self.assertIn("directory", self.invoke("write_file", {"path": "adir", "content": "x"}).content)

    def test_list_files_depth_hidden_and_truncation(self) -> None:
        (self.root / "a.txt").write_text("a", encoding="utf-8")
        (self.root / ".hidden").write_text("h", encoding="utf-8")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "b.txt").write_text("b", encoding="utf-8")
        (self.root / "sub" / ".hidden2").write_text("h", encoding="utf-8")
        shallow = _json(self.invoke("list_files", {"depth": 1}).content)
        self.assertIn("a.txt", shallow["entries"])
        self.assertIn("sub/", shallow["entries"])
        self.assertNotIn("sub/b.txt", shallow["entries"])
        deep = _json(self.invoke("list_files", {"depth": 2, "include_hidden": True}).content)
        self.assertIn("sub/b.txt", deep["entries"])
        self.assertIn("sub/.hidden2", deep["entries"])
        limited = _json(self.invoke("list_files", {"max_entries": 1}).content)
        self.assertEqual(limited["count"], 1)
        self.assertTrue(limited["truncated"])
        self.assertTrue(self.invoke("list_files", {"path": "missing"}).is_error)
        self.assertTrue(self.invoke("list_files", {"path": "a.txt"}).is_error)

    def test_search_files_filters_skips_and_reports(self) -> None:
        (self.root / "src").mkdir()
        (self.root / "src" / "a.py").write_text("needle one\nsecond\ndef needle_again(): pass\n", encoding="utf-8")
        (self.root / "src" / "b.txt").write_text("NEEDLE two\n", encoding="utf-8")
        (self.root / ".hidden").mkdir()
        (self.root / ".hidden" / "secret.py").write_text("needle hidden\n", encoding="utf-8")
        (self.root / "node_modules").mkdir()
        (self.root / "node_modules" / "x.js").write_text("needle dependency\n", encoding="utf-8")
        (self.root / "big.py").write_text("needle " + "x" * 300, encoding="utf-8")
        ctx = type(self.ctx)(
            workspace=self.ctx.workspace, session=self.ctx.session,
            config=replace_config(self.config, max_read_bytes=100),
        )
        found = _json(self.invoke("search_files", {"pattern": "needle", "include_glob": "*.py", "case_sensitive": True}, ctx=ctx).content)
        self.assertEqual([match["file"] for match in found["matches"]], ["src/a.py", "src/a.py"])
        self.assertEqual(found["skipped_large_files"], 1)
        self.assertFalse(found["truncated"])
        insensitive = _json(self.invoke("search_files", {"pattern": "needle", "case_sensitive": False}, ctx=ctx).content)
        self.assertEqual({match["file"] for match in insensitive["matches"]}, {"src/a.py", "src/b.txt"})
        hidden = _json(
            self.invoke(
                "search_files",
                {"pattern": "hidden", "case_sensitive": False, "include_glob": "*.py", "include_hidden": True},
                ctx=ctx,
            ).content
        )
        self.assertIn(".hidden/secret.py", {match["file"] for match in hidden["matches"]})
        limited = _json(self.invoke("search_files", {"pattern": "needle", "max_results": 1}).content)
        self.assertEqual(limited["match_count"], 1)
        self.assertTrue(limited["truncated"])
        self.assertIn("invalid regular expression", self.invoke("search_files", {"pattern": "("}).content)
        self.assertTrue(self.invoke("search_files", {"pattern": "x", "path": "nope"}).is_error)

    def test_registry_has_ten_builtin_schemas_and_strict_validation(self) -> None:
        expected = {
            "list_files", "read_file", "write_file", "edit_file", "search_files",
            "run_shell", "fetch_url", "update_todos", "get_todos", "finish",
        }
        self.assertEqual(set(self.registry.names()), expected)
        self.assertEqual(len(self.registry), 10)
        self.assertTrue(all(entry["function"]["description"] for entry in self.registry.schemas()))
        self.assertIn("missing required property 'content'", self.invoke("write_file", {"path": "x.txt"}).content)
        self.assertIn("unknown property 'surprise'", self.invoke("read_file", {"path": "x.txt", "surprise": True}).content)
        self.assertIn("expected integer", self.invoke("read_file", {"path": "x.txt", "max_lines": "many"}).content)
        self.assertIn("unknown tool", self.invoke("does_not_exist", {}).content)

    def test_schema_validator_handles_nested_constraints(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["a", "b"]},
                "count": {"type": "integer", "minimum": 1, "maximum": 3},
                "items": {
                    "type": "array", "minItems": 1,
                    "items": {
                        "type": "object", "properties": {"name": {"type": "string"}},
                        "required": ["name"], "additionalProperties": False,
                    },
                },
            },
            "required": ["mode"], "additionalProperties": False,
        }
        validate_arguments(schema, {"mode": "a", "count": 2, "items": [{"name": "x"}]})
        for bad in (
            {"mode": "c"}, {"mode": "a", "count": True}, {"mode": "a", "count": 0},
            {"mode": "a", "items": []}, {"mode": "a", "items": [{"name": "x", "extra": 1}]},
            {"mode": "a", "extra": 1},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(Exception):
                    validate_arguments(schema, bad)


if __name__ == "__main__":
    unittest.main()
