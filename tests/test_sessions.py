from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from agentloom.errors import SessionError
from agentloom.sessions import SESSION_ID_RE, SessionStore, new_usage, normalise_usage

from tests.support import usage


def assistant_tool_message(*call_ids: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "get_todos", "arguments": "{}"},
            }
            for call_id in call_ids
        ],
    }


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "workspace"
        self.root.mkdir()
        self.store = SessionStore(self.root)

    def test_create_append_reload_round_trip(self) -> None:
        session = self.store.create(task="Build a widget", model="mock-model")
        self.assertRegex(session.id, SESSION_ID_RE)
        self.assertEqual(session.path.parent, self.root.resolve() / ".agentloom" / "sessions")
        session.append_message({"role": "user", "content": "Please write a file"})
        session.append_message(assistant_tool_message("call_1"))
        session.append_message({"role": "tool", "tool_call_id": "call_1", "content": '{"ok":true}'})
        session.append_message({"role": "assistant", "content": "Done."})
        session.set_todos(
            [{"content": "write file", "status": "completed"}, {"content": "verify", "status": "in_progress"}],
            "waiting for review",
        )
        session.record_usage(usage(11, 7))
        session.record_usage(None)

        loaded = self.store.load(session.id)
        self.assertEqual(loaded.task, "Build a widget")
        self.assertEqual(loaded.model, "mock-model")
        self.assertEqual(loaded.messages, session.messages)
        self.assertEqual(loaded.todos, session.todos)
        self.assertEqual(loaded.todo_note, "waiting for review")
        self.assertEqual(loaded.usage["calls"], 2)
        self.assertEqual(loaded.usage["reported_calls"], 1)
        self.assertEqual(loaded.usage["total_tokens"], 18)
        loaded.record_usage({"prompt_tokens": 3, "completion_tokens": 4})
        again = self.store.load(session.id)
        self.assertEqual(again.usage["calls"], 3)
        self.assertEqual(again.usage["reported_calls"], 2)
        self.assertEqual(again.usage["total_tokens"], 25)

    def test_usage_normalization(self) -> None:
        self.assertEqual(
            normalise_usage(None),
            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reported": False},
        )
        missing_total = normalise_usage({"prompt_tokens": 4, "completion_tokens": 6})
        self.assertEqual(missing_total["total_tokens"], 10)
        self.assertTrue(missing_total["reported"])
        self.assertFalse(
            normalise_usage({"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10, "reported": False})["reported"]
        )
        self.assertEqual(new_usage()["calls"], 0)

    def test_latest_uses_modification_time(self) -> None:
        first = self.store.create(task="first")
        second = self.store.create(task="second")
        self.assertEqual(self.store.latest().id, second.id)
        now = 1_800_000_000_000_000_000
        os.utime(first.path, ns=(now + 10_000_000_000, now + 10_000_000_000))
        os.utime(second.path, ns=(now, now))
        self.assertEqual(self.store.latest().id, first.id)

    def test_latest_without_sessions_is_a_clear_error(self) -> None:
        with self.assertRaises(SessionError) as caught:
            self.store.latest()
        self.assertIn("no saved sessions", str(caught.exception))

    def test_session_ids_are_strictly_validated(self) -> None:
        for bad in ("../escape", "a/b", "..", "", "20260101-120000-DEADBEEF", "x" * 80):
            with self.subTest(bad=bad):
                with self.assertRaises(SessionError):
                    self.store.load(bad)
                self.assertFalse(self.store.exists(bad))
        with self.assertRaises(SessionError):
            self.store.load("20260101-120000-deadbeef")

    def test_malformed_session_files_raise_clear_errors(self) -> None:
        self.store.directory.mkdir(parents=True, exist_ok=True)
        sid = "20260101-120000-deadbeef"
        path = self.store.directory / f"{sid}.jsonl"
        path.write_text("{broken json\n", encoding="utf-8")
        with self.assertRaises(SessionError) as caught:
            self.store.load(sid)
        self.assertIn("invalid JSON", str(caught.exception))
        path.write_text(json.dumps({"type": "not-session"}) + "\n", encoding="utf-8")
        with self.assertRaises(SessionError):
            self.store.load(sid)
        path.write_text(json.dumps({"type": "session", "version": 999, "id": sid}) + "\n", encoding="utf-8")
        with self.assertRaises(SessionError) as caught:
            self.store.load(sid)
        self.assertIn("unsupported session version", str(caught.exception))
        path.write_text(
            json.dumps({"type": "session", "version": 1, "id": "20260101-120000-00000000"}) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(SessionError) as caught:
            self.store.load(sid)
        self.assertIn("id mismatch", str(caught.exception))
        path.write_text("", encoding="utf-8")
        with self.assertRaises(SessionError):
            self.store.load(sid)

    def test_repair_incomplete_tail_persists_error_observations(self) -> None:
        session = self.store.create(task="repair")
        session.append_message({"role": "user", "content": "go"})
        session.append_message(assistant_tool_message("a", "b", "c"))
        session.append_message({"role": "tool", "tool_call_id": "a", "content": '{"ok":true}'})
        self.assertEqual(session.repair_incomplete_tail(), ["b", "c"])
        self.assertEqual(session.repair_incomplete_tail(), [])
        reloaded = self.store.load(session.id)
        self.assertEqual(len(reloaded.messages), 5)
        self.assertEqual([m["role"] for m in reloaded.messages], ["user", "assistant", "tool", "tool", "tool"])
        self.assertEqual([m["tool_call_id"] for m in reloaded.messages[2:]], ["a", "b", "c"])
        for message in reloaded.messages[3:]:
            data = json.loads(message["content"])
            self.assertFalse(data["ok"])
            self.assertTrue(data["interrupted"])

    def test_repair_does_nothing_for_complete_or_plain_tails(self) -> None:
        session = self.store.create(task="no repair")
        self.assertEqual(session.repair_incomplete_tail(), [])
        session.append_message({"role": "user", "content": "hello"})
        self.assertEqual(session.repair_incomplete_tail(), [])
        session.append_message(assistant_tool_message("x"))
        session.append_message({"role": "tool", "tool_call_id": "x", "content": "{}"})
        session.append_message({"role": "assistant", "content": "final"})
        before = len(session.messages)
        self.assertEqual(session.repair_incomplete_tail(), [])
        self.assertEqual(len(session.messages), before)

    def test_unknown_event_types_are_ignored_for_forward_compatibility(self) -> None:
        session = self.store.create(task="compat")
        session.append_message({"role": "user", "content": "hello"})
        with session.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "future_event", "payload": {"x": 1}}) + "\n")
        reloaded = self.store.load(session.id)
        self.assertEqual(reloaded.messages[0]["content"], "hello")


if __name__ == "__main__":
    unittest.main()
