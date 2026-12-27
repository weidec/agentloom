from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from agentloom.agent import Agent
from agentloom.config import Config
from agentloom.errors import ProviderProtocolError, UsageError
from agentloom.policy import PermissionPolicy
from agentloom.provider import AssistantTurn
from agentloom.sessions import SessionStore
from agentloom.tools import build_default_registry

from tests.support import (
    ScriptedProvider,
    make_runtime,
    make_tool_call,
    replace_config,
    text_turn,
    tool_turn,
    usage,
)


def serialized_size(messages: list[dict]) -> int:
    return len(json.dumps(messages, ensure_ascii=False, separators=(",", ":")))


class AgentLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "workspace"
        self.root.mkdir()

    def assert_tool_pairing(self, messages: list[dict]) -> None:
        index = 0
        while index < len(messages):
            message = messages[index]
            if message.get("role") == "tool":
                self.fail(f"orphan tool message at index {index}")
            if message.get("role") == "assistant" and message.get("tool_calls"):
                call_ids = [call["id"] for call in message["tool_calls"]]
                following: list[str] = []
                cursor = index + 1
                while cursor < len(messages) and messages[cursor].get("role") == "tool":
                    following.append(messages[cursor]["tool_call_id"])
                    cursor += 1
                self.assertEqual(following, call_ids)
                index = cursor
            else:
                index += 1

    def test_full_loop_write_read_final(self) -> None:
        turns = [
            tool_turn(
                make_tool_call("call_write", "write_file", {"path": "notes/hello.txt", "content": "hello loom\n"}),
                usage_data=usage(11, 7),
            ),
            tool_turn(
                make_tool_call("call_read", "read_file", {"path": "notes/hello.txt"}),
                usage_data=usage(12, 8),
            ),
            text_turn("Created and verified notes/hello.txt.", usage_data=usage(30, 10)),
        ]
        agent, provider, session, workspace, _ = make_runtime(self.root, turns)
        result = agent.run("Create notes/hello.txt and read it back.")
        self.assertTrue(result.ok)
        self.assertEqual(result.final, "Created and verified notes/hello.txt.")
        self.assertEqual(result.steps, 3)
        self.assertEqual((self.root / "notes" / "hello.txt").read_text(encoding="utf-8"), "hello loom\n")
        self.assertEqual([entry["tool"] for entry in result.trace], ["write_file", "read_file"])
        self.assertTrue(all(entry["ok"] for entry in result.trace))
        self.assertEqual(result.usage["calls"], 3)
        self.assertEqual(result.usage["reported_calls"], 3)
        self.assertEqual(result.usage["prompt_tokens"], 53)
        self.assertEqual(result.usage["completion_tokens"], 25)
        self.assertEqual(result.usage["total_tokens"], 78)
        self.assertEqual(len(provider.calls), 3)
        first = provider.calls[0]
        self.assertEqual([m["role"] for m in first["messages"]], ["system", "user"])
        self.assertEqual(len(first["tools"]), 10)
        self.assertIn("finish", {entry["function"]["name"] for entry in first["tools"]})
        second = provider.calls[1]
        self.assertEqual([m["role"] for m in second["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(second["messages"][2]["tool_calls"][0]["id"], "call_write")
        self.assertIn('"ok": true', second["messages"][3]["content"])
        third = provider.calls[2]
        self.assertEqual(
            [m["role"] for m in third["messages"]],
            ["system", "user", "assistant", "tool", "assistant", "tool"],
        )
        read_observation = json.loads(third["messages"][5]["content"])
        self.assertIn("hello loom", read_observation["content"])
        loaded = SessionStore(workspace.root).load(session.id)
        self.assertEqual(loaded.messages, session.messages)
        self.assertEqual(
            [m["role"] for m in loaded.messages],
            ["user", "assistant", "tool", "assistant", "tool", "assistant"],
        )
        self.assertEqual(loaded.usage, result.usage)
        self.assertNotIn("api_key", loaded.path.read_text(encoding="utf-8"))

    def test_plain_text_single_step_and_missing_usage(self) -> None:
        agent, provider, session, _, _ = make_runtime(
            self.root, [AssistantTurn(content="No usage reported.", tool_calls=[], usage=None)]
        )
        result = agent.run("Say something")
        self.assertTrue(result.ok)
        self.assertEqual(result.final, "No usage reported.")
        self.assertEqual(result.steps, 1)
        self.assertEqual(result.trace, [])
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(session.usage["calls"], 1)
        self.assertEqual(session.usage["reported_calls"], 0)

    def test_safe_policy_denial_is_an_observation_and_loop_continues(self) -> None:
        command = "import pathlib; pathlib.Path('should-not-exist.txt').write_text('shell ran')"
        shell_command = f'"{sys.executable}" -c "{command}"' if sys.platform == "win32" else f"'{sys.executable}' -c \"{command}\""
        turns = [
            tool_turn(make_tool_call("call_shell", "run_shell", {"command": shell_command})),
            text_turn("The shell call was denied by safe mode, so I did not run it."),
        ]
        agent, provider, _, _, _ = make_runtime(self.root, turns, config=Config(permission_mode="safe"))
        result = agent.run("Try to run a shell command.")
        self.assertTrue(result.ok)
        self.assertEqual(result.steps, 2)
        entry = result.trace[0]
        self.assertEqual(entry["tool"], "run_shell")
        self.assertFalse(entry["ok"])
        self.assertTrue(entry["denied"])
        self.assertIn("permission denied", entry["error"])
        self.assertFalse((self.root / "should-not-exist.txt").exists())
        follow_up_messages = provider.calls[1]["messages"]
        self.assertEqual(follow_up_messages[-1]["role"], "tool")
        observation = json.loads(follow_up_messages[-1]["content"])
        self.assertTrue(observation["denied"])
        self.assertIn("--permission-mode auto", observation["error"])

    def test_unknown_tool_and_malformed_arguments_return_observations(self) -> None:
        turns = [
            tool_turn(
                make_tool_call("call_unknown", "no_such_tool", {}),
                make_tool_call(
                    "call_bad_args", "write_file",
                    argument_error="function arguments are not valid JSON: Expecting property name",
                    raw_arguments="{bad json",
                ),
            ),
            text_turn("Recovered from both bad calls."),
        ]
        agent, provider, session, _, _ = make_runtime(self.root, turns)
        result = agent.run("Try malformed tools.")
        self.assertTrue(result.ok)
        self.assertEqual(result.steps, 2)
        self.assertEqual([entry["tool"] for entry in result.trace], ["no_such_tool", "write_file"])
        self.assertTrue(all(not entry["ok"] for entry in result.trace))
        self.assertEqual([m["role"] for m in session.messages], ["user", "assistant", "tool", "tool", "assistant"])
        self.assertIn("unknown tool", session.messages[2]["content"])
        self.assertIn("not valid JSON", session.messages[3]["content"])
        self.assertEqual(session.messages[1]["tool_calls"][1]["function"]["arguments"], "{bad json")
        self.assertEqual(len(provider.calls), 2)

    def test_max_steps_executes_last_tools_then_stops_and_resumes(self) -> None:
        config = replace_config(Config(permission_mode="auto"), max_steps=1)
        agent, _, session, workspace, _ = make_runtime(
            self.root,
            [tool_turn(make_tool_call("c1", "write_file", {"path": "step.txt", "content": "first"}))],
            config=config,
        )
        result = agent.run("Write the file and then summarize.")
        self.assertFalse(result.ok)
        self.assertEqual(result.status, "max_steps")
        self.assertIsNone(result.final)
        self.assertEqual(result.steps, 1)
        self.assertEqual((self.root / "step.txt").read_text(encoding="utf-8"), "first")
        self.assertEqual([m["role"] for m in session.messages], ["user", "assistant", "tool"])
        loaded = SessionStore(workspace.root).load(session.id)
        provider2 = ScriptedProvider([text_turn("Finished after resume.", usage_data=usage(20, 5))])
        config2 = replace_config(config, max_steps=2)
        agent2 = Agent(
            provider=provider2,  # type: ignore[arg-type]
            registry=build_default_registry(),
            policy=PermissionPolicy(config2.permission_mode, config2.allow, config2.deny),
            session=loaded, workspace=workspace, config=config2,
        )
        resumed = agent2.run(None)
        self.assertTrue(resumed.ok)
        self.assertEqual(resumed.final, "Finished after resume.")
        self.assertEqual(resumed.session_id, session.id)
        self.assertEqual(
            [m["role"] for m in provider2.calls[0]["messages"]],
            ["system", "user", "assistant", "tool"],
        )
        self.assertEqual(resumed.usage["calls"], 2)
        self.assertEqual(resumed.usage["prompt_tokens"], 11 + 20)
        self.assertEqual(SessionStore(workspace.root).load(session.id).usage["calls"], 2)
        with self.assertRaises(UsageError):
            agent2.run(None)

    def test_finish_ends_run_skips_later_calls_and_is_not_truncated(self) -> None:
        config = replace_config(Config(permission_mode="auto"), max_output_chars=64)
        long_answer = "ANSWER-" + "Z" * 500
        turns = [
            tool_turn(
                make_tool_call("finish_1", "finish", {"answer": long_answer}),
                make_tool_call("after_finish", "write_file", {"path": "should-not-exist.txt", "content": "x"}),
            )
        ]
        agent, provider, session, _, _ = make_runtime(self.root, turns, config=config)
        result = agent.run("Finish now.")
        self.assertEqual(result.final, long_answer)
        self.assertEqual(result.steps, 1)
        self.assertEqual(len(provider.calls), 1)
        self.assertFalse((self.root / "should-not-exist.txt").exists())
        self.assertEqual(len(result.trace), 1)
        self.assertTrue(result.trace[0]["terminal"])
        self.assertFalse(result.trace[0]["truncated"])
        self.assertEqual([m["role"] for m in session.messages], ["user", "assistant", "tool", "tool"])
        self.assertEqual(session.messages[2]["content"], long_answer)
        skipped = json.loads(session.messages[3]["content"])
        self.assertTrue(skipped["skipped"])
        self.assertEqual(session.messages[3]["tool_call_id"], "after_finish")

    def test_tool_output_is_bounded_in_transcript_and_request(self) -> None:
        config = replace_config(Config(permission_mode="auto"), max_output_chars=250)
        payload = "BOUNDED_PAYLOAD_START-" + "x" * 1800 + "-BOUNDED_PAYLOAD_END"
        turns = [
            tool_turn(make_tool_call("w1", "write_file", {"path": "big.txt", "content": payload})),
            tool_turn(make_tool_call("r1", "read_file", {"path": "big.txt"})),
            text_turn("Read it."),
        ]
        agent, provider, session, _, _ = make_runtime(self.root, turns, config=config)
        result = agent.run("Write and read a big file.")
        self.assertTrue(result.ok)
        self.assertEqual((self.root / "big.txt").read_text(encoding="utf-8"), payload)
        self.assertFalse(result.trace[0]["truncated"])
        self.assertTrue(result.trace[1]["truncated"])
        read_observation = session.messages[4]["content"]
        self.assertLessEqual(len(read_observation), 250)
        self.assertEqual(len(provider.calls[2]["messages"][-1]["content"]), len(read_observation))
        self.assertIn("AgentLoom truncated", read_observation)
        self.assertNotIn("BOUNDED_PAYLOAD_START-", read_observation)
        loaded = SessionStore(self.root).load(session.id)
        self.assertIn(payload, loaded.messages[1]["tool_calls"][0]["function"]["arguments"])

    def test_todos_survive_resume_and_are_visible_to_the_model(self) -> None:
        notes = [
            {"content": "inspect", "status": "completed"},
            {"content": "edit", "status": "in_progress"},
        ]
        agent, _, session, workspace, _ = make_runtime(
            self.root,
            [
                tool_turn(make_tool_call("todo_1", "update_todos", {"todos": notes, "note": "plan-note-42"})),
                text_turn("Plan stored."),
            ],
        )
        self.assertTrue(agent.run("Make a plan.").ok)
        loaded = SessionStore(workspace.root).load(session.id)
        self.assertEqual(loaded.todos, notes)
        self.assertEqual(loaded.todo_note, "plan-note-42")
        provider2 = ScriptedProvider(
            [tool_turn(make_tool_call("todo_get", "get_todos", {})), text_turn("I recalled the plan.")]
        )
        agent2 = Agent(
            provider=provider2,  # type: ignore[arg-type]
            registry=build_default_registry(), policy=PermissionPolicy("safe"),
            session=loaded, workspace=workspace, config=Config(permission_mode="safe"),
        )
        resumed = agent2.run("What was the plan?")
        self.assertTrue(resumed.ok)
        recalled = json.loads(provider2.calls[1]["messages"][-1]["content"])
        self.assertEqual(recalled["todos"], notes)
        self.assertEqual(recalled["note"], "plan-note-42")

    def test_dangling_tool_call_from_a_crash_is_repaired_before_resume(self) -> None:
        workspace = make_runtime(self.root, [text_turn("unused")])[3]
        store = SessionStore(workspace.root)
        session = store.create(task="crash recovery")
        session.append_message({"role": "user", "content": "do the thing"})
        session.append_message(
            {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "lost_call", "type": "function", "function": {"name": "get_todos", "arguments": "{}"}}],
            }
        )
        loaded = store.load(session.id)
        provider = ScriptedProvider([text_turn("Recovered and continued.")])
        agent = Agent(
            provider=provider,  # type: ignore[arg-type]
            registry=build_default_registry(), policy=PermissionPolicy("auto"),
            session=loaded, workspace=workspace, config=Config(permission_mode="auto"),
        )
        result = agent.run(None)
        self.assertTrue(result.ok)
        request_messages = provider.calls[0]["messages"]
        self.assertEqual([m["role"] for m in request_messages], ["system", "user", "assistant", "tool"])
        repaired = json.loads(request_messages[-1]["content"])
        self.assertTrue(repaired["interrupted"])
        self.assertEqual(request_messages[-1]["tool_call_id"], "lost_call")
        reloaded = SessionStore(workspace.root).load(session.id)
        self.assertEqual([m["role"] for m in reloaded.messages], ["user", "assistant", "tool", "assistant"])

    def test_new_session_requires_a_nonblank_prompt(self) -> None:
        agent, provider, session, _, _ = make_runtime(self.root, [])
        with self.assertRaises(UsageError):
            agent.run("   ")
        with self.assertRaises(UsageError):
            agent.run(None)
        self.assertEqual(session.messages, [])
        self.assertEqual(provider.calls, [])


class AgentContextAndFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "workspace"
        self.root.mkdir()

    def test_context_compaction_drops_whole_units_and_keeps_full_session(self) -> None:
        config = replace_config(Config(permission_mode="auto"), max_context_chars=6000)
        old_payload = "OLD_WRITE_PAYLOAD_MARKER " + "W" * 2400
        read_payload = "READ_RESULT_MARKER " + "R" * 2000
        (self.root / "read-big.txt").write_text(read_payload, encoding="utf-8")
        turns = [
            tool_turn(make_tool_call("w1", "write_file", {"path": "old.txt", "content": old_payload})),
            tool_turn(make_tool_call("r1", "read_file", {"path": "read-big.txt"})),
            text_turn("Context-compacted final answer."),
        ]
        agent, provider, session, workspace, _ = make_runtime(self.root, turns, config=config)
        events: list[tuple[str, dict]] = []
        agent.on_event = lambda name, data: events.append((name, dict(data)))
        result = agent.run("ORIGINAL_TASK_MARKER: write old.txt, read read-big.txt, then answer.")
        self.assertTrue(result.ok)
        self.assertEqual(len(provider.calls), 3)
        self.assertLessEqual(serialized_size(provider.calls[0]["messages"]), 6000)
        self.assertLessEqual(serialized_size(provider.calls[1]["messages"]), 6000)
        third = provider.calls[2]["messages"]
        self.assertLessEqual(serialized_size(third), 6000)
        self.assertEqual(third[0]["role"], "system")
        self.assertIn("[AgentLoom context note]", third[0]["content"])
        self.assertIn("max_context_chars=6000", third[0]["content"])
        self.assertIn("Omitted user request(s)", third[0]["content"])
        self.assertIn("write_file", third[0]["content"])
        self.assertNotIn(old_payload[:40], json.dumps(third, ensure_ascii=False))
        self.assertIn(read_payload, json.dumps(third, ensure_ascii=False))
        self.assertEqual([m["role"] for m in third], ["system", "assistant", "tool"])
        AgentLoopTests.assert_tool_pairing(self, third)
        self.assertTrue(any(name == "compaction" for name, _ in events))
        loaded = SessionStore(workspace.root).load(session.id)
        self.assertEqual(len(loaded.messages), 6)
        self.assertTrue(loaded.messages[0]["content"].startswith("ORIGINAL_TASK_MARKER"))
        self.assertIn(old_payload, loaded.messages[1]["tool_calls"][0]["function"]["arguments"])
        self.assertIn(read_payload, loaded.messages[4]["content"])

    def test_compaction_clips_oversized_newest_unit_for_the_request_only(self) -> None:
        config = replace_config(Config(permission_mode="auto"), max_context_chars=3000)
        prompt = "BEGIN_USER_MARKER " + "Q" * 5000 + " END_USER_MARKER"
        agent, provider, session, workspace, _ = make_runtime(self.root, [text_turn("Short answer.")], config=config)
        result = agent.run(prompt)
        self.assertTrue(result.ok)
        request = provider.calls[0]["messages"]
        self.assertLessEqual(serialized_size(request), 3000)
        self.assertEqual([m["role"] for m in request], ["system", "user"])
        self.assertLess(len(request[1]["content"]), len(prompt))
        self.assertIn("BEGIN_USER_MARKER", request[1]["content"])
        self.assertIn("AgentLoom truncated", request[1]["content"])
        self.assertEqual(session.messages[0]["content"], prompt)
        self.assertEqual(SessionStore(workspace.root).load(session.id).messages[0]["content"], prompt)

    def test_json_tool_mode_end_to_end(self) -> None:
        config = replace_config(Config(permission_mode="auto"), tool_mode="json")
        turns = [
            text_turn(
                json.dumps({"tool_calls": [{"name": "write_file", "arguments": {"path": "json-mode.txt", "content": "from fallback"}}]}),
                usage_data=usage(21, 9),
            ),
            text_turn(json.dumps({"answer": "JSON fallback completed."}), usage_data=usage(31, 4)),
        ]
        agent, provider, session, _, _ = make_runtime(self.root, turns, config=config)
        result = agent.run("Use the JSON protocol.")
        self.assertTrue(result.ok)
        self.assertEqual(result.final, "JSON fallback completed.")
        self.assertEqual((self.root / "json-mode.txt").read_text(encoding="utf-8"), "from fallback")
        self.assertEqual([entry["tool"] for entry in result.trace], ["write_file"])
        self.assertEqual(result.usage["prompt_tokens"], 52)
        self.assertIsNone(provider.calls[0]["tools"])
        self.assertIn("JSON tool protocol", provider.calls[0]["messages"][0]["content"])
        self.assertEqual(provider.calls[1]["messages"][-1]["role"], "tool")
        self.assertEqual(session.messages[-1]["content"], "JSON fallback completed.")

    def test_auto_mode_opportunistic_fallback_and_literal_json_final(self) -> None:
        envelope = json.dumps({"tool_calls": [{"name": "read_file", "arguments": {"path": "input.txt"}}]})
        (self.root / "input.txt").write_text("auto fallback input", encoding="utf-8")
        config = replace_config(Config(permission_mode="auto"), tool_mode="auto")
        agent, provider, _, _, _ = make_runtime(self.root, [text_turn(envelope), text_turn("Auto fallback worked.")], config=config)
        result = agent.run("Read input.txt.")
        self.assertTrue(result.ok)
        self.assertEqual(result.trace[0]["tool"], "read_file")
        self.assertIsNotNone(provider.calls[0]["tools"])
        self.assertIn("auto fallback input", provider.calls[1]["messages"][-1]["content"])
        literal = '{"answer":"this is just literal final JSON"}'
        agent2, _, _, _, _ = make_runtime(self.root, [text_turn(literal)], config=config)
        result2 = agent2.run("Return JSON literally.")
        self.assertEqual(result2.final, literal)
        self.assertEqual(result2.trace, [])

    def test_json_mode_malformed_envelope_fails_after_usage_and_can_resume(self) -> None:
        config = replace_config(Config(permission_mode="auto"), tool_mode="json")
        agent, _, session, workspace, _ = make_runtime(self.root, [text_turn("not a JSON envelope")], config=config)
        with self.assertRaises(ProviderProtocolError):
            agent.run("Try JSON.")
        self.assertEqual([m["role"] for m in session.messages], ["user"])
        loaded = SessionStore(workspace.root).load(session.id)
        self.assertEqual(loaded.usage["calls"], 1)
        self.assertEqual(loaded.usage["total_tokens"], 18)
        provider2 = ScriptedProvider([text_turn('{"answer":"Recovered in strict mode."}')])
        agent2 = Agent(
            provider=provider2,  # type: ignore[arg-type]
            registry=build_default_registry(), policy=PermissionPolicy("auto"),
            session=loaded, workspace=workspace, config=config,
        )
        resumed = agent2.run(None)
        self.assertTrue(resumed.ok)
        self.assertEqual(resumed.final, "Recovered in strict mode.")
        self.assertEqual(resumed.usage["calls"], 2)

    def test_project_instructions_are_loaded(self) -> None:
        (self.root / "AGENTLOOM.md").write_text("PROJECT RULE: answer in haiku.", encoding="utf-8")
        agent, provider, _, _, _ = make_runtime(self.root, [text_turn("done")])
        agent.run("hello")
        system = provider.calls[0]["messages"][0]["content"]
        self.assertIn("Project instructions from AGENTLOOM.md", system)
        self.assertIn("PROJECT RULE: answer in haiku.", system)


if __name__ == "__main__":
    unittest.main()
