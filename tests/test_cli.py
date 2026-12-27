from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentloom import __version__

from tests.support import (
    MOCK_KEY,
    MockOpenAIServer,
    chat_reply,
    native_call,
    run_cli,
    usage,
)
from tests.test_runtime_tools import WRITE_MARKER_PLUGIN


def session_files(workspace: Path) -> list[Path]:
    return sorted((workspace / ".agentloom" / "sessions").glob("*.jsonl"))


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.workspace = self.base / "workspace"
        self.workspace.mkdir()
        self.home = self.base / "home"
        self.home.mkdir()

    def run_cli(self, args: list[str], **kwargs):
        return run_cli(args, home=self.home, **kwargs)

    def provider_args(self, server: MockOpenAIServer, *, workspace: Path | None = None, permission: str = "auto") -> list[str]:
        return [
            "--workspace", str(workspace or self.workspace),
            "--base-url", server.base_url, "--model", "mock-model",
            "--api-key", MOCK_KEY, "--permission-mode", permission,
        ]

    def parse_stdout_json(self, process) -> dict:
        self.assertTrue(process.stdout.strip(), f"stdout was empty; stderr={process.stderr!r}")
        try:
            return json.loads(process.stdout)
        except json.JSONDecodeError as exc:
            self.fail(f"stdout was not one JSON object: {exc}\nstdout={process.stdout!r}\nstderr={process.stderr!r}")

    def test_end_to_end_native_tool_loop_with_mock_provider(self) -> None:
        responses = [
            chat_reply(
                content=None,
                tool_calls=[native_call("call_write", "write_file", {"path": "notes.txt", "content": "alpha\nbeta\n"})],
                usage_data=usage(10, 4), finish_reason="tool_calls",
            ),
            chat_reply(
                content=None,
                tool_calls=[native_call("call_read", "read_file", {"path": "notes.txt"})],
                usage_data=usage(20, 5), finish_reason="tool_calls",
            ),
            chat_reply(content="Wrote and verified notes.txt.", usage_data=usage(30, 6), finish_reason="stop"),
        ]
        with MockOpenAIServer(responses) as server:
            process = self.run_cli(
                [*self.provider_args(server), "--json", "Create notes.txt using tools, read it back, then answer."]
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(process.stderr, "")
            payload = self.parse_stdout_json(process)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["final"], "Wrote and verified notes.txt.")
            self.assertEqual(payload["steps"], 3)
            self.assertEqual([entry["tool"] for entry in payload["tool_calls"]], ["write_file", "read_file"])
            self.assertTrue(all(entry["ok"] and not entry["denied"] for entry in payload["tool_calls"]))
            self.assertEqual(payload["usage"]["calls"], 3)
            self.assertEqual(payload["usage"]["prompt_tokens"], 60)
            self.assertEqual(payload["usage"]["completion_tokens"], 15)
            self.assertEqual(payload["usage"]["total_tokens"], 75)
            session_id = payload["session_id"]
            self.assertRegex(session_id, r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$")
            self.assertEqual((self.workspace / "notes.txt").read_text(encoding="utf-8"), "alpha\nbeta\n")

            self.assertEqual(len(server.requests), 3)
            for request in server.requests:
                self.assertEqual(request["path"], "/v1/chat/completions")
                self.assertEqual(request["headers"]["authorization"], f"Bearer {MOCK_KEY}")
                self.assertEqual(request["body"]["model"], "mock-model")
                self.assertIs(request["body"]["stream"], False)
                self.assertEqual(len(request["body"]["tools"]), 10)
                self.assertEqual(request["body"]["tool_choice"], "auto")
            first_messages = server.requests[0]["body"]["messages"]
            self.assertEqual([m["role"] for m in first_messages], ["system", "user"])
            self.assertEqual(first_messages[1]["content"], "Create notes.txt using tools, read it back, then answer.")
            second_messages = server.requests[1]["body"]["messages"]
            self.assertEqual([m["role"] for m in second_messages], ["system", "user", "assistant", "tool"])
            self.assertEqual(second_messages[2]["tool_calls"][0]["id"], "call_write")
            self.assertEqual(second_messages[3]["tool_call_id"], "call_write")
            self.assertTrue(json.loads(second_messages[3]["content"])["ok"])
            third_messages = server.requests[2]["body"]["messages"]
            self.assertEqual(
                [m["role"] for m in third_messages],
                ["system", "user", "assistant", "tool", "assistant", "tool"],
            )
            read_observation = json.loads(third_messages[5]["content"])
            self.assertIn("alpha", read_observation["content"])
            self.assertIn("beta", read_observation["content"])

        files = session_files(self.workspace)
        self.assertEqual([path.stem for path in files], [session_id])
        transcript = files[0].read_text(encoding="utf-8")
        events = [json.loads(line) for line in transcript.splitlines()]
        self.assertEqual(events[0]["type"], "session")
        self.assertEqual(events[0]["id"], session_id)
        self.assertEqual(events[0]["model"], "mock-model")
        self.assertIn("Wrote and verified notes.txt.", transcript)
        for output in (process.stdout, process.stderr, transcript):
            self.assertNotIn(MOCK_KEY, output)
        self.assertNotIn("api_key", transcript)

    def test_text_mode_prints_progress_and_usage_to_stderr_only(self) -> None:
        responses = [
            chat_reply(
                content=None,
                tool_calls=[native_call("w1", "write_file", {"path": "text-mode.txt", "content": "text mode"})],
                finish_reason="tool_calls",
            ),
            chat_reply(content="Text mode finished.", finish_reason="stop"),
            chat_reply(
                content=None,
                tool_calls=[native_call("w2", "write_file", {"path": "allowed.txt", "content": "allowed by flag"})],
                finish_reason="tool_calls",
            ),
            chat_reply(content="Allowed flag finished.", finish_reason="stop"),
        ]
        with MockOpenAIServer(responses) as server:
            process = self.run_cli([*self.provider_args(server), "Write via text mode."])
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(process.stdout.strip(), "Text mode finished.")
            self.assertNotIn("[step 1]", process.stdout)
            self.assertIn("[step 1] write_file(", process.stderr)
            self.assertIn("-> ok", process.stderr)
            self.assertIn("[usage]", process.stderr)
            self.assertIn("total_tokens=36", process.stderr)
            self.assertIn("model_calls=2", process.stderr)
            self.assertEqual((self.workspace / "text-mode.txt").read_text(encoding="utf-8"), "text mode")
            for output in (process.stdout, process.stderr):
                self.assertNotIn(MOCK_KEY, output)

            allowed = self.run_cli(
                [
                    "--workspace", str(self.workspace), "--base-url", server.base_url,
                    "--model", "mock-model", "--api-key-env", "", "--allow", "write_file",
                    "--json", "Write allowed.txt.",
                ]
            )
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
            allowed_payload = self.parse_stdout_json(allowed)
            self.assertTrue(allowed_payload["ok"])
            self.assertTrue(allowed_payload["tool_calls"][0]["ok"])
            self.assertEqual((self.workspace / "allowed.txt").read_text(encoding="utf-8"), "allowed by flag")
            self.assertNotIn("authorization", server.requests[-1]["headers"])

    def test_safe_mode_denies_tool_call_and_the_run_still_completes(self) -> None:
        responses = [
            chat_reply(
                content=None,
                tool_calls=[native_call("denied_write", "write_file", {"path": "denied.txt", "content": "nope"})],
                finish_reason="tool_calls",
            ),
            chat_reply(content="The write was denied by the permission policy.", finish_reason="stop"),
        ]
        with MockOpenAIServer(responses) as server:
            process = self.run_cli(
                [*self.provider_args(server, permission="safe"), "--json", "Try to write denied.txt."]
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            payload = self.parse_stdout_json(process)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["tool_calls"][0]["tool"], "write_file")
            self.assertFalse(payload["tool_calls"][0]["ok"])
            self.assertTrue(payload["tool_calls"][0]["denied"])
            self.assertIn("permission denied", payload["tool_calls"][0]["error"])
            self.assertFalse((self.workspace / "denied.txt").exists())
            self.assertEqual(len(server.requests), 2)
            observation = json.loads(server.requests[1]["body"]["messages"][-1]["content"])
            self.assertTrue(observation["denied"])
            self.assertIn("--permission-mode auto", observation["error"])

    def test_max_steps_exit_code_and_resume_without_new_prompt(self) -> None:
        responses = [
            chat_reply(
                content=None,
                tool_calls=[native_call("w1", "write_file", {"path": "step.txt", "content": "step one"})],
                finish_reason="tool_calls",
            ),
            chat_reply(content="Resumed and finished.", usage_data=usage(25, 5), finish_reason="stop"),
        ]
        with MockOpenAIServer(responses) as server:
            first = self.run_cli(
                [*self.provider_args(server), "--max-steps", "1", "--json", "Write step.txt and then report."]
            )
            self.assertEqual(first.returncode, 4, first.stderr)
            first_payload = self.parse_stdout_json(first)
            self.assertFalse(first_payload["ok"])
            self.assertEqual(first_payload["status"], "max_steps")
            self.assertIsNone(first_payload["final"])
            self.assertEqual(first_payload["steps"], 1)
            self.assertEqual(first_payload["error"]["type"], "MaxStepsReached")
            self.assertEqual(first_payload["tool_calls"][0]["tool"], "write_file")
            self.assertEqual((self.workspace / "step.txt").read_text(encoding="utf-8"), "step one")
            session_id = first_payload["session_id"]
            self.assertEqual(session_id, session_files(self.workspace)[0].stem)
            self.assertEqual(len(server.requests), 1)

            second = self.run_cli(
                [*self.provider_args(server), "--resume", session_id, "--max-steps", "2", "--json"]
            )
            self.assertEqual(second.returncode, 0, second.stderr)
            second_payload = self.parse_stdout_json(second)
            self.assertTrue(second_payload["ok"])
            self.assertEqual(second_payload["session_id"], session_id)
            self.assertEqual(second_payload["final"], "Resumed and finished.")
            self.assertEqual(second_payload["steps"], 1)
            self.assertEqual(second_payload["usage"]["calls"], 2)
            self.assertEqual(second_payload["usage"]["prompt_tokens"], 11 + 25)
            self.assertEqual(second_payload["usage"]["total_tokens"], 18 + 30)
            self.assertEqual(len(server.requests), 2)
            second_request = server.requests[1]["body"]["messages"]
            self.assertEqual([m["role"] for m in second_request], ["system", "user", "assistant", "tool"])
            self.assertEqual(second_request[-1]["tool_call_id"], "w1")
            self.assertEqual(len(session_files(self.workspace)), 1)

    def test_continue_uses_latest_session_and_appends_follow_up(self) -> None:
        responses = [
            chat_reply(content="First answer.", finish_reason="stop"),
            chat_reply(content="Second answer.", finish_reason="stop"),
        ]
        with MockOpenAIServer(responses) as server:
            first = self.run_cli([*self.provider_args(server), "--json", "First question."])
            self.assertEqual(first.returncode, 0, first.stderr)
            session_id = self.parse_stdout_json(first)["session_id"]
            second = self.run_cli([*self.provider_args(server), "--continue", "--json", "Follow-up question."])
            self.assertEqual(second.returncode, 0, second.stderr)
            second_payload = self.parse_stdout_json(second)
            self.assertEqual(second_payload["session_id"], session_id)
            self.assertEqual(second_payload["final"], "Second answer.")
            self.assertEqual(second_payload["steps"], 1)
            self.assertEqual(len(server.requests), 2)
            second_messages = server.requests[1]["body"]["messages"]
            self.assertEqual([m["role"] for m in second_messages], ["system", "user", "assistant", "user"])
            self.assertEqual(second_messages[1]["content"], "First question.")
            self.assertEqual(second_messages[2]["content"], "First answer.")
            self.assertEqual(second_messages[3]["content"], "Follow-up question.")

            third = self.run_cli([*self.provider_args(server), "--continue", "--json"])
            self.assertEqual(third.returncode, 2, third.stderr)
            third_payload = self.parse_stdout_json(third)
            self.assertFalse(third_payload["ok"])
            self.assertEqual(third_payload["error"]["type"], "UsageError")
            self.assertIn("no pending work", third_payload["error"]["message"])
            self.assertEqual(third_payload["session_id"], session_id)
            self.assertEqual(len(server.requests), 2)
            self.assertEqual(len(session_files(self.workspace)), 1)

    def test_provider_http_and_protocol_errors_exit_3_with_clean_json(self) -> None:
        scenarios = [
            ("http401", [(401, {"error": {"message": f"provider rejected key {MOCK_KEY}"}}, {})], "ProviderHTTPError", "HTTP 401"),
            ("badjson", [b"this is not a JSON response"], "ProviderProtocolError", "not valid JSON"),
            ("nochoices", [{"choices": []}], "ProviderProtocolError", "no choices"),
        ]
        for name, responses, error_type, message_fragment in scenarios:
            with self.subTest(name=name):
                workspace = self.base / f"workspace_{name}"
                workspace.mkdir()
                with MockOpenAIServer(responses) as server:
                    process = self.run_cli([*self.provider_args(server, workspace=workspace), "--json", "Trigger an error."])
                    self.assertEqual(process.returncode, 3, process.stderr)
                    self.assertEqual(len(server.requests), 1)
                    payload = self.parse_stdout_json(process)
                    self.assertFalse(payload["ok"])
                    self.assertEqual(payload["status"], "error")
                    self.assertEqual(payload["error"]["type"], error_type)
                    self.assertIn(message_fragment, payload["error"]["message"])
                    self.assertRegex(payload["session_id"], r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$")
                    self.assertEqual(payload["usage"]["calls"], 0)
                    self.assertNotIn(MOCK_KEY, process.stdout)
                    self.assertNotIn(MOCK_KEY, process.stderr)
                    for path in session_files(workspace):
                        self.assertNotIn(MOCK_KEY, path.read_text(encoding="utf-8"))

    def test_stdin_prompt_and_no_auth_when_api_key_env_is_empty(self) -> None:
        with MockOpenAIServer([chat_reply(content="Read from stdin.", finish_reason="stop")]) as server:
            process = self.run_cli(
                [
                    "--workspace", str(self.workspace), "--base-url", server.base_url,
                    "--model", "mock-model", "--api-key-env", "", "--permission-mode", "auto",
                    "--json", "-",
                ],
                input_text="Hello via stdin.",
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            payload = self.parse_stdout_json(process)
            self.assertEqual(payload["final"], "Read from stdin.")
            request = server.requests[0]
            self.assertNotIn("authorization", request["headers"])
            self.assertEqual(request["body"]["messages"][1]["content"], "Hello via stdin.")

    def test_profile_config_plugin_and_env_key_resolution(self) -> None:
        state_dir = self.workspace / ".agentloom"
        plugin_dir = state_dir / "plugins"
        plugin_dir.mkdir(parents=True)
        (plugin_dir / "marker.py").write_text(WRITE_MARKER_PLUGIN, encoding="utf-8")
        config = {
            "base_url": "https://configured.invalid/v1",
            "model": "config-model",
            "api_key_env": "MOCK_PROVIDER_KEY",
            "plugin_dirs": ["plugins"],
            "permission_mode": "safe",
            "profiles": {
                "yolo": {"permission_mode": "auto"},
                "fast": {"extends": "yolo", "temperature": 0.1},
            },
        }
        (state_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        responses = [
            chat_reply(
                content=None,
                tool_calls=[native_call("p1", "write_marker", {"text": "marker-via-plugin"})],
                finish_reason="tool_calls",
            ),
            chat_reply(content="Plugin finished.", finish_reason="stop"),
        ]
        with MockOpenAIServer(responses) as server:
            process = self.run_cli(
                [
                    "--workspace", str(self.workspace), "--base-url", server.base_url,
                    "--profile", "fast", "--json", "Use the plugin.",
                ],
                extra_env={"MOCK_PROVIDER_KEY": MOCK_KEY},
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            payload = self.parse_stdout_json(process)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["final"], "Plugin finished.")
            self.assertEqual(payload["tool_calls"][0]["tool"], "write_marker")
            self.assertTrue(payload["tool_calls"][0]["ok"])
            self.assertEqual((self.workspace / "plugin-marker.txt").read_text(encoding="utf-8"), "marker-via-plugin")
            self.assertEqual(len(server.requests), 2)
            first = server.requests[0]
            self.assertEqual(first["headers"]["authorization"], f"Bearer {MOCK_KEY}")
            self.assertEqual(first["body"]["model"], "config-model")
            self.assertEqual(first["body"]["temperature"], 0.1)
            self.assertEqual(len(first["body"]["tools"]), 11)
            self.assertIn("write_marker", {entry["function"]["name"] for entry in first["body"]["tools"]})
            self.assertNotIn(MOCK_KEY, process.stdout)
            self.assertNotIn(MOCK_KEY, process.stderr)
            self.assertNotIn(MOCK_KEY, session_files(self.workspace)[0].read_text(encoding="utf-8"))

    def test_usage_errors_and_help_exit_codes(self) -> None:
        help_result = self.run_cli(["--help"])
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("usage: agentloom", help_result.stdout)
        self.assertIn("--permission-mode", help_result.stdout)
        self.assertIn("--resume", help_result.stdout)
        self.assertIn("Exit codes:", help_result.stdout)
        version_result = self.run_cli(["--version"])
        self.assertEqual(version_result.returncode, 0)
        self.assertIn(f"AgentLoom {__version__}", version_result.stdout)

        with MockOpenAIServer([]) as server:
            missing_prompt = self.run_cli([*self.provider_args(server), "--json"])
            self.assertEqual(missing_prompt.returncode, 2, missing_prompt.stderr)
            payload = self.parse_stdout_json(missing_prompt)
            self.assertEqual(payload["error"]["type"], "UsageError")
            self.assertIn("prompt is required", payload["error"]["message"])
            self.assertIsNone(payload["session_id"])
            self.assertEqual(server.requests, [])

            missing_resume = self.run_cli([*self.provider_args(server), "--resume", "20260101-120000-deadbeef", "--json"])
            self.assertEqual(missing_resume.returncode, 2, missing_resume.stderr)
            payload = self.parse_stdout_json(missing_resume)
            self.assertEqual(payload["error"]["type"], "SessionError")
            self.assertIn("session not found", payload["error"]["message"])

            traversal_resume = self.run_cli([*self.provider_args(server), "--resume", "../not-a-session", "--json"])
            self.assertEqual(traversal_resume.returncode, 2, traversal_resume.stderr)
            payload = self.parse_stdout_json(traversal_resume)
            self.assertIn("invalid session id", payload["error"]["message"])

            no_sessions = self.run_cli([*self.provider_args(server), "--continue", "--json"])
            self.assertEqual(no_sessions.returncode, 2, no_sessions.stderr)
            payload = self.parse_stdout_json(no_sessions)
            self.assertIn("no saved sessions", payload["error"]["message"])
            self.assertEqual(server.requests, [])

        missing_workspace = self.run_cli(
            ["--workspace", str(self.base / "does-not-exist"), "--base-url", "http://127.0.0.1:9/v1", "--json", "hello"]
        )
        self.assertEqual(missing_workspace.returncode, 2, missing_workspace.stderr)
        payload = self.parse_stdout_json(missing_workspace)
        self.assertEqual(payload["error"]["type"], "WorkspaceError")
        self.assertIsNone(payload["session_id"])

        unknown_policy_tool = self.run_cli(
            ["--workspace", str(self.workspace), "--base-url", "http://127.0.0.1:9/v1", "--allow", "typo_tool", "--json", "hello"]
        )
        self.assertEqual(unknown_policy_tool.returncode, 2, unknown_policy_tool.stderr)
        payload = self.parse_stdout_json(unknown_policy_tool)
        self.assertEqual(payload["error"]["type"], "ConfigError")
        self.assertIn("typo_tool", payload["error"]["message"])

        argparse_error = self.run_cli(["--definitely-not-a-flag"])
        self.assertEqual(argparse_error.returncode, 2)
        self.assertEqual(argparse_error.stdout, "")
        self.assertIn("unrecognized arguments", argparse_error.stderr)


if __name__ == "__main__":
    unittest.main()
