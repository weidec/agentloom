from __future__ import annotations

import json
import unittest
import urllib.error
from unittest import mock

from agentloom.errors import ProviderError, ProviderHTTPError, ProviderProtocolError
from agentloom.provider import (
    OpenAICompatibleProvider,
    chat_completions_url,
    parse_chat_completion,
    parse_json_fallback,
)

from tests.support import MOCK_KEY, MockOpenAIServer, chat_reply, native_call


def make_provider(server: MockOpenAIServer, **overrides) -> OpenAICompatibleProvider:
    options = {
        "base_url": server.base_url,
        "model": "mock-model",
        "api_key": MOCK_KEY,
        "max_retries": 0,
        "timeout": 5.0,
    }
    options.update(overrides)
    return OpenAICompatibleProvider(**options)


class ProviderHTTPTests(unittest.TestCase):
    def test_complete_sends_openai_compatible_request_and_parses_tool_call(self) -> None:
        tool_schema = {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "read",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
        response = chat_reply(
            content=None,
            tool_calls=[native_call("call_1", "read_file", {"path": "notes.txt"})],
            usage_data={"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29},
            finish_reason="tool_calls",
        )
        messages = [{"role": "user", "content": "Inspect notes.txt"}]
        with MockOpenAIServer([response]) as server:
            provider = make_provider(server, temperature=0.1)
            turn = provider.complete(messages, [tool_schema])
            self.assertEqual(len(server.requests), 1)
            request = server.requests[0]
            self.assertEqual(request["path"], "/v1/chat/completions")
            self.assertEqual(request["headers"]["authorization"], f"Bearer {MOCK_KEY}")
            self.assertEqual(request["body"]["model"], "mock-model")
            self.assertEqual(request["body"]["messages"], messages)
            self.assertEqual(request["body"]["tools"], [tool_schema])
            self.assertEqual(request["body"]["tool_choice"], "auto")
            self.assertEqual(request["body"]["temperature"], 0.1)
            self.assertIs(request["body"]["stream"], False)
        self.assertIsNone(turn.content)
        call = turn.tool_calls[0]
        self.assertEqual((call.id, call.name), ("call_1", "read_file"))
        self.assertEqual(call.arguments, {"path": "notes.txt"})
        self.assertIsNone(call.argument_error)
        self.assertEqual(turn.usage, {"prompt_tokens": 20, "completion_tokens": 9, "total_tokens": 29})

    def test_plain_text_response_without_tools_omits_tool_fields(self) -> None:
        with MockOpenAIServer([chat_reply(content="Hello there", finish_reason="stop")]) as server:
            provider = make_provider(server, base_url=server.base_url + "/chat/completions", api_key=None)
            turn = provider.complete([{"role": "user", "content": "Say hi"}])
            request = server.requests[0]
            self.assertEqual(request["path"], "/v1/chat/completions")
            self.assertNotIn("authorization", request["headers"])
            self.assertNotIn("tools", request["body"])
            self.assertNotIn("tool_choice", request["body"])
        self.assertEqual(turn.content, "Hello there")
        self.assertEqual(turn.tool_calls, [])
        self.assertEqual(turn.to_message(), {"role": "assistant", "content": "Hello there"})

    def test_content_parts_are_joined_and_usage_can_be_missing(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "part one "},
                            {"type": "image_url", "image_url": {"url": "data:..."}},
                            {"type": "output_text", "text": "part two"},
                        ],
                    },
                    "finish_reason": "stop",
                }
            ]
        }
        turn = parse_chat_completion(payload)
        self.assertEqual(turn.content, "part one part two")
        self.assertIsNone(turn.usage)

    def test_dict_arguments_and_missing_ids_are_normalized(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"type": "function", "function": {"name": "list_files", "arguments": {"depth": 2}}},
                            {"id": "", "function": {"name": "get_todos"}},
                        ],
                    }
                }
            ]
        }
        turn = parse_chat_completion(payload)
        self.assertEqual(turn.tool_calls[0].arguments, {"depth": 2})
        self.assertEqual(turn.tool_calls[1].arguments, {})
        self.assertTrue(turn.tool_calls[0].id.startswith("call_"))
        self.assertNotEqual(turn.tool_calls[0].id, turn.tool_calls[1].id)

    def test_invalid_function_arguments_become_call_errors_not_protocol_failures(self) -> None:
        for raw, fragment in (
            ("{not json", "not valid JSON"),
            ("[]", "must decode to a JSON object"),
            (7, "must be a JSON object"),
        ):
            with self.subTest(raw=raw):
                payload = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": raw}}],
                            }
                        }
                    ]
                }
                call = parse_chat_completion(payload).tool_calls[0]
                self.assertIsNone(call.arguments)
                self.assertIn(fragment, call.argument_error or "")

    def test_malformed_provider_outputs_raise_protocol_errors(self) -> None:
        malformed = [
            None,
            [],
            {},
            {"choices": []},
            {"choices": "no"},
            {"choices": [None]},
            {"choices": [{"message": None}]},
            {"choices": [{"message": {"role": "assistant", "content": 42}}]},
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": {}}}]},
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [None]}}]},
            {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{"id": "x", "type": "function", "function": {}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "   "}}]},
            {"error": {"message": "bad request payload"}},
        ]
        for payload in malformed:
            with self.subTest(payload=payload):
                with self.assertRaises(ProviderProtocolError):
                    parse_chat_completion(payload)

    def test_invalid_json_body_and_missing_choices_surface_as_protocol_errors(self) -> None:
        for body in (b"this is not json", {"choices": []}, {"unexpected": True}):
            with self.subTest(body=body):
                with MockOpenAIServer([body]) as server:
                    with self.assertRaises(ProviderProtocolError):
                        make_provider(server).complete([{"role": "user", "content": "hi"}])

    def test_http_401_is_redacted_and_not_retried(self) -> None:
        body = {"error": {"message": f"invalid key supplied: {MOCK_KEY}"}}
        with MockOpenAIServer([(401, body, {})]) as server:
            provider = make_provider(server, max_retries=2)
            with self.assertRaises(ProviderHTTPError) as caught:
                provider.complete([{"role": "user", "content": "hi"}])
            self.assertEqual(len(server.requests), 1)
        error = caught.exception
        self.assertEqual(error.status, 401)
        self.assertFalse(error.retryable)
        self.assertIn("HTTP 401", str(error))
        self.assertNotIn(MOCK_KEY, str(error))
        self.assertIn("[REDACTED]", str(error))

    def test_429_is_retried_and_then_succeeds(self) -> None:
        responses = [
            (429, {"error": {"message": "slow down"}}, {"Retry-After": "0"}),
            chat_reply(content="recovered"),
        ]
        with MockOpenAIServer(responses) as server:
            provider = make_provider(server, max_retries=2)
            with mock.patch("agentloom.provider.time.sleep") as sleep:
                turn = provider.complete([{"role": "user", "content": "hi"}])
            self.assertEqual(turn.content, "recovered")
            self.assertEqual(len(server.requests), 2)
            sleep.assert_called_once_with(0.0)

    def test_retry_exhaustion_surfaces_last_http_error(self) -> None:
        responses = [
            (503, {"error": {"message": "unavailable one"}}, {}),
            (503, {"error": {"message": "unavailable two"}}, {}),
        ]
        with MockOpenAIServer(responses) as server:
            provider = make_provider(server, max_retries=1)
            with mock.patch("agentloom.provider.time.sleep") as sleep:
                with self.assertRaises(ProviderHTTPError) as caught:
                    provider.complete([{"role": "user", "content": "hi"}])
            self.assertEqual(len(server.requests), 2)
            self.assertEqual(caught.exception.status, 503)
            self.assertIn("unavailable two", str(caught.exception))
            sleep.assert_called_once()

    def test_redirects_are_not_followed(self) -> None:
        with MockOpenAIServer([(302, "", {"Location": "/somewhere-else"})]) as server:
            with self.assertRaises(ProviderHTTPError) as caught:
                make_provider(server).complete([{"role": "user", "content": "hi"}])
            self.assertEqual(len(server.requests), 1)
        self.assertIn(caught.exception.status, (301, 302, 303, 307, 308))

    def test_network_failures_are_wrapped_and_redacted(self) -> None:
        with MockOpenAIServer([]) as server:
            provider = make_provider(server, max_retries=0)
            error = urllib.error.URLError(f"connection reset while using {MOCK_KEY}")
            with mock.patch.object(provider._opener, "open", side_effect=error):
                with self.assertRaises(ProviderError) as caught:
                    provider.complete([{"role": "user", "content": "hi"}])
        self.assertNotIn(MOCK_KEY, str(caught.exception))
        self.assertIn("provider request failed", str(caught.exception))

    def test_oversized_provider_response_is_rejected(self) -> None:
        with MockOpenAIServer([chat_reply(content="x" * 500)]) as server:
            with self.assertRaises(ProviderProtocolError):
                make_provider(server, max_response_bytes=50).complete([{"role": "user", "content": "hi"}])

    def test_base_url_normalization_and_credential_rejection(self) -> None:
        self.assertEqual(chat_completions_url("https://api.example.com/v1"), "https://api.example.com/v1/chat/completions")
        self.assertEqual(
            chat_completions_url("https://api.example.com/v1/chat/completions"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(chat_completions_url("http://localhost:11434"), "http://localhost:11434/chat/completions")
        for bad in ("ftp://example.com/v1", "not-a-url", "https://user:supersecret@example.com/v1"):
            with self.subTest(bad=bad):
                with self.assertRaises(ProviderError) as caught:
                    chat_completions_url(bad)
                self.assertNotIn("supersecret", str(caught.exception))


class JsonFallbackTests(unittest.TestCase):
    def test_valid_tool_call_envelope_parses_in_both_modes(self) -> None:
        text = json.dumps(
            {
                "tool_calls": [
                    {"name": "read_file", "arguments": {"path": "notes.txt"}},
                    {"name": "list_files", "arguments": {}},
                ]
            }
        )
        for strict in (False, True):
            turn = parse_json_fallback(text, strict=strict)
            self.assertIsNotNone(turn)
            self.assertIsNone(turn.content)
            self.assertEqual([call.name for call in turn.tool_calls], ["read_file", "list_files"])
            self.assertTrue(turn.tool_calls[0].id.startswith("jsoncall_"))

    def test_auto_mode_ignores_non_envelopes_and_plain_prose(self) -> None:
        for text in (
            "Just a normal final answer.",
            '{"answer": "this only counts in strict mode"}',
            '{"tool_calls": []}',
            '{"tool_calls": [{"name": "x", "arguments": []}]}',
            '```json\n{"tool_calls": []}\n```',
            "{not json",
            "",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_json_fallback(text, strict=False))

    def test_strict_answer_envelope(self) -> None:
        turn = parse_json_fallback('{"answer": "All done."}', strict=True)
        self.assertIsNotNone(turn)
        self.assertEqual(turn.content, "All done.")
        self.assertEqual(turn.tool_calls, [])

    def test_strict_mode_rejects_malformed_or_fenced_envelopes(self) -> None:
        cases = [
            "plain prose",
            '```json\n{"answer": "fenced"}\n```',
            '{"tool_calls": []}',
            '{"tool_calls": [{"name": "x"}]}',
            '{"tool_calls": [{"name": "x", "arguments": []}]}',
            '{"answer": ""}',
            '{"answer": 7}',
            '{"answer": "a", "tool_calls": []}',
            '{"unexpected": true}',
            "[]",
            "",
        ]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ProviderProtocolError):
                    parse_json_fallback(text, strict=True)


if __name__ == "__main__":
    unittest.main()
