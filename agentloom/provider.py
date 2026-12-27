"""A small OpenAI-compatible chat-completions client (stdlib only)."""

from __future__ import annotations

import json
import secrets
import socket
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from . import __version__
from .errors import ProviderError, ProviderHTTPError, ProviderProtocolError
from .util import compact_json, redact_secrets

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
MAX_RESPONSE_BYTES = 8_000_000


@dataclass
class ToolCall:
    """One normalized function call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] | None = None
    raw_arguments: str = "{}"
    argument_error: str | None = None

    def to_message(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.raw_arguments},
        }


@dataclass
class AssistantTurn:
    """Normalized assistant output: text, zero or more tool calls, and usage."""

    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None

    def to_message(self) -> dict[str, Any]:
        content: str | None = self.content
        if self.tool_calls and not content:
            content = None
        if not self.tool_calls and content is None:
            content = ""
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if self.tool_calls:
            message["tool_calls"] = [call.to_message() for call in self.tool_calls]
        return message


def _display_url(url: str) -> str:
    parts = urlsplit(url)
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = host + (f":{port}" if port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def chat_completions_url(base_url: str) -> str:
    """Turn a base URL into a chat-completions endpoint.

    A URL already ending in ``/chat/completions`` is used as-is. Otherwise
    ``/chat/completions`` is appended after removing a trailing slash.
    """

    if not isinstance(base_url, str) or not base_url.strip():
        raise ProviderError("provider base_url must be a non-empty http(s) URL")
    value = base_url.strip()
    try:
        parts = urlsplit(value)
        hostname = parts.hostname
        _ = parts.port
    except ValueError as exc:
        raise ProviderError("provider base_url is not a valid URL") from exc
    if parts.scheme not in ("http", "https") or not hostname:
        raise ProviderError("provider base_url must be an absolute http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise ProviderError("provider base_url must not contain embedded credentials")

    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so Authorization is never forwarded to another URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


class _RetryableNetworkFailure(Exception):
    pass


def _content_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        pieces: list[str] = []
        for item in value:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                item_type = item.get("type")
                text = item.get("text")
                if item_type in ("text", "output_text") and isinstance(text, str):
                    pieces.append(text)
        return "".join(pieces)
    raise ProviderProtocolError("provider message content must be a string, null, or text parts")


def _parse_single_tool_call(raw: Any, index: int) -> ToolCall:
    if not isinstance(raw, dict):
        raise ProviderProtocolError(f"provider tool_calls[{index}] must be an object")
    call_type = raw.get("type", "function")
    if call_type not in ("function", None):
        raise ProviderProtocolError(
            f"provider tool_calls[{index}] has unsupported type {call_type!r}"
        )
    function = raw.get("function")
    if not isinstance(function, dict):
        raise ProviderProtocolError(f"provider tool_calls[{index}].function must be an object")
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ProviderProtocolError(f"provider tool_calls[{index}] is missing a function name")
    raw_id = raw.get("id")
    call_id = raw_id if isinstance(raw_id, str) and raw_id else f"call_{secrets.token_hex(6)}"

    raw_arguments = function.get("arguments")
    if raw_arguments is None:
        raw_arguments = "{}"
    if isinstance(raw_arguments, dict):
        canonical = compact_json(raw_arguments)
        return ToolCall(
            id=call_id,
            name=name,
            arguments=raw_arguments,
            raw_arguments=canonical,
        )
    if not isinstance(raw_arguments, str):
        return ToolCall(
            id=call_id,
            name=name,
            arguments=None,
            raw_arguments=compact_json(raw_arguments),
            argument_error="function arguments must be a JSON object encoded as a string",
        )
    try:
        decoded = json.loads(raw_arguments)
    except json.JSONDecodeError as exc:
        return ToolCall(
            id=call_id,
            name=name,
            arguments=None,
            raw_arguments=raw_arguments,
            argument_error=f"function arguments are not valid JSON: {exc.msg} at position {exc.pos}",
        )
    if not isinstance(decoded, dict):
        return ToolCall(
            id=call_id,
            name=name,
            arguments=None,
            raw_arguments=raw_arguments,
            argument_error="function arguments must decode to a JSON object",
        )
    return ToolCall(id=call_id, name=name, arguments=decoded, raw_arguments=raw_arguments)


def parse_chat_completion(data: Any) -> AssistantTurn:
    """Parse and validate a non-streaming chat-completions payload."""

    if not isinstance(data, dict):
        raise ProviderProtocolError("provider response must be a JSON object")
    if isinstance(data.get("error"), (dict, str)) and "choices" not in data:
        error_value = data["error"]
        if isinstance(error_value, dict):
            message = error_value.get("message") or compact_json(error_value)
        else:
            message = error_value
        raise ProviderProtocolError(f"provider returned an error payload: {str(message)[:500]}")
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderProtocolError("provider response has no choices")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ProviderProtocolError("provider response choice must be an object")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ProviderProtocolError("provider response choice is missing a message object")

    content = _content_to_text(message.get("content"))
    raw_calls = message.get("tool_calls")
    tool_calls: list[ToolCall] = []
    if raw_calls is not None:
        if not isinstance(raw_calls, list):
            raise ProviderProtocolError("provider message tool_calls must be a list")
        tool_calls = [_parse_single_tool_call(raw, index) for index, raw in enumerate(raw_calls)]
    if not content.strip() and not tool_calls:
        raise ProviderProtocolError("provider returned a message with neither text nor tool calls")

    raw_usage = data.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else None
    finish_reason = choice.get("finish_reason")
    return AssistantTurn(
        content=content if content != "" else None,
        tool_calls=tool_calls,
        usage=usage,
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
    )


def _extract_error_message(raw_body: bytes) -> str:
    text = raw_body[:65536].decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        return " ".join(text.split())[:800]
    if isinstance(decoded, dict):
        error_value = decoded.get("error")
        if isinstance(error_value, dict):
            message = error_value.get("message")
            if isinstance(message, str) and message.strip():
                return " ".join(message.split())[:800]
            return compact_json(error_value)[:800]
        if isinstance(error_value, str) and error_value.strip():
            return " ".join(error_value.split())[:800]
        message = decoded.get("message")
        if isinstance(message, str) and message.strip():
            return " ".join(message.split())[:800]
    return " ".join(text.split())[:800]


def _parse_retry_after(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    if seconds < 0:
        return None
    return min(seconds, 30.0)


class OpenAICompatibleProvider:
    """POST to an OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 2,
        temperature: float | None = 0.2,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self.endpoint = chat_completions_url(base_url)
        self.display_endpoint = _display_url(self.endpoint)
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_response_bytes = max_response_bytes
        # Do not follow redirects: a redirected POST could leak Authorization
        # to a different origin. Proxies from the environment still apply to
        # the model provider, as users commonly need them.
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _redact(self, text: str) -> str:
        cleaned = redact_secrets(text, [self.api_key])
        for url in (self.endpoint, self.base_url, self.display_endpoint):
            if url:
                cleaned = cleaned.replace(url, self.display_endpoint)
        return cleaned

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": f"AgentLoom/{__version__}",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_once(self, request_body: bytes) -> Any:
        request = urllib.request.Request(
            self.endpoint,
            data=request_body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read(self.max_response_bytes + 1)
        except urllib.error.HTTPError as exc:
            try:
                error_body = exc.read(65537)
            except Exception:
                error_body = b""
            status = int(exc.code)
            detail = _extract_error_message(error_body)
            message = f"provider HTTP {status}"
            if detail:
                message += f": {detail}"
            raise ProviderHTTPError(
                self._redact(message),
                status=status,
                retryable=status in RETRYABLE_STATUS,
                retry_after=_parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None),
            ) from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError, ssl.SSLError) as exc:
            reason = getattr(exc, "reason", exc)
            non_retryable = isinstance(reason, ssl.SSLError) or isinstance(exc, ssl.SSLError)
            message = self._redact(f"provider request failed: {type(reason).__name__}: {reason}")
            if non_retryable:
                raise ProviderError(message) from None
            raise _RetryableNetworkFailure(message) from None

        if len(raw) > self.max_response_bytes:
            raise ProviderProtocolError(
                f"provider response body exceeds {self.max_response_bytes} bytes"
            )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProviderProtocolError("provider response body is not valid UTF-8") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderProtocolError(
                f"provider response is not valid JSON (line {exc.lineno}, column {exc.colno})"
            ) from exc
        return data

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> AssistantTurn:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "stream": False,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        request_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        attempt = 0
        while True:
            try:
                data = self._request_once(request_body)
                try:
                    return parse_chat_completion(data)
                except ProviderProtocolError as exc:
                    raise ProviderProtocolError(self._redact(str(exc))) from None
            except ProviderHTTPError as exc:
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                delay = (
                    min(exc.retry_after, 10.0)
                    if exc.retry_after is not None
                    else min(0.5 * (2**attempt), 4.0)
                )
                time.sleep(delay)
                attempt += 1
            except _RetryableNetworkFailure as exc:
                if attempt >= self.max_retries:
                    raise ProviderError(str(exc)) from None
                time.sleep(min(0.5 * (2**attempt), 4.0))
                attempt += 1


def parse_json_fallback(text: str | None, *, strict: bool) -> AssistantTurn | None:
    """Parse the optional strict JSON tool-call fallback from plain content.

    Accepted envelopes:
      {"tool_calls": [{"name": "...", "arguments": {...}}, ...]}
      {"answer": "final text"}   (strict mode only)

    In non-strict ("auto") mode only a valid tool_calls envelope is
    recognized; anything else is ordinary final text. In strict ("json") mode
    malformed envelopes raise ProviderProtocolError.
    """

    if text is None:
        if strict:
            raise ProviderProtocolError("JSON tool mode expected a JSON object, got no content")
        return None
    stripped = text.strip()
    try:
        decoded = json.loads(stripped)
    except json.JSONDecodeError as exc:
        if strict:
            raise ProviderProtocolError(
                "JSON tool mode expected one JSON object with no markdown fence "
                f"(invalid JSON at line {exc.lineno}, column {exc.colno})"
            ) from None
        return None
    if not isinstance(decoded, dict):
        if strict:
            raise ProviderProtocolError('JSON tool mode expected {"tool_calls": ...} or {"answer": ...}')
        return None

    keys = set(decoded)
    if keys == {"tool_calls"}:
        raw_calls = decoded["tool_calls"]
        if not isinstance(raw_calls, list) or not raw_calls:
            message = "JSON tool call envelope needs a non-empty 'tool_calls' array"
            if strict:
                raise ProviderProtocolError(message)
            return None
        calls: list[ToolCall] = []
        for index, item in enumerate(raw_calls):
            valid = (
                isinstance(item, dict)
                and set(item) == {"name", "arguments"}
                and isinstance(item.get("name"), str)
                and bool(item["name"].strip())
                and isinstance(item.get("arguments"), dict)
            )
            if not valid:
                message = (
                    "each JSON tool call must be {\"name\": \"tool_name\", \"arguments\": {...}}"
                )
                if strict:
                    raise ProviderProtocolError(message)
                return None
            arguments = item["arguments"]
            calls.append(
                ToolCall(
                    id=f"jsoncall_{index + 1}_{secrets.token_hex(3)}",
                    name=item["name"],
                    arguments=arguments,
                    raw_arguments=compact_json(arguments),
                )
            )
        return AssistantTurn(content=None, tool_calls=calls)

    if keys == {"answer"} and strict:
        answer = decoded["answer"]
        if not isinstance(answer, str) or not answer.strip():
            raise ProviderProtocolError("JSON tool mode 'answer' must be a non-empty string")
        return AssistantTurn(content=answer, tool_calls=[])

    if strict:
        raise ProviderProtocolError(
            'JSON tool mode expected exactly {"tool_calls":[{"name":"...","arguments":{...}}]} '
            'or {"answer":"..."}'
        )
    return None
