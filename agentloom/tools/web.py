"""Bounded public-HTTP(S) fetch with an SSRF-oriented address guard."""

from __future__ import annotations

import codecs
import ipaddress
import json
import socket
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import SplitResult, urlsplit

from .. import __version__
from ..errors import ToolError
from .base import Tool, ToolContext, ToolResult

MAX_URL_LENGTH = 4096
MAX_REDIRECTS = 5
TEXTUAL_CONTENT_TYPES = {
    "application/json",
    "application/xml",
    "application/javascript",
    "application/x-javascript",
    "application/x-www-form-urlencoded",
    "application/yaml",
    "application/x-yaml",
}


def _is_public_ip(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def validate_public_url(url: str) -> SplitResult:
    """Validate scheme, hostname, and every resolved address.

    The stdlib transport does not pin the validated address, so hostile DNS
    rebinding remains a residual risk; see docs/DESIGN.md.
    """

    if not isinstance(url, str) or not url.strip():
        raise ToolError("url must be a non-empty string")
    if len(url) > MAX_URL_LENGTH:
        raise ToolError(f"url is longer than {MAX_URL_LENGTH} characters")
    if any(ord(char) < 0x20 or char.isspace() for char in url):
        raise ToolError("url must not contain whitespace or control characters")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise ToolError(f"invalid URL: {exc}") from exc
    if parts.scheme.lower() not in ("http", "https"):
        raise ToolError("only http:// and https:// URLs may be fetched")
    if not parts.hostname:
        raise ToolError("url must include a hostname")
    if parts.username is not None or parts.password is not None:
        raise ToolError("urls with embedded credentials are not allowed")

    host = parts.hostname.rstrip(".").lower()
    if not host:
        raise ToolError("url must include a hostname")
    if (
        host == "localhost"
        or host.endswith(".localhost")
        or host.endswith(".local")
        or host.endswith(".internal")
    ):
        raise ToolError(f"blocked non-public hostname: {host}")

    effective_port = port if port is not None else (443 if parts.scheme.lower() == "https" else 80)
    addresses: list[str] = []
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, effective_port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ToolError(f"could not resolve hostname '{host}': {exc}") from exc
        for info in infos:
            sockaddr = info[4]
            if sockaddr and isinstance(sockaddr[0], str):
                addresses.append(sockaddr[0])
    else:
        addresses = [str(literal)]

    if not addresses:
        raise ToolError(f"hostname '{host}' resolved to no addresses")
    blocked = sorted({address for address in addresses if not _is_public_ip(address)})
    if blocked:
        raise ToolError(
            f"blocked non-public address for host '{host}': {', '.join(blocked)}"
        )
    return parts


class _CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS
    max_repeats = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _is_textual_content_type(content_type: str) -> bool:
    content_type = content_type.lower()
    return (
        content_type.startswith("text/")
        or content_type in TEXTUAL_CONTENT_TYPES
        or content_type.endswith("+json")
        or content_type.endswith("+xml")
    )


def fetch_url(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    url = args["url"]
    validate_public_url(url)
    config = ctx.config
    request = urllib.request.Request(
        url,
        method="GET",
        headers={
            "User-Agent": f"AgentLoom/{__version__}",
            "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.1",
        },
    )
    # Bypass environment proxies: they could bypass the address guard or add
    # credentials. Also install a redirect handler that checks every hop.
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _CheckedRedirectHandler(),
    )
    try:
        with opener.open(request, timeout=config.fetch_timeout) as response:
            status = int(getattr(response, "status", 0) or response.getcode() or 0)
            final_url = response.geturl()
            content_type = response.headers.get_content_type() or ""
            charset = response.headers.get_content_charset()
            if content_type and not _is_textual_content_type(content_type):
                raise ToolError(
                    f"unsupported content type '{content_type}'; fetch_url returns textual responses only"
                )
            raw = response.read(config.max_fetch_bytes + 1)
    except ToolError:
        raise
    except urllib.error.HTTPError as exc:
        raise ToolError(f"HTTP error while fetching URL: {exc.code} {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise ToolError(f"fetch failed: {reason}") from exc

    truncated = len(raw) > config.max_fetch_bytes
    raw = raw[: config.max_fetch_bytes]
    if b"\x00" in raw[:8192]:
        raise ToolError("response appears to be binary, not text")
    encoding = charset or "utf-8"
    try:
        codecs.lookup(encoding)
    except LookupError as exc:
        raise ToolError(f"unsupported response charset '{encoding}'") from exc
    text = raw.decode(encoding, errors="replace")
    payload = {
        "ok": True,
        "status": status,
        "url": final_url,
        "content_type": content_type or None,
        "truncated": truncated,
        "content": text,
    }
    return ToolResult(json.dumps(payload, ensure_ascii=False, indent=2))


def _web_tools() -> list[Tool]:
    return [
        Tool(
            name="fetch_url",
            description=(
                "Fetch a public http(s) URL and return textual content with status, final URL and "
                "content type. Private, loopback, link-local, multicast, reserved and local-only hosts "
                "are blocked; every DNS answer and redirect hop is checked; response bytes and time are "
                "bounded. Text only (text/*, JSON, XML, JavaScript, form/YAML types). Proxies are bypassed."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "minLength": 8, "maxLength": MAX_URL_LENGTH}
                },
                "required": ["url"],
                "additionalProperties": False,
            },
            handler=fetch_url,
            mutating=False,
            tags=("web", "read", "network"),
        )
    ]
