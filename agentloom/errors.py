"""Exception types shared by AgentLoom's modules."""

from __future__ import annotations


class AgentLoomError(Exception):
    """Base class for errors that should become a clean CLI message."""


class ConfigError(AgentLoomError):
    """Invalid configuration, plugin setup, or missing configuration file."""


class UsageError(AgentLoomError):
    """Invalid command-line usage that is not covered by argparse."""


class WorkspaceError(AgentLoomError):
    """The workspace itself is missing or is not a directory."""


class ToolError(AgentLoomError):
    """A tool could not perform the requested operation.

    Tool errors are observations for the model, not fatal harness errors.
    """


class ProviderError(AgentLoomError):
    """A model provider request failed."""


class ProviderProtocolError(ProviderError):
    """The provider answered, but not with a usable chat-completions payload."""


class ProviderHTTPError(ProviderError):
    """The provider returned a non-success HTTP status."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after


class SessionError(AgentLoomError):
    """A session could not be created, found, or parsed."""
