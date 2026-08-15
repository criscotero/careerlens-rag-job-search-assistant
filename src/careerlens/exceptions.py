"""Explicit exception hierarchy.

Every failure the system can produce maps onto one of these types, and each
carries an `error_code` that is stable enough to alert on and to return to API
clients. `CareerLensError.retryable` tells the caller whether a bounded retry
could plausibly help, which keeps retry policy out of the call sites.
"""

from __future__ import annotations

from typing import Any


class CareerLensError(Exception):
    """Base class for every error raised by this application."""

    error_code: str = "internal_error"
    #: HTTP status used when the error escapes to the API boundary.
    http_status: int = 500
    #: Whether a bounded retry of the same operation could plausibly succeed.
    retryable: bool = False

    def __init__(self, message: str, /, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context = context

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "context": self.context,
        }

    def __str__(self) -> str:
        if not self.context:
            return self.message
        rendered = ", ".join(f"{k}={v!r}" for k, v in sorted(self.context.items()))
        return f"{self.message} ({rendered})"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class ConfigurationError(CareerLensError):
    """The application is misconfigured; retrying will not help."""

    error_code = "configuration_error"
    http_status = 500


class MissingCredentialError(ConfigurationError):
    """No API key is available for the selected provider."""

    error_code = "missing_credential"


# --------------------------------------------------------------------------- #
# LLM provider
# --------------------------------------------------------------------------- #
class LLMError(CareerLensError):
    """Base class for failures originating in a model provider."""

    error_code = "llm_error"
    http_status = 502


class LLMTimeoutError(LLMError):
    error_code = "llm_timeout"
    http_status = 504
    retryable = True


class LLMRateLimitError(LLMError):
    error_code = "llm_rate_limited"
    http_status = 429
    retryable = True


class LLMServerError(LLMError):
    """Provider returned 5xx: transient on their side."""

    error_code = "llm_server_error"
    retryable = True


class LLMBadRequestError(LLMError):
    """Provider rejected the request; retrying the same payload will not help."""

    error_code = "llm_bad_request"
    http_status = 400


class LLMContextLengthError(LLMBadRequestError):
    """The rendered prompt exceeded the model's context window."""

    error_code = "llm_context_length_exceeded"


class LLMContentFilterError(LLMError):
    """The provider refused to produce a completion for safety reasons."""

    error_code = "llm_content_filtered"
    http_status = 422


class StructuredOutputError(LLMError):
    """The model's output did not conform to the requested schema."""

    error_code = "structured_output_invalid"
    http_status = 502
    retryable = True


class BudgetExceededError(CareerLensError):
    """A request exhausted its token, cost, or wall-clock budget."""

    error_code = "budget_exceeded"
    http_status = 429


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
class RetrievalError(CareerLensError):
    error_code = "retrieval_error"
    http_status = 503


class IndexUnavailableError(RetrievalError):
    """The vector index is missing, empty, or unreadable."""

    error_code = "index_unavailable"


class IndexMismatchError(RetrievalError):
    """The index was built with a different embedding model or schema version.

    Querying it would silently return meaningless neighbours, so this is a hard
    failure rather than a warning.
    """

    error_code = "index_mismatch"


class IngestionError(CareerLensError):
    error_code = "ingestion_error"
    http_status = 500


# --------------------------------------------------------------------------- #
# Agents and tools
# --------------------------------------------------------------------------- #
class ToolError(CareerLensError):
    """Base for tool failures.

    Note what is deliberately absent: a `ToolNotFoundError`. When the model
    names a tool outside the allowlist the agent loop feeds the refusal back as
    an observation so the model can recover in-turn, rather than raising and
    losing the turn. There is no code path that produces such an error, so no
    class claims to.
    """

    error_code = "tool_error"
    http_status = 500


class ToolInputError(ToolError):
    """Tool arguments produced by the model failed schema validation."""

    error_code = "tool_input_invalid"


class ToolExecutionError(ToolError):
    """The tool was called correctly but failed while running."""

    error_code = "tool_execution_failed"


class AgentLimitExceededError(CareerLensError):
    """The agent loop hit its iteration, time, or token ceiling."""

    error_code = "agent_limit_exceeded"
    http_status = 504


# --------------------------------------------------------------------------- #
# Input handling / security
# --------------------------------------------------------------------------- #
class ValidationError(CareerLensError):
    error_code = "validation_error"
    http_status = 422


class DocumentParseError(ValidationError):
    """An uploaded document could not be parsed into usable text."""

    error_code = "document_parse_error"


class PolicyViolationError(CareerLensError):
    """Input or output was rejected by a security policy."""

    error_code = "policy_violation"
    http_status = 400


class AuthenticationError(CareerLensError):
    error_code = "unauthenticated"
    http_status = 401


class RateLimitedError(CareerLensError):
    """The caller exceeded the API's own rate limit."""

    error_code = "rate_limited"
    http_status = 429
    retryable = True
