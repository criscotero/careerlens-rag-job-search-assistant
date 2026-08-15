"""The LLM boundary.

Application code imports from here and never from a vendor SDK::

    from careerlens.llm import LLMRequest, Message, generate_structured

`client` defines the types, `routing` is the one implementation that talks to a
provider, `structured_output` is the only way structured data is obtained, and
`prompts` holds the versioned templates.
"""

from careerlens.llm.cache import CompletionCache
from careerlens.llm.client import (
    FinishReason,
    LLMClient,
    LLMRequest,
    LLMResponse,
    Message,
    Provider,
    ResponseFormat,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
)
from careerlens.llm.models import (
    count_message_tokens,
    count_tokens,
    estimate_cost_usd,
)
from careerlens.llm.prompts import get_registry
from careerlens.llm.reliability import RequestBudget, RetryPolicy
from careerlens.llm.routing import RoutedLLMClient
from careerlens.llm.structured_output import (
    build_json_schema,
    generate_structured,
    parse_into,
)

__all__ = [
    "CompletionCache",
    "FinishReason",
    "LLMClient",
    "LLMRequest",
    "LLMResponse",
    "Message",
    "Provider",
    "RequestBudget",
    "ResponseFormat",
    "RetryPolicy",
    "Role",
    "RoutedLLMClient",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "build_json_schema",
    "count_message_tokens",
    "count_tokens",
    "estimate_cost_usd",
    "generate_structured",
    "get_registry",
    "parse_into",
]
