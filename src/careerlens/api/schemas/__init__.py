"""HTTP request and response models.

Separate from the domain and LLM schemas on purpose. The wire contract is a
published interface that must stay stable for clients; the internal types change
whenever the implementation does. Coupling them means a refactor becomes a
breaking API change.
"""

from careerlens.api.schemas.common import (
    ErrorResponse,
    HealthResponse,
    ReadinessResponse,
    UsageInfo,
)
from careerlens.api.schemas.letters import CoverLetterRequest, CoverLetterResponse
from careerlens.api.schemas.profile import ProfileResponse, ResumeTextRequest
from careerlens.api.schemas.search import (
    ChatRequest,
    ChatResponse,
    CitationOut,
    JobResult,
    RecommendationOut,
    SearchRequest,
    SearchResponse,
)

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "CitationOut",
    "CoverLetterRequest",
    "CoverLetterResponse",
    "ErrorResponse",
    "HealthResponse",
    "JobResult",
    "ProfileResponse",
    "ReadinessResponse",
    "RecommendationOut",
    "ResumeTextRequest",
    "SearchRequest",
    "SearchResponse",
    "UsageInfo",
]
