"""Tools the agent may call.

Each is a validated API with an input schema, an authorisation check, bounded
output, and explicit failure modes. See `base.py` for the contract and why
model-supplied arguments are never trusted.
"""

from careerlens.agents.tools.base import (
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
)
from careerlens.agents.tools.draft_cover_letter import (
    DraftCoverLetterInput,
    DraftCoverLetterTool,
)
from careerlens.agents.tools.search_jobs import SearchJobsInput, SearchJobsTool

__all__ = [
    "DraftCoverLetterInput",
    "DraftCoverLetterTool",
    "SearchJobsInput",
    "SearchJobsTool",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
]
