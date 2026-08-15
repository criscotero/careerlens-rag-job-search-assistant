"""Orchestration: workflows, the bounded agent loop, and the tools they use.

The routing rule, stated once: a deterministic workflow unless the number and
order of steps genuinely depends on what earlier steps return. See
`policies.select_strategy` and docs/decisions/0006.
"""

from careerlens.agents.policies import (
    AgentLimits,
    LoopGuard,
    Strategy,
    TerminationReason,
    select_strategy,
)
from careerlens.agents.tools import Tool, ToolContext, ToolRegistry, ToolResult
from careerlens.agents.workflows import (
    AgentLoop,
    AgentOutcome,
    JobSearchWorkflow,
    WorkflowResult,
)

__all__ = [
    "AgentLimits",
    "AgentLoop",
    "AgentOutcome",
    "JobSearchWorkflow",
    "LoopGuard",
    "Strategy",
    "TerminationReason",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "WorkflowResult",
    "select_strategy",
]
