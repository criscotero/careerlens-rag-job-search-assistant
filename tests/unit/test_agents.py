"""Agent policy, loop bounds, and tool safety.

The invariant these tests exist to protect: the agent loop always terminates,
and it never executes a tool call it has not validated. The previous
implementation used a framework executor with no iteration limit set, so the
only thing bounding a runaway loop was the model deciding to stop.
"""

from __future__ import annotations

import asyncio

import pytest

from careerlens.agents.policies import (
    AgentLimits,
    LoopGuard,
    Strategy,
    TerminationReason,
    select_strategy,
)
from careerlens.agents.tools.base import Tool, ToolContext, ToolRegistry, ToolResult
from careerlens.agents.tools.search_jobs import SearchJobsInput, SearchJobsTool
from careerlens.agents.workflows.agent_loop import AgentLoop
from careerlens.exceptions import (
    AgentLimitExceededError,
    ToolExecutionError,
    ToolInputError,
)
from careerlens.infrastructure.providers.fake_provider import FakeProvider
from careerlens.llm.client import FinishReason, LLMResponse, Message, ToolCall
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.routing import RoutedLLMClient
from careerlens.llm.schemas.search import SearchIntent

pytestmark = pytest.mark.unit


class TestStrategySelection:
    def test_general_question_skips_retrieval(self) -> None:
        """ "How do I negotiate?" needs no postings, so retrieval never runs."""
        intent = SearchIntent(search_query="salary advice", is_job_search=False)
        assert select_strategy(intent) is Strategy.CHAT

    def test_plain_search_uses_the_workflow(self) -> None:
        """A fixed-shape task must not pay for a planning round trip."""
        intent = SearchIntent(search_query="data engineer", is_job_search=True)
        assert select_strategy(intent) is Strategy.WORKFLOW

    def test_multi_step_request_uses_the_agent(self) -> None:
        intent = SearchIntent(search_query="sre roles", wants_cover_letter=True)
        assert select_strategy(intent) is Strategy.AGENT

    def test_letter_without_a_profile_degrades_to_search(self) -> None:
        """There is nothing to ground a letter in without a profile."""
        intent = SearchIntent(search_query="sre roles", wants_cover_letter=True)
        assert select_strategy(intent, has_profile=False) is Strategy.WORKFLOW

    def test_agent_can_be_disabled_by_config(self) -> None:
        intent = SearchIntent(search_query="sre roles", wants_cover_letter=True)
        assert select_strategy(intent, agent_enabled=False) is Strategy.WORKFLOW

    def test_selection_is_deterministic(self) -> None:
        """The same message always takes the same path."""
        intent = SearchIntent(search_query="x", wants_cover_letter=True)
        assert len({select_strategy(intent) for _ in range(20)}) == 1


class TestLoopGuard:
    def _guard(self, **kwargs: object) -> LoopGuard:
        limits = AgentLimits(
            max_iterations=3,
            max_wall_clock_s=60.0,
            max_tool_calls=4,
            **kwargs,  # type: ignore[arg-type]
        )
        return LoopGuard(limits=limits, budget=RequestBudget())

    def test_fresh_guard_permits_work(self) -> None:
        assert self._guard().check() is None

    def test_iteration_ceiling(self) -> None:
        guard = self._guard()
        for _ in range(3):
            guard.record_iteration()
        assert guard.check() is TerminationReason.MAX_ITERATIONS

    def test_tool_call_ceiling(self) -> None:
        guard = self._guard()
        for _ in range(4):
            guard.record_tool_call()
        assert guard.check() is TerminationReason.MAX_TOOL_CALLS

    def test_wall_clock_ceiling(self) -> None:
        limits = AgentLimits(max_iterations=99, max_wall_clock_s=0.0, max_tool_calls=99)
        guard = LoopGuard(limits=limits, budget=RequestBudget())
        assert guard.check() is TerminationReason.TIMEOUT

    def test_budget_ceiling(self) -> None:
        budget = RequestBudget(max_calls=1)
        budget.charge(tokens=1, cost_usd=0.0)
        guard = LoopGuard(limits=AgentLimits(), budget=budget)
        assert guard.check() is TerminationReason.BUDGET_EXCEEDED

    def test_require_capacity_raises_when_exhausted(self) -> None:
        guard = self._guard()
        for _ in range(3):
            guard.record_iteration()
        with pytest.raises(AgentLimitExceededError):
            guard.require_capacity()

    def test_remaining_time_never_negative(self) -> None:
        limits = AgentLimits(max_wall_clock_s=0.0)
        guard = LoopGuard(limits=limits, budget=RequestBudget())
        assert guard.remaining_time_s() == 0.0


class _EchoInput(SearchJobsInput):
    pass


class _FailingTool(Tool[SearchJobsInput]):
    name = "failing_tool"
    description = "Always fails."
    input_model = SearchJobsInput

    async def run(self, arguments, context) -> ToolResult:  # type: ignore[no-untyped-def]
        raise RuntimeError("internal explosion")


class _PermissionedTool(Tool[SearchJobsInput]):
    name = "restricted_tool"
    description = "Requires a permission."
    input_model = SearchJobsInput
    required_permission = "admin"

    async def run(self, arguments, context) -> ToolResult:  # type: ignore[no-untyped-def]
        return ToolResult(content="did the thing")


class TestToolValidation:
    @pytest.fixture
    def context(self) -> ToolContext:
        return ToolContext(request_id="req-1", permissions=frozenset({"search"}))

    async def test_invalid_arguments_are_rejected_before_execution(
        self, retriever, context: ToolContext
    ) -> None:  # type: ignore[no-untyped-def]
        """ "The model produced it" is not a reason to trust a value."""
        tool = SearchJobsTool(retriever)
        with pytest.raises(ToolInputError) as excinfo:
            await tool.invoke({"query": ""}, context)
        assert excinfo.value.context["tool"] == "search_jobs"

    async def test_unknown_argument_is_rejected(self, retriever, context) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ToolInputError):
            await SearchJobsTool(retriever).invoke(
                {"query": "engineer", "sql": "DROP TABLE"}, context
            )

    async def test_limit_is_clamped_by_the_schema(self, retriever, context) -> None:  # type: ignore[no-untyped-def]
        """A model asking for 100 results would blow the context budget."""
        with pytest.raises(ToolInputError):
            await SearchJobsTool(retriever).invoke(
                {"query": "engineer", "limit": 500}, context
            )

    async def test_non_object_arguments_rejected(self, retriever, context) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ToolInputError):
            await SearchJobsTool(retriever).invoke(["not", "a", "dict"], context)  # type: ignore[arg-type]

    async def test_internal_exception_becomes_a_tool_error(self, context) -> None:
        """A tool's internal exception type must not escape into the loop, where
        it would be indistinguishable from a bug in the loop itself."""
        with pytest.raises(ToolExecutionError):
            await _FailingTool().invoke({"query": "engineer"}, context)

    async def test_permission_is_checked_before_execution(self, context) -> None:
        with pytest.raises(ToolExecutionError, match="not permitted"):
            await _PermissionedTool().invoke({"query": "engineer"}, context)

    async def test_permission_granted_allows_execution(self) -> None:
        allowed = ToolContext(request_id="r", permissions=frozenset({"admin"}))
        result = await _PermissionedTool().invoke({"query": "engineer"}, allowed)
        assert result.ok

    async def test_valid_search_returns_job_ids(self, retriever, context) -> None:  # type: ignore[no-untyped-def]
        result = await SearchJobsTool(retriever).invoke(
            {"query": "kubernetes engineer", "limit": 3}, context
        )
        assert result.ok
        assert "job_ids" in result.data

    def test_tool_spec_is_a_valid_json_schema(self, retriever) -> None:  # type: ignore[no-untyped-def]
        spec = SearchJobsTool(retriever).spec()
        assert spec.name == "search_jobs"
        assert spec.parameters["type"] == "object"
        assert "query" in spec.parameters["properties"]


class TestToolRegistry:
    def test_allowlist_hides_unlisted_tools(self, retriever) -> None:  # type: ignore[no-untyped-def]
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["nothing"])
        assert registry.get("search_jobs") is None
        assert registry.names() == []

    def test_allowed_tool_resolves(self, retriever) -> None:  # type: ignore[no-untyped-def]
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["search_jobs"])
        assert registry.get("search_jobs") is not None

    def test_specs_only_include_allowed_tools(self, retriever) -> None:  # type: ignore[no-untyped-def]
        registry = ToolRegistry(
            [SearchJobsTool(retriever), _FailingTool()], allowed=["search_jobs"]
        )
        assert [s.name for s in registry.specs()] == ["search_jobs"]


class TestAgentLoop:
    def _loop(self, client, registry, **kwargs: object) -> AgentLoop:  # type: ignore[no-untyped-def]
        limits = AgentLimits(
            max_iterations=kwargs.get("max_iterations", 3),  # type: ignore[arg-type]
            max_wall_clock_s=kwargs.get("max_wall_clock_s", 30.0),  # type: ignore[arg-type]
            max_tool_calls=kwargs.get("max_tool_calls", 4),  # type: ignore[arg-type]
            allowed_tools=("search_jobs",),
        )
        return AgentLoop(client=client, registry=registry, limits=limits)

    async def test_terminates_when_the_model_answers(self, settings, retriever) -> None:  # type: ignore[no-untyped-def]
        provider = FakeProvider(
            scripted=[
                LLMResponse(text="Here is my answer.", finish_reason=FinishReason.STOP)
            ]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["search_jobs"])

        outcome = await self._loop(client, registry).run(
            messages=[Message.user("hello")],
            tool_context=ToolContext(request_id="r"),
            budget=RequestBudget(),
        )
        assert outcome.trace.termination is TerminationReason.ANSWERED
        assert outcome.trace.iterations == 1

    async def test_stops_at_the_iteration_ceiling(self, settings, retriever) -> None:  # type: ignore[no-untyped-def]
        """A model that only ever calls tools must still terminate."""
        forever = [
            LLMResponse(
                tool_calls=(
                    ToolCall(
                        id=f"c{i}", name="search_jobs", arguments={"query": "sre"}
                    ),
                ),
                finish_reason=FinishReason.TOOL_CALLS,
            )
            for i in range(20)
        ]
        client = RoutedLLMClient(
            settings=settings, providers={"fake": FakeProvider(scripted=forever)}
        )
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["search_jobs"])

        outcome = await self._loop(client, registry, max_iterations=3).run(
            messages=[Message.user("find me jobs")],
            tool_context=ToolContext(request_id="r"),
            budget=RequestBudget(),
        )
        assert outcome.trace.termination is TerminationReason.MAX_ITERATIONS
        assert outcome.trace.iterations == 3
        assert outcome.text  # a deterministic fallback message, never empty

    async def test_unknown_tool_is_refused_and_reported_back(
        self, settings, retriever
    ) -> None:  # type: ignore[no-untyped-def]
        """The refusal is fed back so the model can recover in-turn."""
        provider = FakeProvider(
            scripted=[
                LLMResponse(
                    tool_calls=(
                        ToolCall(id="c1", name="delete_everything", arguments={}),
                    ),
                    finish_reason=FinishReason.TOOL_CALLS,
                ),
                LLMResponse(
                    text="Understood, answering without it.",
                    finish_reason=FinishReason.STOP,
                ),
            ]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["search_jobs"])

        outcome = await self._loop(client, registry).run(
            messages=[Message.user("go")],
            tool_context=ToolContext(request_id="r"),
            budget=RequestBudget(),
        )
        tool_messages = [m for m in outcome.messages if m.role.value == "tool"]
        assert any("not an available tool" in m.content for m in tool_messages)
        assert outcome.trace.termination is TerminationReason.ANSWERED

    async def test_invalid_tool_arguments_are_reported_not_raised(
        self, settings, retriever
    ) -> None:  # type: ignore[no-untyped-def]
        provider = FakeProvider(
            scripted=[
                LLMResponse(
                    tool_calls=(
                        ToolCall(id="c1", name="search_jobs", arguments={"query": ""}),
                    ),
                    finish_reason=FinishReason.TOOL_CALLS,
                ),
                LLMResponse(text="Corrected.", finish_reason=FinishReason.STOP),
            ]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["search_jobs"])

        outcome = await self._loop(client, registry).run(
            messages=[Message.user("go")],
            tool_context=ToolContext(request_id="r"),
            budget=RequestBudget(),
        )
        tool_messages = [m for m in outcome.messages if m.role.value == "tool"]
        assert any("invalid arguments" in m.content for m in tool_messages)

    async def test_search_results_widen_visible_job_ids(
        self, settings, retriever
    ) -> None:  # type: ignore[no-untyped-def]
        """This link is what stops an injected instruction from steering the
        letter tool at a posting the user never saw."""
        provider = FakeProvider(
            scripted=[
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="search_jobs",
                            arguments={"query": "sre", "limit": 3},
                        ),
                    ),
                    finish_reason=FinishReason.TOOL_CALLS,
                ),
                LLMResponse(text="Found some.", finish_reason=FinishReason.STOP),
            ]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["search_jobs"])

        outcome = await self._loop(client, registry).run(
            messages=[Message.user("find sre roles")],
            tool_context=ToolContext(request_id="r"),
            budget=RequestBudget(),
        )
        assert outcome.visible_job_ids

    async def test_budget_exhaustion_terminates_the_loop(
        self, settings, retriever
    ) -> None:  # type: ignore[no-untyped-def]
        spent = RequestBudget(max_calls=1)
        spent.charge(tokens=1, cost_usd=0.0)
        client = RoutedLLMClient(settings=settings, providers={"fake": FakeProvider()})
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["search_jobs"])

        outcome = await self._loop(client, registry).run(
            messages=[Message.user("go")],
            tool_context=ToolContext(request_id="r"),
            budget=spent,
        )
        assert outcome.trace.termination is TerminationReason.BUDGET_EXCEEDED
        assert outcome.text

    async def test_every_termination_reason_has_a_message(self) -> None:
        """ "Something went wrong" tells the user nothing."""
        from careerlens.agents.workflows.agent_loop import _fallback_message

        for reason in TerminationReason:
            if reason is TerminationReason.ANSWERED:
                continue
            assert len(_fallback_message(reason)) > 20

    async def test_loop_completes_within_its_wall_clock_budget(
        self, settings, retriever
    ) -> None:  # type: ignore[no-untyped-def]
        """The bound is real, not advisory."""
        provider = FakeProvider(
            scripted=[
                LLMResponse(
                    tool_calls=(
                        ToolCall(
                            id=f"c{i}", name="search_jobs", arguments={"query": "x"}
                        ),
                    ),
                    finish_reason=FinishReason.TOOL_CALLS,
                )
                for i in range(50)
            ]
        )
        client = RoutedLLMClient(settings=settings, providers={"fake": provider})
        registry = ToolRegistry([SearchJobsTool(retriever)], allowed=["search_jobs"])

        outcome = await asyncio.wait_for(
            self._loop(client, registry, max_iterations=10).run(
                messages=[Message.user("go")],
                tool_context=ToolContext(request_id="r"),
                budget=RequestBudget(),
            ),
            timeout=30,
        )
        assert outcome.trace.iterations <= 10
