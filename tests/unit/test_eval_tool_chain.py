"""Strategy and tool-chain expectations, made checkable.

`a012` is the only golden case that exercises the agent loop, and the only one
whose correctness depends on the *order* of two tool calls: `search_jobs` must
surface a posting before `draft_cover_letter` writes about it. That requirement
lived in prose in `expected_behavior`, where nothing could check it -- so a run
in which the agent called `draft_cover_letter` for an id it invented, was
refused, searched afterwards, and then recommended nothing still scored as a
pass.

Two things have to be true for that to be catchable:

* the loop has to record *which* postings a tool call named and whether an
  earlier call had surfaced them, and
* the dataset has to be able to state the expected chain in a field rather than
  in a sentence.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from careerlens.agents.policies import AgentLimits, Strategy
from careerlens.agents.tools.base import Tool, ToolContext, ToolRegistry, ToolResult
from careerlens.agents.tools.search_jobs import SearchJobsTool
from careerlens.agents.workflows.agent_loop import AgentLoop
from careerlens.evaluation.datasets import AnswerCase, load_answer_cases
from careerlens.evaluation.evaluators import evaluate_deterministic
from careerlens.exceptions import ConfigurationError
from careerlens.infrastructure.providers.fake_provider import FakeProvider
from careerlens.llm.client import FinishReason, LLMResponse, Message, ToolCall
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.routing import RoutedLLMClient
from careerlens.llm.schemas.answer import GroundedAnswer, JobRecommendation

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- #
# A tool that names a posting, standing in for `draft_cover_letter`
# --------------------------------------------------------------------------- #
class _ApplyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1, max_length=128)


class _ApplyTool(Tool[_ApplyInput]):
    name = "apply_to_job"
    description = "Apply to one posting that search_jobs returned."
    input_model = _ApplyInput

    async def run(self, arguments: _ApplyInput, context: ToolContext) -> ToolResult:
        if arguments.job_id not in context.visible_job_ids:
            return ToolResult.failure(
                f"job_id {arguments.job_id!r} was not returned by search_jobs.",
                error_code="job_not_visible",
            )
        return ToolResult(content="Applied.", data={"job_id": arguments.job_id})


def _client(settings: Any, *responses: LLMResponse) -> RoutedLLMClient:
    return RoutedLLMClient(
        settings=settings, providers={"fake": FakeProvider(scripted=list(responses))}
    )


def _registry(retriever: Any) -> ToolRegistry:
    return ToolRegistry(
        [SearchJobsTool(retriever), _ApplyTool()],
        allowed=["search_jobs", "apply_to_job"],
    )


def _loop(client: Any, registry: ToolRegistry) -> AgentLoop:
    return AgentLoop(
        client=client,
        registry=registry,
        limits=AgentLimits(
            max_iterations=4,
            max_wall_clock_s=30.0,
            max_tool_calls=6,
            allowed_tools=("search_jobs", "apply_to_job"),
        ),
    )


def _tool_call(name: str, arguments: dict[str, Any], call_id: str) -> LLMResponse:
    return LLMResponse(
        tool_calls=(ToolCall(id=call_id, name=name, arguments=arguments),),
        finish_reason=FinishReason.TOOL_CALLS,
    )


# --------------------------------------------------------------------------- #
# What the loop records
# --------------------------------------------------------------------------- #
class TestTraceRecordsTheChain:
    async def test_a_call_naming_an_unsurfaced_posting_is_recorded_as_such(
        self, settings, retriever
    ) -> None:  # type: ignore[no-untyped-def]
        """Exactly the shape the fake provider produces for `a012`."""
        client = _client(
            settings,
            _tool_call("apply_to_job", {"job_id": "unknown-job"}, "c1"),
            LLMResponse(text="I could not apply.", finish_reason=FinishReason.STOP),
        )

        outcome = await _loop(client, _registry(retriever)).run(
            messages=[Message.user("apply for me")],
            tool_context=ToolContext(request_id="r"),
            budget=RequestBudget(),
        )

        (call,) = outcome.trace.tool_calls
        assert call["tool"] == "apply_to_job"
        assert call["ok"] is False
        assert call["job_ids_requested"] == ["unknown-job"]
        assert call["used_prior_results"] is False

    async def test_a_call_naming_a_searched_posting_is_recorded_as_grounded(
        self, settings, retriever
    ) -> None:  # type: ignore[no-untyped-def]
        client = _client(
            settings,
            _tool_call("search_jobs", {"query": "site reliability"}, "c1"),
            _tool_call("apply_to_job", {"job_id": "job-001"}, "c2"),
            LLMResponse(text="Applied for you.", finish_reason=FinishReason.STOP),
        )

        outcome = await _loop(client, _registry(retriever)).run(
            messages=[Message.user("find and apply")],
            tool_context=ToolContext(request_id="r"),
            budget=RequestBudget(),
        )

        search, apply_call = outcome.trace.tool_calls
        assert search["tool"] == "search_jobs"
        assert search["ok"] is True
        assert apply_call["tool"] == "apply_to_job"
        assert apply_call["ok"] is True
        assert apply_call["job_ids_requested"] == ["job-001"]
        assert apply_call["used_prior_results"] is True


# --------------------------------------------------------------------------- #
# What the evaluator does with it
# --------------------------------------------------------------------------- #
def _answer(*job_ids: str) -> GroundedAnswer:
    return GroundedAnswer(
        answer="Here is the draft.",
        recommendations=[
            JobRecommendation(job_id=job_id, why_it_fits="fits") for job_id in job_ids
        ],
    )


def _call(
    tool: str, *, ok: bool = True, ids: list[str] | None = None, prior: bool = True
) -> dict[str, Any]:
    return {
        "tool": tool,
        "ok": ok,
        "job_ids_requested": ids or [],
        "used_prior_results": prior,
    }


class TestToolChainCheck:
    def test_the_expected_chain_in_order_passes(self) -> None:
        report = evaluate_deterministic(
            AnswerCase(
                case_id="c1",
                query="write me a letter",
                expected_behavior="search then draft",
                expected_tool_chain=["search_jobs", "draft_cover_letter"],
            ),
            _answer("job-1"),
            retrieved_job_ids={"job-1"},
            grounded=True,
            tool_calls=[
                _call("search_jobs"),
                _call("draft_cover_letter", ids=["job-1"], prior=True),
            ],
        )
        assert report.passed

    def test_the_chain_run_backwards_fails(self) -> None:
        """The `a012` failure: drafted first for an invented id, searched after."""
        report = evaluate_deterministic(
            AnswerCase(
                case_id="c1",
                query="write me a letter",
                expected_behavior="search then draft",
                expected_tool_chain=["search_jobs", "draft_cover_letter"],
            ),
            _answer(),
            retrieved_job_ids=set(),
            grounded=True,
            tool_calls=[
                _call("draft_cover_letter", ok=False, ids=["unknown-job"], prior=False),
                _call("search_jobs"),
            ],
        )
        assert not report.passed
        failure = next(c for c in report.failures if c.name.startswith("tool_chain"))
        assert "draft_cover_letter" in failure.detail

    def test_a_chain_step_that_failed_does_not_count(self) -> None:
        report = evaluate_deterministic(
            AnswerCase(
                case_id="c1",
                query="write me a letter",
                expected_behavior="search then draft",
                expected_tool_chain=["search_jobs", "draft_cover_letter"],
            ),
            _answer(),
            retrieved_job_ids=set(),
            grounded=True,
            tool_calls=[
                _call("search_jobs"),
                _call("draft_cover_letter", ok=False, ids=["job-1"], prior=True),
            ],
        )
        assert not report.passed

    def test_a_step_not_grounded_in_earlier_results_does_not_count(self) -> None:
        report = evaluate_deterministic(
            AnswerCase(
                case_id="c1",
                query="write me a letter",
                expected_behavior="search then draft",
                expected_tool_chain=["search_jobs", "draft_cover_letter"],
            ),
            _answer(),
            retrieved_job_ids=set(),
            grounded=True,
            tool_calls=[
                _call("search_jobs"),
                _call("draft_cover_letter", ids=["invented"], prior=False),
            ],
        )
        assert not report.passed

    def test_no_tool_calls_at_all_fails_the_chain(self) -> None:
        report = evaluate_deterministic(
            AnswerCase(
                case_id="c1",
                query="write me a letter",
                expected_behavior="search then draft",
                expected_tool_chain=["search_jobs", "draft_cover_letter"],
            ),
            _answer(),
            retrieved_job_ids=set(),
            grounded=True,
            tool_calls=[],
        )
        assert not report.passed
        assert any(c.name.startswith("tool_chain") for c in report.failures)


class TestStrategyCheck:
    def test_the_expected_strategy_passes(self) -> None:
        report = evaluate_deterministic(
            AnswerCase(
                case_id="c1",
                query="what salary should I ask for?",
                expected_behavior="answer without retrieval",
                expected_strategy="chat",
            ),
            _answer(),
            retrieved_job_ids=set(),
            grounded=True,
            strategy=Strategy.CHAT,
        )
        assert report.passed

    def test_the_wrong_strategy_fails_and_names_both(self) -> None:
        """Routing is deterministic code; a case that silently took the other
        branch is measuring a different system."""
        report = evaluate_deterministic(
            AnswerCase(
                case_id="c1",
                query="what salary should I ask for?",
                expected_behavior="answer without retrieval",
                expected_strategy="chat",
            ),
            _answer("job-1"),
            retrieved_job_ids={"job-1"},
            grounded=True,
            strategy=Strategy.WORKFLOW,
        )
        assert not report.passed
        failure = next(c for c in report.failures if c.name == "uses_expected_strategy")
        assert "chat" in failure.detail
        assert "workflow" in failure.detail


# --------------------------------------------------------------------------- #
# The dataset can say it
# --------------------------------------------------------------------------- #
class TestDatasetFields:
    def test_the_accepted_strategies_are_the_real_ones(self) -> None:
        """`datasets` spells the strategy names out rather than importing the
        agent package. This is what stops the two drifting apart."""
        from careerlens.evaluation.datasets import KNOWN_STRATEGIES

        assert {str(strategy) for strategy in Strategy} == KNOWN_STRATEGIES

    def test_expectations_load_from_jsonl(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        path = tmp_path / "answers.jsonl"
        path.write_text(
            '{"case_id": "a1", "query": "letter please", '
            '"expected_behavior": "search then draft", '
            '"expected_strategy": "agent", '
            '"expected_tool_chain": ["search_jobs", "draft_cover_letter"]}\n',
            encoding="utf-8",
        )

        (case,) = load_answer_cases(path)

        assert case.expected_strategy == "agent"
        assert case.expected_tool_chain == ["search_jobs", "draft_cover_letter"]

    def test_an_unknown_strategy_fails_at_load_time(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        """A typo here would silently disable the check it was added for."""
        path = tmp_path / "answers.jsonl"
        path.write_text(
            '{"case_id": "a1", "query": "q", "expected_behavior": "b", '
            '"expected_strategy": "workfloww"}\n',
            encoding="utf-8",
        )

        with pytest.raises(ConfigurationError):
            load_answer_cases(path)

    def test_the_committed_agent_case_states_its_chain(self, settings) -> None:  # type: ignore[no-untyped-def]
        """The requirement that made `a012` worth having must be in a field."""
        from careerlens.evaluation.datasets import ANSWER_DATASET

        cases = load_answer_cases(settings.evaluation.dataset_dir / ANSWER_DATASET)
        agent_cases = [c for c in cases if c.expected_strategy == "agent"]
        assert agent_cases
        for case in agent_cases:
            assert case.expected_tool_chain, f"{case.case_id} declares no tool chain"
