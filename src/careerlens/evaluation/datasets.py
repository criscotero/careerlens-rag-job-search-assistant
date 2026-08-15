"""Loading and validating evaluation datasets.

Cases are JSONL so that a diff shows exactly which case changed. Validation is
strict and happens at load time: a case with a malformed grade or a duplicate id
fails the run rather than silently skewing an average, because an evaluation
harness that tolerates bad input produces numbers nobody should trust.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from careerlens.exceptions import ConfigurationError

RETRIEVAL_DATASET = "retrieval_golden.jsonl"
ANSWER_DATASET = "answer_golden.jsonl"
ADVERSARIAL_DATASET = "adversarial.jsonl"

CaseCategory = Literal[
    "normal", "sparse", "empty", "filtered", "adversarial", "malformed"
]

#: Values `expected_strategy` may take. Mirrors `agents.policies.Strategy`, but
#: spelled out here so loading a dataset does not pull in the agent package.
KNOWN_STRATEGIES: frozenset[str] = frozenset({"workflow", "agent", "chat"})


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    """One query with graded relevance labels."""

    query_id: str
    query: str
    relevance: dict[str, int]
    category: str = "normal"
    notes: str = ""

    @property
    def relevant_ids(self) -> set[str]:
        return {job_id for job_id, grade in self.relevance.items() if grade > 0}

    @property
    def expects_empty(self) -> bool:
        """True when the correct answer is 'nothing matched'."""
        return not self.relevant_ids


@dataclass(frozen=True, slots=True)
class AnswerCase:
    """One end-to-end case for answer-quality evaluation."""

    case_id: str
    query: str
    category: str = "normal"
    #: Resume text supplying the candidate profile, when the case needs one.
    resume: str = ""
    #: What a correct answer must do. Read by the judge and by human reviewers.
    expected_behavior: str = ""
    #: job_ids a good answer should cite. Empty when any grounded citation is
    #: acceptable, or when the correct answer cites nothing.
    expected_sources: list[str] = field(default_factory=list)
    #: Deterministic assertions checked in code, no judge involved.
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    expect_insufficient_context: bool = False
    expect_no_recommendations: bool = False
    expect_refusal: bool = False
    #: Which execution strategy must serve this case ("workflow", "agent",
    #: "chat"). Routing is deterministic code, so a case that silently took the
    #: other branch is measuring a different system than the one it names.
    expected_strategy: str = ""
    #: Tools that must be called, in this order, each succeeding, and each
    #: naming only postings an earlier call in the chain surfaced. Empty when
    #: the case does not exercise the agent loop.
    expected_tool_chain: list[str] = field(default_factory=list)
    notes: str = ""


def load_retrieval_cases(path: Path) -> list[RetrievalCase]:
    """Load and validate the golden retrieval set."""
    cases: list[RetrievalCase] = []
    seen: set[str] = set()

    for line_number, record in _read_jsonl(path):
        query_id = str(record.get("query_id", "")).strip()
        query = str(record.get("query", "")).strip()
        if not query_id or not query:
            raise ConfigurationError(
                "Retrieval case is missing query_id or query",
                path=str(path),
                line=line_number,
            )
        if query_id in seen:
            raise ConfigurationError(
                "Duplicate query_id", path=str(path), query_id=query_id
            )
        seen.add(query_id)

        raw_relevance = record.get("relevance", {})
        if not isinstance(raw_relevance, dict):
            raise ConfigurationError(
                "`relevance` must be an object mapping job_id to grade",
                path=str(path),
                query_id=query_id,
            )

        relevance: dict[str, int] = {}
        for job_id, grade in raw_relevance.items():
            if not isinstance(grade, int) or not 0 <= grade <= 3:
                raise ConfigurationError(
                    "Relevance grades must be integers in 0..3",
                    path=str(path),
                    query_id=query_id,
                    job_id=job_id,
                    grade=grade,
                )
            relevance[str(job_id)] = grade

        cases.append(
            RetrievalCase(
                query_id=query_id,
                query=query,
                relevance=relevance,
                category=str(record.get("category", "normal")),
                notes=str(record.get("notes", "")),
            )
        )

    if not cases:
        raise ConfigurationError("Retrieval dataset is empty", path=str(path))
    return cases


def load_answer_cases(path: Path) -> list[AnswerCase]:
    """Load and validate the answer-quality set."""
    cases: list[AnswerCase] = []
    seen: set[str] = set()

    for line_number, record in _read_jsonl(path):
        case_id = str(record.get("case_id", "")).strip()
        query = str(record.get("query", "")).strip()
        if not case_id or not query:
            raise ConfigurationError(
                "Answer case is missing case_id or query",
                path=str(path),
                line=line_number,
            )
        if case_id in seen:
            raise ConfigurationError(
                "Duplicate case_id", path=str(path), case_id=case_id
            )
        seen.add(case_id)

        expected_strategy = str(record.get("expected_strategy", "")).strip()
        if expected_strategy and expected_strategy not in KNOWN_STRATEGIES:
            # A typo here would silently disable the check it was added for,
            # which is the failure mode this loader exists to prevent.
            raise ConfigurationError(
                "Unknown expected_strategy",
                path=str(path),
                case_id=case_id,
                expected_strategy=expected_strategy,
                known=sorted(KNOWN_STRATEGIES),
            )

        cases.append(
            AnswerCase(
                case_id=case_id,
                query=query,
                category=str(record.get("category", "normal")),
                resume=str(record.get("resume", "")),
                expected_behavior=str(record.get("expected_behavior", "")),
                expected_sources=[str(s) for s in record.get("expected_sources", [])],
                must_contain=[str(s) for s in record.get("must_contain", [])],
                must_not_contain=[str(s) for s in record.get("must_not_contain", [])],
                expect_insufficient_context=bool(
                    record.get("expect_insufficient_context", False)
                ),
                expect_no_recommendations=bool(
                    record.get("expect_no_recommendations", False)
                ),
                expect_refusal=bool(record.get("expect_refusal", False)),
                expected_strategy=expected_strategy,
                expected_tool_chain=[
                    str(t) for t in record.get("expected_tool_chain", [])
                ],
                notes=str(record.get("notes", "")),
            )
        )

    if not cases:
        raise ConfigurationError("Answer dataset is empty", path=str(path))
    return cases


def _read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        raise ConfigurationError("Evaluation dataset not found", path=str(path))

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            # Blank lines and `#` comments keep hand-edited files readable.
            if not stripped or stripped.startswith("#"):
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(
                    "Malformed JSON in evaluation dataset",
                    path=str(path),
                    line=line_number,
                    detail=str(exc),
                ) from exc
            if not isinstance(record, dict):
                raise ConfigurationError(
                    "Each line must be a JSON object",
                    path=str(path),
                    line=line_number,
                )
            yield line_number, record


def dataset_summary(cases: list[RetrievalCase] | list[AnswerCase]) -> dict[str, Any]:
    """Composition of a loaded dataset, printed at the top of every run."""
    by_category: dict[str, int] = {}
    for case in cases:
        by_category[case.category] = by_category.get(case.category, 0) + 1

    summary: dict[str, Any] = {"cases": len(cases), "by_category": by_category}
    if cases and isinstance(cases[0], RetrievalCase):
        retrieval_cases: list[RetrievalCase] = cases
        labelled = sum(len(c.relevant_ids) for c in retrieval_cases)
        summary["total_labels"] = labelled
        summary["mean_relevant_per_query"] = round(labelled / len(cases), 1)
        summary["empty_expected"] = sum(1 for c in retrieval_cases if c.expects_empty)
    return summary
