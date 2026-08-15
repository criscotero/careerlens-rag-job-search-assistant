"""Evaluation harness.

Retrieval and answer quality are measured separately and on purpose. A RAG
system that answers badly can be failing at retrieval, at generation, or at
both, and a single end-to-end score cannot tell you which. Retrieval evaluation
here is deterministic, free, and gates CI; answer evaluation costs money and is
triggered manually.
"""

from careerlens.evaluation.datasets import (
    AnswerCase,
    RetrievalCase,
    dataset_summary,
    load_answer_cases,
    load_retrieval_cases,
)
from careerlens.evaluation.evaluators import (
    JUDGE_LIMITATIONS,
    DeterministicReport,
    check_tool_chain,
    evaluate_deterministic,
    hallucination_rate,
    pass_rate,
)
from careerlens.evaluation.judge import AnswerJudge, JudgeOutcome
from careerlens.evaluation.metrics import (
    AggregateMetrics,
    RetrievalMetrics,
    aggregate,
    evaluate_ranking,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from careerlens.evaluation.runners import (
    AnswerRunner,
    RetrievalRunner,
    RunResult,
    answer_run_failures,
    compare_runs,
)

__all__ = [
    "JUDGE_LIMITATIONS",
    "AggregateMetrics",
    "AnswerCase",
    "AnswerJudge",
    "AnswerRunner",
    "DeterministicReport",
    "JudgeOutcome",
    "RetrievalCase",
    "RetrievalMetrics",
    "RetrievalRunner",
    "RunResult",
    "aggregate",
    "answer_run_failures",
    "check_tool_chain",
    "compare_runs",
    "dataset_summary",
    "evaluate_deterministic",
    "evaluate_ranking",
    "hallucination_rate",
    "load_answer_cases",
    "load_retrieval_cases",
    "ndcg_at_k",
    "pass_rate",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
