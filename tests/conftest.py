"""Shared fixtures.

Two principles govern this suite:

**Nothing reaches the network.** Every test runs against `FakeProvider` and an
in-memory vector store. No API key, no cost, no flakiness from a provider
outage. Tests that would need a real model are marked `live` and deselected by
default.

**The fake is a provider, not a mock.** Tests exercise the same
`RoutedLLMClient` -> provider path production uses, so retry, budget, caching,
metrics and structured-output validation are all genuinely covered rather than
patched out.
"""

from __future__ import annotations

import pytest

from careerlens.config import Settings, get_settings
from careerlens.domain.models import (
    EmploymentType,
    JobPosting,
    Seniority,
    WorkMode,
)
from careerlens.infrastructure.providers.fake_provider import FakeProvider
from careerlens.infrastructure.vector_store import InMemoryVectorStore
from careerlens.llm.cache import CompletionCache
from careerlens.llm.reliability import RequestBudget
from careerlens.llm.routing import RoutedLLMClient
from careerlens.retrieval.chunking import ChunkingConfig, chunk_posting
from careerlens.retrieval.embeddings import HashingEmbedder
from careerlens.retrieval.indexing import RetrievalIndex
from careerlens.retrieval.lexical import BM25Index
from careerlens.retrieval.retriever import HybridRetriever


def pytest_collection_modifyitems(config, items):  # type: ignore[no-untyped-def]
    """Deselect `live` tests unless explicitly requested.

    They cost money. Opting in is `pytest -m live`.
    """
    if config.getoption("-m"):
        return
    skip_live = pytest.mark.skip(reason="needs credentials; run with `pytest -m live`")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@pytest.fixture
def settings(tmp_path) -> Settings:  # type: ignore[no-untyped-def]
    """Settings pinned to the fake provider and a temporary index directory.

    Built from the real configuration so that a mistake in `configs/*.yaml`
    surfaces in the test suite, then overridden where a test needs isolation.
    """
    base = get_settings()
    overridden = base.model_copy(deep=True)
    object.__setattr__(overridden, "index_dir", tmp_path / "index")
    overridden.llm.provider = "fake"
    overridden.llm.roles = dict.fromkeys(overridden.llm.roles, "fake")
    overridden.observability.log_format = "console"
    return overridden


@pytest.fixture
def budget() -> RequestBudget:
    return RequestBudget(max_tokens=50_000, max_cost_usd=1.0, max_calls=20)


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def llm_client(settings: Settings, fake_provider: FakeProvider) -> RoutedLLMClient:
    return RoutedLLMClient(
        settings=settings,
        providers={"fake": fake_provider},
        cache=CompletionCache(max_entries=0),  # off by default; opt in per test
    )


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
@pytest.fixture
def postings() -> list[JobPosting]:
    """A small corpus with deliberate structure.

    Contains near-duplicates (two SRE roles at different companies), one remote
    role, a range of seniorities, and one posting from an unrelated field --
    enough to exercise consolidation, filtering, and the relevance floor.
    """

    def make(
        job_id: str,
        title: str,
        company: str,
        location: str,
        body: str,
        seniority: Seniority = Seniority.UNKNOWN,
        work_mode: WorkMode = WorkMode.UNKNOWN,
        employment: EmploymentType = EmploymentType.FULL_TIME,
    ) -> JobPosting:
        return JobPosting(
            job_id=job_id,
            title=title,
            company=company,
            location=location,
            description=body,
            url=f"https://example.test/{job_id}",
            seniority=seniority,
            employment_type=employment,
            work_mode=work_mode,
        )

    return [
        make(
            "job-001",
            "Senior Site Reliability Engineer",
            "Northwind",
            "Austin, TX",
            "We run Kubernetes at scale. You will own SLOs, incident response, "
            "and our Terraform estate. Requirements: 5+ years SRE or platform "
            "engineering, strong Go or Python, deep Linux knowledge, "
            "Prometheus and Grafana. " * 4,
            seniority=Seniority.SENIOR,
        ),
        make(
            "job-002",
            "Site Reliability Engineer",
            "Cloudscape",
            "Remote, United States",
            "Join our platform team. Kubernetes, Terraform, observability with "
            "Prometheus. On-call rotation. We value reliability engineering "
            "fundamentals and blameless postmortems. " * 4,
            seniority=Seniority.MID,
            work_mode=WorkMode.REMOTE,
        ),
        make(
            "job-003",
            "Senior Data Engineer",
            "Vela Analytics",
            "New York, NY",
            "Build streaming pipelines with Kafka and Spark Structured "
            "Streaming. Airflow orchestration, dbt, Snowflake. Python and SQL "
            "throughout. 5+ years experience required. " * 4,
            seniority=Seniority.SENIOR,
        ),
        make(
            "job-004",
            "Junior Frontend Developer",
            "Bright Studio",
            "Berlin, Germany",
            "Work on our React and TypeScript application. You will build UI "
            "components, write tests, and collaborate with designers. Recent "
            "graduates welcome. " * 4,
            seniority=Seniority.ENTRY,
        ),
        make(
            "job-005",
            "Machine Learning Engineer",
            "Vector Labs",
            "Remote",
            "Train and deploy PyTorch models for recommendation. Feature "
            "stores, model serving, MLflow. You will work with large datasets "
            "and production inference. " * 4,
            seniority=Seniority.MID,
            work_mode=WorkMode.REMOTE,
        ),
        make(
            "job-006",
            "Pastry Chef",
            "Boulangerie Rue",
            "Lyon, France",
            "Prepare viennoiserie and laminated doughs each morning. Manage "
            "fermentation schedules, maintain kitchen hygiene standards, and "
            "train junior bakers in classical technique. " * 4,
            seniority=Seniority.MID,
            employment=EmploymentType.FULL_TIME,
        ),
    ]


@pytest.fixture
def retrieval_index(postings: list[JobPosting]) -> RetrievalIndex:
    """An in-memory index over the fixture corpus.

    Uses `HashingEmbedder`: deterministic, instant, no model download. It has no
    semantic ability, so tests built on it assert on *mechanics* -- filtering,
    consolidation, fusion arithmetic, dedup -- never on retrieval quality.
    Quality is measured by the evaluation harness against the real embedder.
    """
    embedder = HashingEmbedder(dimension=128)
    store = InMemoryVectorStore()
    config = ChunkingConfig(chunk_size=600, chunk_overlap=80, min_chunk_chars=100)

    chunks = [c for posting in postings for c in chunk_posting(posting, config)]
    store.upsert(
        ids=[c.chunk_id for c in chunks],
        texts=[c.text for c in chunks],
        embeddings=embedder.embed_documents([c.text for c in chunks]),
        metadatas=[
            {
                **c.posting.as_metadata(),
                "chunk_id": c.chunk_id,
                "chunk_ordinal": c.ordinal,
            }
            for c in chunks
        ],
    )
    store.set_fingerprint("test-fingerprint")

    return RetrievalIndex(
        store=store,
        lexical=BM25Index.build({c.chunk_id: c.text for c in chunks}),
        embedder=embedder,
        fingerprint="test-fingerprint",
    )


@pytest.fixture
def retriever(retrieval_index: RetrievalIndex, settings: Settings) -> HybridRetriever:
    config = settings.retrieval.model_copy(
        update={
            "embedding_dim": 128,
            # The hashing embedder produces similarities in a different range
            # from a real model, so the calibrated production floors would
            # discard everything. Mechanics are what these tests measure.
            "min_query_similarity": 0.0,
            "min_job_similarity": 0.0,
        }
    )
    return HybridRetriever(retrieval_index, config)


@pytest.fixture
def resume_text() -> str:
    return (
        "Alex Rivera\n"
        "Site Reliability Engineer\n\n"
        "Summary: 6 years running production infrastructure.\n\n"
        "Experience:\n"
        "- Senior SRE, Halcyon Systems (2020-present). Kubernetes, Terraform, "
        "Prometheus, Go tooling, incident command.\n"
        "- DevOps Engineer, Vela Logistics (2018-2020). AWS, Docker, Jenkins, "
        "Python automation.\n\n"
        "Skills: Kubernetes, Terraform, Prometheus, Go, Python, AWS, Docker, "
        "Linux, CI/CD.\n\n"
        "Education: BSc Computer Science, 2018."
    )
