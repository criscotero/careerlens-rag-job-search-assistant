"""Introspection endpoints.

These exist because "which prompt version produced this answer?" and "what is
this index actually built from?" are the first two questions asked when an AI
system behaves unexpectedly, and neither should require SSH access to answer.

Authenticated, and they return configuration *shape* -- never a secret, never a
prompt body. The prompt manifest lists names, versions and purposes; the text
lives in the repository where it belongs under review.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from careerlens import __version__
from careerlens.api.dependencies import Authenticated, Container
from careerlens.api.schemas.common import ErrorResponse
from careerlens.llm.prompts import get_registry

router = APIRouter(
    prefix="/v1/admin",
    tags=["introspection"],
    responses={401: {"model": ErrorResponse}},
)


@router.get("/prompts", summary="Prompt registry manifest")
async def list_prompts(_auth: Authenticated) -> dict[str, Any]:
    """Every prompt with its version and purpose.

    Responses record `prompt_version`, so this is what turns that field into
    something a reader can resolve.
    """
    registry = get_registry()
    return {"count": len(registry), "prompts": registry.manifest()}


@router.get("/config", summary="Effective non-secret configuration")
async def effective_config(
    container: Container, _auth: Authenticated
) -> dict[str, Any]:
    """The configuration the process is actually running with.

    Enumerated field by field rather than dumped, so a secret added to
    `Settings` later cannot leak here by default. The model registry is included
    with prices, because "which model is this, and what does it cost" is exactly
    what someone debugging a bill needs.
    """
    settings = container.settings
    return {
        "version": __version__,
        "environment": settings.environment,
        "llm": {
            "provider": settings.llm.provider,
            "roles": settings.llm.roles,
            "temperature": settings.llm.temperature,
            "max_output_tokens": settings.llm.max_output_tokens,
            "request_timeout_s": settings.llm.request_timeout_s,
            "max_attempts": settings.llm.max_attempts,
            "request_token_budget": settings.llm.request_token_budget,
            "request_cost_budget_usd": settings.llm.request_cost_budget_usd,
            "cache_enabled": settings.llm.cache_enabled,
            "max_concurrency": settings.llm.max_concurrency,
        },
        "models": {
            alias: {
                "provider": spec.provider,
                "model": spec.model,
                "context_window": spec.context_window,
                "input_usd_per_mtok": spec.input_usd_per_mtok,
                "output_usd_per_mtok": spec.output_usd_per_mtok,
            }
            for alias, spec in settings.models.items()
        },
        "retrieval": {
            "embedding_model": settings.retrieval.embedding_model,
            "embedding_backend": settings.retrieval.embedding_backend,
            "collection": settings.retrieval.collection,
            "hybrid_enabled": settings.retrieval.hybrid_enabled,
            "dense_candidates": settings.retrieval.dense_candidates,
            "lexical_candidates": settings.retrieval.lexical_candidates,
            "rrf_k": settings.retrieval.rrf_k,
            "top_k_jobs": settings.retrieval.top_k_jobs,
            "max_chunks_per_job": settings.retrieval.max_chunks_per_job,
            "rerank_enabled": settings.retrieval.rerank_enabled,
            "mmr_lambda": settings.retrieval.mmr_lambda,
        },
        "chunking": {
            "chunk_size": settings.chunking.chunk_size,
            "chunk_overlap": settings.chunking.chunk_overlap,
        },
        "agent": {
            "enabled": settings.agent.enabled,
            "max_iterations": settings.agent.max_iterations,
            "max_wall_clock_s": settings.agent.max_wall_clock_s,
            "max_tool_calls": settings.agent.max_tool_calls,
            "allowed_tools": settings.agent.allowed_tools,
        },
        "security": {
            "sanitize_retrieved_documents": (
                settings.security.sanitize_retrieved_documents
            ),
            "enforce_citation_grounding": settings.security.enforce_citation_grounding,
            "redact_pii_in_logs": settings.security.redact_pii_in_logs,
            "auth_enabled": bool(settings.api.api_keys),
        },
    }


@router.get("/index", summary="Index status and provenance")
async def index_status(container: Container, _auth: Authenticated) -> dict[str, Any]:
    """What the index contains and how it was built.

    The fingerprint is the useful field: it is what `open_index` compares
    against the running configuration, so a mismatch here explains a refusal to
    start serving.
    """
    if not container.index_ready or container.index is None:
        return {"available": False, "error": container.index_error}

    index = container.index
    return {
        "available": True,
        "chunks": index.size,
        "stored_fingerprint": index.stored_fingerprint,
        "expected_fingerprint": container.settings.index_fingerprint,
        "fingerprint_verified": index.stored_fingerprint
        == container.settings.index_fingerprint,
        "hybrid_available": index.hybrid_available,
        "lexical_chunks": index.lexical.size if index.lexical else 0,
        "embedding_model": index.embedder.name,
        "embedding_dimension": index.embedder.dimension,
        "directory": str(container.settings.index_dir),
    }


@router.get("/stats", summary="Runtime counters")
async def runtime_stats(container: Container, _auth: Authenticated) -> dict[str, Any]:
    """Live in-process state. Prometheus is at /metrics; this is for eyeballing."""
    return {
        "sessions": container.sessions.stats(),
        "llm_client": container.client.stats(),
    }
