"""CareerLens: a grounded job-search assistant.

The package is layered so that probabilistic components (the LLM) are always
wrapped in deterministic ones (validation, retrieval, citation checking):

    api           HTTP surface: auth, rate limiting, request/response schemas
    application   use cases that orchestrate the layers below
    agents        bounded tool-calling loop + the deterministic workflow
    llm           provider-agnostic client, prompt registry, structured output
    retrieval     ingestion, chunking, hybrid search, reranking, context build
    domain        pure data types and deterministic scoring rules
    security      untrusted-input handling and policy enforcement
    observability structured logs, metrics, trace context
    evaluation    retrieval + answer quality harness
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
