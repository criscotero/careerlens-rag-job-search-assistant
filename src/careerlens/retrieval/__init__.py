"""Retrieval: corpus in, ranked and citable job postings out.

The pipeline is documented end to end in `retriever.py`. The short version:
clean and chunk postings, embed them locally, index them in Chroma alongside a
BM25 index, then fuse dense and lexical results, consolidate chunks back into
postings, and rerank for diversity.
"""

from careerlens.retrieval.chunking import ChunkingConfig, chunk_posting, split_text
from careerlens.retrieval.cleaning import clean_description, clean_field
from careerlens.retrieval.context import (
    BuiltContext,
    build_context,
    render_conversation,
)
from careerlens.retrieval.embeddings import EmbeddingModel, get_embedder
from careerlens.retrieval.indexing import (
    IndexBuildResult,
    RetrievalIndex,
    build_index,
    index_exists,
    open_index,
)
from careerlens.retrieval.ingestion import IngestionReport, load_postings
from careerlens.retrieval.lexical import BM25Index, reciprocal_rank_fusion, tokenize
from careerlens.retrieval.retriever import (
    HybridRetriever,
    RetrievalRequest,
    RetrievalResult,
    build_filter,
    build_query,
    fetch_posting,
)

__all__ = [
    "BM25Index",
    "BuiltContext",
    "ChunkingConfig",
    "EmbeddingModel",
    "HybridRetriever",
    "IndexBuildResult",
    "IngestionReport",
    "RetrievalIndex",
    "RetrievalRequest",
    "RetrievalResult",
    "build_context",
    "build_filter",
    "build_index",
    "build_query",
    "chunk_posting",
    "clean_description",
    "clean_field",
    "fetch_posting",
    "get_embedder",
    "index_exists",
    "load_postings",
    "open_index",
    "reciprocal_rank_fusion",
    "render_conversation",
    "split_text",
    "tokenize",
]
