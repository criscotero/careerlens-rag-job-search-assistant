"""Vector-store implementations behind one protocol."""

from careerlens.infrastructure.vector_store.base import (
    StoredChunk,
    VectorMatch,
    VectorStore,
)
from careerlens.infrastructure.vector_store.chroma_store import ChromaVectorStore
from careerlens.infrastructure.vector_store.memory_store import InMemoryVectorStore

__all__ = [
    "ChromaVectorStore",
    "InMemoryVectorStore",
    "StoredChunk",
    "VectorMatch",
    "VectorStore",
]
