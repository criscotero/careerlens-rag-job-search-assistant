"""Adapters to the outside world: model providers and the vector store.

Everything here is replaceable without touching the layers above it, which is
what lets the whole system run offline against `FakeProvider` and an in-memory
index.
"""
