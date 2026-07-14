from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager

from langgraph.store.dmdb import AsyncDMDBStore, DMDBStore
from tests.dmdb_fakes import FakeConnectionFactory, FakeDatabase


@contextmanager
def _store_dmdb() -> Iterator[DMDBStore]:
    store = DMDBStore(FakeConnectionFactory(FakeDatabase()))
    store.setup()
    try:
        yield store
    finally:
        store.close()


@asynccontextmanager
async def _store_async_dmdb() -> AsyncIterator[AsyncDMDBStore]:
    store = AsyncDMDBStore(FakeConnectionFactory(FakeDatabase()))
    await store.setup()
    try:
        yield store
    finally:
        await store.aclose()


__all__ = ["_store_async_dmdb", "_store_dmdb"]
