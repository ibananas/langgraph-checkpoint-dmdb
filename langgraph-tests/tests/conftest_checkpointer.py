from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager

from langgraph.checkpoint.dmdb import AsyncDMDBSaver, DMDBSaver
from tests.dmdb_fakes import FakeConnectionFactory, FakeDatabase


@contextmanager
def _checkpointer_dmdb() -> Iterator[DMDBSaver]:
    saver = DMDBSaver(FakeConnectionFactory(FakeDatabase()))
    saver.setup()
    try:
        yield saver
    finally:
        saver.close()


@asynccontextmanager
async def _checkpointer_async_dmdb() -> AsyncIterator[AsyncDMDBSaver]:
    saver = AsyncDMDBSaver(FakeConnectionFactory(FakeDatabase()))
    await saver.setup()
    try:
        yield saver
    finally:
        await saver.aclose()


__all__ = ["_checkpointer_async_dmdb", "_checkpointer_dmdb"]
