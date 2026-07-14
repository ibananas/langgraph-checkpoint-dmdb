from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from uuid import UUID

import pytest
from pytest_mock import MockerFixture

from langgraph.cache.base import BaseCache
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from langgraph.types import Durability
from tests.conftest_checkpointer import (
    _checkpointer_async_dmdb,
    _checkpointer_dmdb,
)
from tests.conftest_store import _store_async_dmdb, _store_dmdb


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def deterministic_uuids(mocker: MockerFixture) -> MockerFixture:
    side_effect = (
        UUID(f"00000000-0000-4000-8000-{index:012}", version=4)
        for index in range(10000)
    )
    return mocker.patch("uuid.uuid4", side_effect=side_effect)


@pytest.fixture(params=["sync", "async", "exit"])
def durability(request: pytest.FixtureRequest) -> Durability:
    return request.param


@pytest.fixture
def cache() -> Iterator[BaseCache]:
    yield InMemoryCache()


@pytest.fixture
def sync_store() -> Iterator[BaseStore]:
    with _store_dmdb() as store:
        yield store


@pytest.fixture
async def async_store() -> AsyncIterator[BaseStore]:
    async with _store_async_dmdb() as store:
        yield store


@pytest.fixture
def sync_checkpointer() -> Iterator[BaseCheckpointSaver]:
    with _checkpointer_dmdb() as checkpointer:
        yield checkpointer


@pytest.fixture
async def async_checkpointer() -> AsyncIterator[BaseCheckpointSaver]:
    async with _checkpointer_async_dmdb() as checkpointer:
        yield checkpointer
