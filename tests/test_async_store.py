from __future__ import annotations

import pytest
from langgraph.store.base import GetOp, ListNamespacesOp, PutOp, SearchOp

from langgraph.store.dmdb import AsyncDMDBStore
from tests.fakes import FakeConnectionFactory, FakeDatabase


@pytest.mark.anyio
async def test_async_store_large_batch_and_order() -> None:
    store = AsyncDMDBStore(FakeConnectionFactory(FakeDatabase()))
    await store.setup()
    puts = [
        PutOp(("batch", str(index % 5)), f"key-{index}", {"index": index})
        for index in range(120)
    ]
    put_results = await store.abatch(puts)
    results = await store.abatch(
        [
            GetOp(("batch", "0"), "key-0"),
            SearchOp(("batch",), {"index": {"$gte": 115}}, 10, 0),
            ListNamespacesOp(None, None, 100, 0),
        ]
    )
    await store.aclose()

    assert put_results == [None] * 120
    assert results[0] is not None and results[0].value == {"index": 0}
    assert {item.value["index"] for item in results[1]} == set(range(115, 120))
    assert len(results[2]) == 5


@pytest.mark.anyio
async def test_async_store_supports_sync_calls_without_shared_connection() -> None:
    factory = FakeConnectionFactory(FakeDatabase())
    store = AsyncDMDBStore(factory)
    await store.setup()

    store.put(("sync",), "key", {"value": True})
    loaded = store.get(("sync",), "key")
    store.delete(("sync",), "key")
    await store.aclose()

    assert loaded is not None and loaded.value == {"value": True}
    assert all(connection.closed for connection in factory.connections)
