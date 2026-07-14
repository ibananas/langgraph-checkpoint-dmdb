from __future__ import annotations

import json
from typing import Any

import pytest
from langgraph.store.base import (
    GetOp,
    ListNamespacesOp,
    MatchCondition,
    PutOp,
    SearchOp,
)

from langgraph.store.dmdb import AsyncDMDBStore, DMDBStore
from tests.fakes import FakeConnectionFactory, FakeDatabase


@pytest.fixture
def store() -> DMDBStore:
    value = DMDBStore(FakeConnectionFactory(FakeDatabase()))
    value.setup()
    return value


def test_store_setup_crud_and_custom_deserializer() -> None:
    database = FakeDatabase()
    factory = FakeConnectionFactory(database)
    calls: list[bytes] = []

    def deserialize(value: bytes) -> dict[str, Any]:
        calls.append(value)
        return json.loads(value)

    store = DMDBStore(factory, deserializer=deserialize)
    store.setup()
    store.setup()
    namespace = ("用户", "documents")
    store.put(namespace, "doc", {"title": "first"})
    first = store.get(namespace, "doc")
    store.put(namespace, "doc", {"title": "second"})
    second = store.get(namespace, "doc")
    store.delete(namespace, "doc")

    assert first is not None and first.value == {"title": "first"}
    assert second is not None and second.value == {"title": "second"}
    assert second.created_at == first.created_at
    assert second.updated_at >= first.updated_at
    assert store.get(namespace, "doc") is None
    assert calls
    assert database.store_migrations == {0, 1, 2}
    assert all(connection.closed for connection in factory.connections)


def test_store_batch_order_search_filters_and_delete(store: DMDBStore) -> None:
    store.put(("test", "docs"), "one", {"score": 1, "author": {"name": "Ada"}})
    store.put(("test", "docs"), "two", {"score": 2, "author": {"name": "Bo"}})
    store.put(("test", "images"), "three", {"score": 3, "author": {"name": "Ada"}})

    results = store.batch(
        [
            GetOp(("test", "docs"), "one"),
            PutOp(("test", "docs"), "two", {"score": 20}),
            SearchOp(("test",), {"score": {"$gte": 2}}, 10, 0),
            SearchOp(("test",), {"author.name": "Ada"}, 1, 1),
            PutOp(("test", "docs"), "one", None),
        ]
    )

    assert results[0] is not None and results[0].value["score"] == 1
    assert results[1] is None
    assert {item.key for item in results[2]} == {"two", "three"}
    assert len(results[3]) == 1
    assert results[4] is None
    assert store.get(("test", "docs"), "one") is None
    assert store.get(("test", "docs"), "two").value == {"score": 20}  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        ("$eq", {"two"}),
        ("$ne", {"one"}),
        ("$gt", {"one"}),
        ("$gte", {"one", "two"}),
        ("$lt", set()),
        ("$lte", {"two"}),
    ],
)
def test_store_search_comparison_operators(
    store: DMDBStore, operator: str, expected: set[str]
) -> None:
    store.put(("operators",), "one", {"score": 2})
    store.put(("operators",), "two", {"score": 1})

    results = store.search(
        ("operators",),
        filter={"score": {operator: 1}},
    )

    assert {item.key for item in results} == expected


def test_store_batch_rolls_back_all_writes() -> None:
    database = FakeDatabase()
    store = DMDBStore(FakeConnectionFactory(database))
    store.setup()
    database.fail_sql_contains = "MERGE INTO LANGGRAPH_STORE"
    database.fail_sql_match_number = 2

    with pytest.raises(RuntimeError, match="injected"):
        store.batch(
            [
                PutOp(("rollback",), "one", {"value": 1}),
                PutOp(("rollback",), "two", {"value": 2}),
            ]
        )

    assert database.store_items == {}


def test_store_list_namespaces(store: DMDBStore) -> None:
    namespaces = (
        ("test", "documents", "public"),
        ("test", "documents", "private"),
        ("test", "images", "public"),
        ("prod", "documents", "public"),
    )
    for index, namespace in enumerate(namespaces):
        store.put(namespace, str(index), {"index": index})

    assert store.list_namespaces(prefix=("test",)) == sorted(namespaces[:3])
    assert store.list_namespaces(suffix=("public",)) == sorted(
        (namespaces[0], namespaces[2], namespaces[3])
    )
    assert store.list_namespaces(prefix=("*", "documents")) == sorted(
        (namespaces[0], namespaces[1], namespaces[3])
    )
    assert store.list_namespaces(max_depth=2) == sorted(
        {namespace[:2] for namespace in namespaces}
    )
    page = store.batch(
        [ListNamespacesOp((MatchCondition("prefix", ("test",)),), None, 1, 1)]
    )[0]
    assert page == sorted(namespaces[:3])[1:2]


@pytest.mark.anyio
async def test_async_store_complete_api() -> None:
    factory = FakeConnectionFactory(FakeDatabase())
    store = AsyncDMDBStore(factory)
    await store.setup()
    async with store:
        await store.aput(("async",), "one", {"value": 1})
        loaded = await store.aget(("async",), "one")
        found = await store.asearch(("async",), filter={"value": {"$eq": 1}})
        namespaces = await store.alist_namespaces(prefix=("async",))
        await store.adelete(("async",), "one")

    assert loaded is not None and loaded.value == {"value": 1}
    assert [item.key for item in found] == ["one"]
    assert namespaces == [("async",)]
    assert all(connection.closed for connection in factory.connections)
