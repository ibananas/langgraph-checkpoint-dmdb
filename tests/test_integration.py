from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.base import create_checkpoint, empty_checkpoint
from langgraph.checkpoint.serde.types import TASKS
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from langgraph.checkpoint.dmdb import (
    AsyncDMDBSaver,
    AsyncShallowDMDBSaver,
    DMDBSaver,
    ShallowDMDBSaver,
)
from langgraph.store.dmdb import AsyncDMDBStore, DMDBStore

pytestmark = pytest.mark.integration


def _integration_params() -> dict[str, Any]:
    pytest.importorskip("dmPython")
    required = ("DM_HOST", "DM_USER", "DM_PASSWORD", "DM_SCHEMA")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        pytest.skip("Missing DM integration settings: " + ", ".join(missing))
    return {
        "host": os.environ["DM_HOST"],
        "port": int(os.environ.get("DM_PORT", "5236")),
        "user": os.environ["DM_USER"],
        "password": os.environ["DM_PASSWORD"],
        "schema": os.environ["DM_SCHEMA"],
    }


def _integration_saver() -> DMDBSaver:
    return DMDBSaver.from_conn_params(
        **_integration_params(),
    )


def _config(thread_id: str, checkpoint_id: str | None = None) -> dict[str, Any]:
    configurable = {"thread_id": thread_id, "checkpoint_ns": ""}
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _checkpoint(checkpoint_id: str, values: dict[str, Any]):
    checkpoint = empty_checkpoint()
    checkpoint["id"] = checkpoint_id
    checkpoint["channel_values"] = values
    checkpoint["channel_versions"] = {
        channel: index + 1 for index, channel in enumerate(values)
    }
    return checkpoint


def _new_store() -> DMDBStore:
    return DMDBStore.from_conn_params(
        host=os.environ["DM_HOST"],
        port=int(os.environ.get("DM_PORT", "5236")),
        user=os.environ["DM_USER"],
        password=os.environ["DM_PASSWORD"],
        schema=os.environ["DM_SCHEMA"],
    )


def test_real_dm_checkpoint_round_trip() -> None:
    saver = _integration_saver()
    thread_id = f"dmdb-integration-{uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"中文": [1, 2, 3]}
    checkpoint["channel_versions"] = {"中文": 1}
    setup_complete = False
    try:
        saver.setup()
        setup_complete = True
        saved = saver.put(
            config,
            checkpoint,
            {"source": "input", "step": 1},
            checkpoint["channel_versions"],
        )
        loaded = saver.get_tuple(saved)
        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == {"中文": [1, 2, 3]}
    finally:
        if setup_complete:
            saver.delete_thread(thread_id)
        saver.close()


def test_real_dm_large_batch_filter_and_writes() -> None:
    saver = _integration_saver()
    thread_id = f"dmdb-batch-{uuid4().hex}"
    values = {f"channel-{index}": [index, "中文"] for index in range(120)}
    checkpoint = _checkpoint("0001", values)
    try:
        saver.setup()
        saved = saver.put(
            _config(thread_id),
            checkpoint,
            {"source": "input", "large": "中" * (256 * 1024)},
            checkpoint["channel_versions"],
        )
        writes = [(f"write-{index}", {"index": index}) for index in range(120)]
        saver.put_writes(saved, writes, "batch-task")

        loaded = saver.get_tuple(saved)
        filtered = list(
            saver.list(
                _config(thread_id),
                filter={"source": "input"},
                limit=1,
            )
        )
        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == values
        assert len(loaded.pending_writes) == 120
        assert len(filtered) == 1
        assert len(filtered[0].metadata["large"]) == 256 * 1024
    finally:
        saver.delete_thread(thread_id)
        saver.close()


def test_real_dm_shallow_saver() -> None:
    saver = ShallowDMDBSaver.from_conn_params(**_integration_params())
    thread_id = f"dmdb-shallow-{uuid4().hex}"
    first = _checkpoint("0001", {"value": {"step": 1}})
    try:
        saver.setup()
        saved_first = saver.put(
            _config(thread_id), first, {"step": 1}, first["channel_versions"]
        )
        saver.put_writes(saved_first, [(TASKS, "send")], "task", "path")
        second = create_checkpoint(first, {}, 1, id="0002")
        second["channel_values"] = {"value": {"step": 2}}
        second["channel_versions"] = {"value": 2}
        saved_second = saver.put(
            saved_first, second, {"step": 2}, second["channel_versions"]
        )

        loaded = saver.get_tuple(saved_first)
        assert loaded is not None
        assert loaded.config == saved_second
        assert loaded.parent_config is None
        assert loaded.checkpoint["pending_sends"] == ["send"]
        assert loaded.checkpoint["channel_values"] == {"value": {"step": 2}}
        assert len(list(saver.list(_config(thread_id)))) == 1
    finally:
        saver.delete_thread(thread_id)
        saver.close()


def test_real_dm_store_contract() -> None:
    store = _new_store()
    root = f"dmdb-store-{uuid4().hex}"
    namespaces = ((root, "docs", "public"), (root, "docs", "private"))
    setup_complete = False
    try:
        store.setup()
        setup_complete = True
        store.put(namespaces[0], "one", {"score": 1, "tag": "public"})
        store.put(namespaces[1], "two", {"score": 2, "tag": "private"})

        item = store.get(namespaces[0], "one")
        results = store.search((root,), filter={"score": {"$gte": 2}})
        listed = store.list_namespaces(prefix=(root,), max_depth=2)
        assert item is not None and item.value["tag"] == "public"
        assert [result.key for result in results] == ["two"]
        assert listed == [(root, "docs")]
    finally:
        if setup_complete:
            for namespace, key in zip(namespaces, ("one", "two")):
                store.delete(namespace, key)
        store.close()


@pytest.mark.anyio
async def test_real_dm_async_saver_and_store() -> None:
    thread_id = f"dmdb-async-{uuid4().hex}"
    shallow_thread_id = f"dmdb-async-shallow-{uuid4().hex}"
    namespace = (f"dmdb-async-store-{uuid4().hex}",)
    saver = AsyncDMDBSaver.from_conn_params(**_integration_params())
    shallow = AsyncShallowDMDBSaver.from_conn_params(**_integration_params())
    store = AsyncDMDBStore.from_conn_params(**_integration_params())
    checkpoint = _checkpoint("0001", {"blob": [1, 2, 3]})
    try:
        await saver.setup()
        await shallow.setup()
        await store.setup()
        saved = await saver.aput(
            _config(thread_id),
            checkpoint,
            {"source": "async"},
            checkpoint["channel_versions"],
        )
        loaded = await saver.aget_tuple(saved)
        shallow_saved = await shallow.aput(
            _config(shallow_thread_id),
            checkpoint,
            {"source": "async-shallow"},
            checkpoint["channel_versions"],
        )
        shallow_loaded = await shallow.aget_tuple(shallow_saved)
        await store.aput(namespace, "key", {"value": "async"})
        item = await store.aget(namespace, "key")
        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == {"blob": [1, 2, 3]}
        assert shallow_loaded is not None
        assert shallow_loaded.checkpoint["channel_values"] == {"blob": [1, 2, 3]}
        assert item is not None and item.value == {"value": "async"}
    finally:
        await saver.adelete_thread(thread_id)
        await shallow.adelete_thread(shallow_thread_id)
        await store.adelete(namespace, "key")
        await saver.aclose()
        await shallow.aclose()
        await store.aclose()


def test_real_dm_concurrent_setup() -> None:
    def setup_once(_: int) -> None:
        saver = _integration_saver()
        try:
            saver.setup()
        finally:
            saver.close()

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(setup_once, range(8)))


def test_real_dm_concurrent_checkpoint_writes() -> None:
    saver = _integration_saver()
    thread_id = f"dmdb-concurrent-{uuid4().hex}"

    def write_checkpoint(index: int) -> None:
        checkpoint = _checkpoint(f"{index:04}", {"value": [index]})
        saver.put(
            _config(thread_id),
            checkpoint,
            {"index": index},
            checkpoint["channel_versions"],
        )

    try:
        saver.setup()
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(write_checkpoint, range(16)))
        results = list(saver.list(_config(thread_id)))
        assert len(results) == 16
        assert {item.metadata["index"] for item in results} == set(range(16))
    finally:
        saver.delete_thread(thread_id)
        saver.close()


class _GraphState(TypedDict):
    question: str
    answer: str


def _build_interrupt_graph(saver: DMDBSaver):
    def ask(state: _GraphState) -> dict[str, str]:
        return {"answer": str(interrupt(state["question"]))}

    builder = StateGraph(_GraphState)
    builder.add_node("ask", ask)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    return builder.compile(checkpointer=saver)


def test_real_dm_graph_interrupt_rebuild_and_resume() -> None:
    thread_id = f"dmdb-graph-{uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    saver_1 = _integration_saver()
    saver_2: DMDBSaver | None = None
    try:
        saver_1.setup()
        graph_1 = _build_interrupt_graph(saver_1)
        events = list(
            graph_1.stream(
                {"question": "continue?", "answer": ""},
                config,
                stream_mode="updates",
            )
        )
        assert events[-1]["__interrupt__"]
        saver_1.close()

        saver_2 = _integration_saver()
        graph_2 = _build_interrupt_graph(saver_2)
        result = graph_2.invoke(Command(resume="approved"), config)
        assert result["answer"] == "approved"
        assert graph_2.get_state(config).next == ()
        assert len(list(graph_2.get_state_history(config))) >= 3
    finally:
        cleanup = saver_2 or _integration_saver()
        try:
            cleanup.delete_thread(thread_id)
        finally:
            cleanup.close()
        saver_1.close()
