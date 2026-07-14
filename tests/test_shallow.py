from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.base import Checkpoint, create_checkpoint, empty_checkpoint
from langgraph.checkpoint.serde.types import TASKS

from langgraph.checkpoint.dmdb import (
    AsyncDMDBSaver,
    AsyncShallowDMDBSaver,
    ShallowDMDBSaver,
)
from tests.fakes import FakeConnection, FakeConnectionFactory, FakeDatabase


def _config(checkpoint_id: str | None = None) -> dict[str, Any]:
    configurable: dict[str, Any] = {
        "thread_id": "shallow-thread",
        "checkpoint_ns": "",
    }
    if checkpoint_id:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _checkpoint(checkpoint_id: str, value: Any) -> Checkpoint:
    checkpoint = empty_checkpoint()
    checkpoint["id"] = checkpoint_id
    checkpoint["channel_values"] = {"value": value}
    checkpoint["channel_versions"] = {"value": checkpoint_id}
    return checkpoint


def test_shallow_saver_retains_latest_checkpoint_and_pending_sends() -> None:
    database = FakeDatabase()
    saver = ShallowDMDBSaver(FakeConnectionFactory(database))
    saver.setup()

    first = _checkpoint("0001", {"step": 1})
    saved_first = saver.put(_config(), first, {"step": 1}, first["channel_versions"])
    saver.put_writes(saved_first, [(TASKS, "send")], "task", "path")
    second = create_checkpoint(first, {}, 1, id="0002")
    second["channel_values"] = {"value": {"step": 2}}
    second["channel_versions"] = {"value": "0002"}
    saved_second = saver.put(
        saved_first,
        second,
        {"step": 2},
        second["channel_versions"],
    )

    result = saver.get_tuple(saved_first)
    assert result is not None
    assert result.config == saved_second
    assert result.parent_config is None
    assert result.checkpoint["channel_values"] == {"value": {"step": 2}}
    assert result.checkpoint["pending_sends"] == ["send"]
    assert len(list(saver.list(_config()))) == 1
    assert len(database.checkpoints) == 1
    assert len(database.blobs) == 1


@pytest.mark.anyio
async def test_async_saver_and_async_shallow_saver() -> None:
    for saver_class in (AsyncDMDBSaver, AsyncShallowDMDBSaver):
        database = FakeDatabase()
        factory = FakeConnectionFactory(database)
        saver = saver_class(factory)
        await saver.setup()
        checkpoint = _checkpoint("0001", [1, 2, 3])
        saved = await saver.aput(
            _config(), checkpoint, {"source": "input"}, checkpoint["channel_versions"]
        )
        await saver.aput_writes(saved, [("result", {"ok": True})], "task")

        loaded = await saver.aget_tuple(saved)
        listed = [item async for item in saver.alist(_config())]
        await saver.adelete_thread("shallow-thread")
        await saver.aclose()

        assert loaded is not None
        assert loaded.checkpoint["channel_values"] == {"value": [1, 2, 3]}
        assert loaded.pending_writes == [("task", "result", {"ok": True})]
        assert len(listed) == 1
        assert all(connection.closed for connection in factory.connections)


def test_async_saver_rejects_shared_direct_connection() -> None:
    with pytest.raises(TypeError, match="connection factory"):
        AsyncDMDBSaver(FakeConnection(FakeDatabase()))  # type: ignore[arg-type]
