from __future__ import annotations

import threading
from copy import deepcopy
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    Checkpoint,
    create_checkpoint,
    empty_checkpoint,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.serde.types import TASKS

from langgraph.checkpoint.dmdb import DMDBSaver
from tests.fakes import FakeConnection, FakeConnectionFactory, FakeDatabase


@pytest.fixture
def database() -> FakeDatabase:
    return FakeDatabase()


@pytest.fixture
def factory(database: FakeDatabase) -> FakeConnectionFactory:
    return FakeConnectionFactory(database)


@pytest.fixture
def saver(factory: FakeConnectionFactory) -> DMDBSaver:
    value = DMDBSaver(factory, schema="test_schema")
    value.setup()
    return value


def _config(
    thread_id: str = "thread-1",
    checkpoint_ns: str = "",
    checkpoint_id: str | None = None,
) -> RunnableConfig:
    configurable: dict[str, Any] = {
        "thread_id": thread_id,
        "checkpoint_ns": checkpoint_ns,
    }
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _checkpoint(checkpoint_id: str, values: dict[str, Any] | None = None) -> Checkpoint:
    checkpoint = empty_checkpoint()
    checkpoint["id"] = checkpoint_id
    checkpoint["channel_values"] = values or {}
    checkpoint["channel_versions"] = {
        channel: index + 1 for index, channel in enumerate(checkpoint["channel_values"])
    }
    return checkpoint


def test_setup_is_idempotent(
    saver: DMDBSaver, database: FakeDatabase, factory: FakeConnectionFactory
) -> None:
    saver.setup()

    assert database.tables == {
        "checkpoint_migrations",
        "checkpoints",
        "checkpoint_blobs",
        "checkpoint_writes",
    }
    assert len(database.indexes) == 2
    assert database.migrations == set(range(len(saver.MIGRATIONS)))
    assert all(connection.closed for connection in factory.connections)


def test_setup_recovers_missing_migration_records(
    saver: DMDBSaver, database: FakeDatabase
) -> None:
    database.migrations.clear()

    saver.setup()

    assert database.migrations == set(range(len(saver.MIGRATIONS)))


def test_setup_rejects_existing_table_with_missing_columns(
    saver: DMDBSaver, database: FakeDatabase
) -> None:
    database.table_columns["checkpoints"].remove("metadata")

    with pytest.raises(RuntimeError, match="checkpoints.*metadata"):
        saver.setup()


def test_put_get_and_list_round_trip(saver: DMDBSaver) -> None:
    checkpoint = _checkpoint(
        "0002",
        {
            "primitive": "中文",
            "blob": [1, 2, {"key": "value"}],
            "none": None,
        },
    )
    config = _config()
    saved = saver.put(
        config,
        checkpoint,
        {"source": "input", "step": 1, "nested": {"key": "value"}},
        checkpoint["channel_versions"],
    )

    result = saver.get_tuple(saved)
    assert result is not None
    assert result.config == saved
    assert result.checkpoint["channel_values"] == checkpoint["channel_values"]
    assert result.metadata["nested"] == {"key": "value"}
    assert saver.get(_config()) == result.checkpoint
    assert [item.config for item in saver.list(_config())] == [saved]


def test_put_does_not_mutate_checkpoint(saver: DMDBSaver) -> None:
    checkpoint = _checkpoint("0001", {"blob": [1, 2, 3]})
    original = deepcopy(checkpoint)

    saver.put(_config(), checkpoint, {}, checkpoint["channel_versions"])

    assert checkpoint == original


def test_list_filter_before_limit_and_namespaces(saver: DMDBSaver) -> None:
    first = _checkpoint("0001")
    second = _checkpoint("0002")
    third = _checkpoint("0003")
    inner = _checkpoint("0002")
    saver.put(_config(), first, {"source": "input", "score": 1}, {})
    saver.put(
        _config(checkpoint_id="0001"),
        second,
        {"source": "loop", "score": 2, "nested": {"ok": True}},
        {},
    )
    saver.put(
        _config(checkpoint_id="0002"),
        third,
        {"source": "loop", "score": 3},
        {},
    )
    saver.put(
        _config(checkpoint_ns="inner"),
        inner,
        {"source": "loop", "score": 4},
        {},
    )

    filtered = list(
        saver.list(
            {"configurable": {"thread_id": "thread-1"}},
            filter={"source": "loop"},
            before=_config(checkpoint_id="0003"),
            limit=2,
        )
    )
    assert len(filtered) == 2
    assert {item.metadata["score"] for item in filtered} == {2, 4}
    assert (
        list(saver.list(None, filter={"nested": {"ok": True}}))[0].metadata["score"]
        == 2
    )
    assert list(saver.list(None, limit=0)) == []
    with pytest.raises(ValueError, match="negative"):
        list(saver.list(None, limit=-1))


def test_metadata_null_chars_are_removed_recursively(saver: DMDBSaver) -> None:
    saved = saver.put(
        _config(),
        _checkpoint("0001"),
        {"source": "input", "nested": {"value": "\x00abc"}},
        {},
    )

    result = saver.get_tuple(saved)
    assert result is not None
    assert result.metadata["nested"] == {"value": "abc"}
    assert len(list(saver.list(None, filter={"nested": {"value": "abc"}}))) == 1


def test_pending_writes_and_insert_ignore_semantics(saver: DMDBSaver) -> None:
    saved = saver.put(_config(), _checkpoint("0001"), {}, {})
    saver.put_writes(saved, [("channel", "first"), ("other", [1, 2])], "task")
    saver.put_writes(saved, [("channel", "second")], "task")

    result = saver.get_tuple(saved)
    assert result is not None
    assert result.pending_writes == [
        ("task", "channel", "first"),
        ("task", "other", [1, 2]),
    ]


def test_special_writes_update_on_conflict(saver: DMDBSaver) -> None:
    saved = saver.put(_config(), _checkpoint("0001"), {}, {})
    saver.put_writes(saved, [("__error__", "first")], "task")
    saver.put_writes(saved, [("__error__", "second")], "task")

    result = saver.get_tuple(saved)
    assert result is not None
    assert result.pending_writes == [("task", "__error__", "second")]


def test_pending_sends_are_loaded_from_parent(saver: DMDBSaver) -> None:
    checkpoint_0 = _checkpoint("0001")
    checkpoint_0["v"] = 3
    saved_0 = saver.put(_config(), checkpoint_0, {}, {})
    saver.put_writes(saved_0, [(TASKS, "send-1"), (TASKS, "send-2")], "task-1")
    saver.put_writes(saved_0, [(TASKS, "send-3")], "task-2")

    checkpoint_1 = create_checkpoint(checkpoint_0, {}, 1, id="0002")
    checkpoint_1["v"] = 3
    saved_1 = saver.put(saved_0, checkpoint_1, {}, {})

    result = saver.get_tuple(saved_1)
    assert result is not None
    assert result.checkpoint["channel_values"][TASKS] == [
        "send-1",
        "send-2",
        "send-3",
    ]


def test_duplicate_checkpoint_updates_metadata_without_new_row(
    saver: DMDBSaver, database: FakeDatabase
) -> None:
    checkpoint = _checkpoint("0001")
    saver.put(_config(), checkpoint, {"source": "input", "step": 1}, {})
    saver.put(_config(), checkpoint, {"source": "update", "step": 2}, {})

    assert len(database.checkpoints) == 1
    result = saver.get_tuple(_config())
    assert result is not None
    assert result.metadata["step"] == 2


def test_namespace_is_part_of_identity(saver: DMDBSaver) -> None:
    checkpoint = _checkpoint("same-id")
    saver.put(_config(checkpoint_ns="first"), checkpoint, {}, {})
    saver.put(_config(checkpoint_ns="second"), checkpoint, {}, {})

    results = list(saver.list({"configurable": {"thread_id": "thread-1"}}))
    assert {item.config["configurable"]["checkpoint_ns"] for item in results} == {
        "first",
        "second",
    }


def test_put_rolls_back_blobs_when_checkpoint_write_fails(
    saver: DMDBSaver, database: FakeDatabase
) -> None:
    checkpoint = _checkpoint("0001", {"blob": [1, 2, 3]})
    database.fail_sql_contains = "MERGE INTO CHECKPOINTS"

    with pytest.raises(RuntimeError, match="injected"):
        saver.put(_config(), checkpoint, {}, checkpoint["channel_versions"])

    assert database.blobs == {}
    assert database.checkpoints == {}


def test_put_writes_rolls_back_the_complete_batch(
    saver: DMDBSaver, database: FakeDatabase
) -> None:
    saved = saver.put(_config(), _checkpoint("0001"), {}, {})
    database.fail_sql_contains = "MERGE INTO CHECKPOINT_WRITES"
    database.fail_sql_match_number = 2

    with pytest.raises(RuntimeError, match="injected"):
        saver.put_writes(saved, [("one", 1), ("two", 2)], "task")

    assert database.writes == {}


def test_delete_thread_rolls_back_all_tables_on_failure(
    saver: DMDBSaver, database: FakeDatabase
) -> None:
    saved = saver.put(
        _config(),
        _checkpoint("0001", {"blob": [1]}),
        {},
        {"blob": 1},
    )
    saver.put_writes(saved, [("one", 1)], "task")
    database.fail_sql_contains = "DELETE FROM CHECKPOINT_BLOBS"

    with pytest.raises(RuntimeError, match="injected"):
        saver.delete_thread("thread-1")

    assert database.checkpoints
    assert database.blobs
    assert database.writes


def test_delete_thread_is_idempotent(saver: DMDBSaver) -> None:
    one = saver.put(_config("one"), _checkpoint("0001"), {}, {})
    saver.put(_config("two"), _checkpoint("0001"), {}, {})
    saver.put_writes(one, [("channel", "value")], "task")

    saver.delete_thread("one")
    saver.delete_thread("one")

    assert saver.get_tuple(_config("one")) is None
    assert saver.get_tuple(_config("two")) is not None


def test_direct_connection_is_borrowed_and_rejects_cross_thread(
    database: FakeDatabase,
) -> None:
    connection = FakeConnection(database)
    saver = DMDBSaver(connection)
    saver.setup()
    errors: list[BaseException] = []

    def use_saver() -> None:
        try:
            saver.get_tuple(_config())
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=use_saver)
    thread.start()
    thread.join()
    saver.close()

    assert len(errors) == 1
    assert "another thread" in str(errors[0])
    assert connection.closed is False


def test_closed_saver_rejects_operations(factory: FakeConnectionFactory) -> None:
    saver = DMDBSaver(factory)
    saver.close()
    saver.close()

    with pytest.raises(RuntimeError, match="closed"):
        saver.get_tuple(_config())


def test_large_clob_blob_and_long_namespace(saver: DMDBSaver) -> None:
    namespace = "命" * 2000
    large_text = "中" * (1024 * 1024)
    large_blob = b"x" * (1024 * 1024)
    checkpoint = _checkpoint("large", {"blob": large_blob})
    saved = saver.put(
        _config(checkpoint_ns=namespace),
        checkpoint,
        {"source": "input", "large": large_text},
        checkpoint["channel_versions"],
    )

    result = saver.get_tuple(saved)
    assert result is not None
    assert result.checkpoint["channel_values"]["blob"] == large_blob
    assert result.metadata["large"] == large_text
    with pytest.raises(ValueError, match="2000"):
        saver.put(
            _config(checkpoint_ns=namespace + "x"),
            _checkpoint("too-long"),
            {},
            {},
        )


def test_blob_hydration_spans_multiple_query_batches(saver: DMDBSaver) -> None:
    values = {f"channel-{index}": [index] for index in range(205)}
    checkpoint = _checkpoint("batched", values)
    saved = saver.put(_config(), checkpoint, {}, checkpoint["channel_versions"])

    result = saver.get_tuple(saved)
    assert result is not None
    assert result.checkpoint["channel_values"] == values


def test_custom_serializer_is_used(database: FakeDatabase) -> None:
    class CountingSerializer:
        def __init__(self) -> None:
            self.delegate = JsonPlusSerializer()
            self.dumps_calls = 0
            self.loads_calls = 0

        def dumps_typed(self, value: Any) -> tuple[str, bytes]:
            self.dumps_calls += 1
            return self.delegate.dumps_typed(value)

        def loads_typed(self, value: tuple[str, bytes]) -> Any:
            self.loads_calls += 1
            return self.delegate.loads_typed(value)

    serde = CountingSerializer()
    saver = DMDBSaver(FakeConnectionFactory(database), serde=serde)
    saver.setup()
    checkpoint = _checkpoint("custom", {"blob": {"custom": True}})
    saved = saver.put(_config(), checkpoint, {}, checkpoint["channel_versions"])

    result = saver.get_tuple(saved)
    assert result is not None
    assert result.checkpoint["channel_values"] == {"blob": {"custom": True}}
    assert serde.dumps_calls > 0
    assert serde.loads_calls > 0


def test_factory_saver_can_be_shared_for_concurrent_reads(
    saver: DMDBSaver, factory: FakeConnectionFactory
) -> None:
    saved = saver.put(_config(), _checkpoint("shared"), {}, {})
    results: list[bool] = []
    errors: list[BaseException] = []

    def read_checkpoint() -> None:
        try:
            results.append(saver.get_tuple(saved) is not None)
        except BaseException as exc:
            errors.append(exc)

    initial_connections = len(factory.connections)
    threads = [threading.Thread(target=read_checkpoint) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert results == [True] * 10
    assert len(factory.connections) - initial_connections == 10
    assert all(connection.closed for connection in factory.connections)
