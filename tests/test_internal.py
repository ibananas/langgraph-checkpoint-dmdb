from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from langgraph.checkpoint.dmdb import DMDBSaver
from langgraph.checkpoint.dmdb._internal import read_blob, read_clob
from langgraph.checkpoint.dmdb.base import (
    INSERT_CHECKPOINT_WRITE_SQL,
    MIGRATION_VERSION_SQL,
    UPSERT_CHECKPOINT_BLOB_SQL,
    UPSERT_CHECKPOINT_SQL,
    UPSERT_CHECKPOINT_WRITE_SQL,
    metadata_contains,
    namespace_hash,
)
from tests.fakes import FakeConnection, FakeDatabase, FakeLOB


def test_lob_normalization() -> None:
    assert read_clob("中文") == "中文"
    assert read_clob(b"text") == "text"
    assert read_clob(FakeLOB(FakeLOB("nested"))) == "nested"
    assert read_blob(b"\x00\x01") == b"\x00\x01"
    assert read_blob(memoryview(b"value")) == b"value"
    assert read_blob(FakeLOB(bytearray(b"lob"))) == b"lob"


def test_lob_normalization_rejects_unknown_values() -> None:
    with pytest.raises(TypeError, match="CLOB"):
        read_clob(123)
    with pytest.raises(TypeError, match="BLOB"):
        read_blob(123)


def test_namespace_hash_is_stable() -> None:
    assert namespace_hash("") == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert len(namespace_hash("中文")) == 64


def test_merge_placeholders_match_serialized_row_shapes() -> None:
    saver = DMDBSaver(FakeConnection(FakeDatabase()))
    blob_row = saver._dump_blobs("thread", "namespace", {"value": [1]}, {"value": 1})[0]
    write_row = saver._dump_writes(
        "thread",
        "namespace",
        "checkpoint",
        "task",
        "path",
        [("channel", {"value": 1})],
    )[0]

    assert len(blob_row) == UPSERT_CHECKPOINT_BLOB_SQL.count("?") == 7
    assert len(write_row) == INSERT_CHECKPOINT_WRITE_SQL.count("?") == 10
    assert len(write_row) == UPSERT_CHECKPOINT_WRITE_SQL.count("?")
    assert write_row[:8] == (
        "thread",
        "namespace",
        namespace_hash("namespace"),
        "checkpoint",
        "task",
        "path",
        0,
        "channel",
    )
    assert UPSERT_CHECKPOINT_SQL.count("?") == 7
    assert MIGRATION_VERSION_SQL.count("?") == 1
    assert "CAST(? AS BLOB)" in UPSERT_CHECKPOINT_BLOB_SQL
    assert "CAST(? AS BLOB)" in UPSERT_CHECKPOINT_WRITE_SQL
    assert UPSERT_CHECKPOINT_SQL.count("CAST(? AS CLOB)") == 2


@pytest.mark.parametrize(
    ("actual", "candidate", "expected"),
    [
        ({"a": {"b": 1, "c": 2}}, {"a": {"b": 1}}, True),
        ({"a": [1, 2, 3]}, {"a": [2]}, True),
        ({"a": True}, {"a": 1}, False),
        ({"a": 1.0}, {"a": 1}, True),
        ({"a": None}, {"a": None}, True),
    ],
)
def test_metadata_contains(actual: object, candidate: object, expected: bool) -> None:
    assert metadata_contains(actual, candidate) is expected


def test_parse_connection_string() -> None:
    params = DMDBSaver.parse_conn_string(
        "dmdb://user:p%40ss%3Aword@localhost:5242/test_schema"
    )

    assert params.host == "localhost"
    assert params.port == 5242
    assert params.user == "user"
    assert params.password == "p@ss:word"
    assert params.schema == "TEST_SCHEMA"
    assert "p@ss" not in repr(params)


@pytest.mark.parametrize(
    "uri",
    [
        "mysql://user:pass@localhost/schema",
        "dmdb://user:pass@/schema",
        "dmdb://localhost/schema",
        "dmdb://user:pass@localhost/bad/schema",
    ],
)
def test_invalid_connection_strings(uri: str) -> None:
    with pytest.raises(ValueError):
        DMDBSaver.parse_conn_string(uri)


def test_public_factory_is_lazy_and_context_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = FakeDatabase()
    connections: list[FakeConnection] = []
    calls: list[dict[str, object]] = []

    def connect(**kwargs: object) -> FakeConnection:
        calls.append(kwargs)
        connection = FakeConnection(database)
        connections.append(connection)
        return connection

    monkeypatch.setitem(sys.modules, "dmPython", SimpleNamespace(connect=connect))
    saver = DMDBSaver.from_conn_params(
        host="localhost",
        port=5236,
        user="sysdba",
        password="p@ss:/word",
        schema="test_schema",
    )
    assert calls == []

    with saver as entered:
        assert entered is saver
        saver.setup()

    assert calls[0]["autoCommit"] is False
    assert calls[0]["password"] == "p@ss:/word"
    assert all(connection.closed for connection in connections)
    with pytest.raises(RuntimeError, match="closed"):
        saver.setup()
