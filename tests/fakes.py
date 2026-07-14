from __future__ import annotations

import copy
import re
import threading
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from langgraph.checkpoint.dmdb.base import MIGRATIONS
from langgraph.store.dmdb.base import STORE_MIGRATIONS


class FakeLOB:
    def __init__(self, value: object) -> None:
        self.value = value

    def read(self) -> object:
        return self.value


class FakeDatabase:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.tables: set[str] = set()
        self.indexes: set[str] = set()
        self.table_columns: dict[str, set[str]] = {}
        self.migrations: set[int] = set()
        self.store_migrations: set[int] = set()
        self.checkpoints: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.blobs: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self.writes: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
        self.store_items: dict[tuple[str, str], dict[str, Any]] = {}
        self.fail_sql_contains: str | None = None
        self.fail_sql_match_number = 1

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return copy.deepcopy(
                {
                    "tables": self.tables,
                    "indexes": self.indexes,
                    "table_columns": self.table_columns,
                    "migrations": self.migrations,
                    "store_migrations": self.store_migrations,
                    "checkpoints": self.checkpoints,
                    "blobs": self.blobs,
                    "writes": self.writes,
                    "store_items": self.store_items,
                }
            )

    def restore(self, snapshot: dict[str, Any]) -> None:
        with self.lock:
            for name, value in snapshot.items():
                setattr(self, name, copy.deepcopy(value))


class FakeConnection:
    def __init__(self, database: FakeDatabase) -> None:
        self.database = database
        self.closed = False
        self.commits = 0
        self.rollbacks = 0
        self._snapshot = database.snapshot()

    def cursor(self) -> FakeCursor:
        if self.closed:
            raise RuntimeError("connection is closed")
        return FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1
        self._snapshot = self.database.snapshot()

    def rollback(self) -> None:
        self.rollbacks += 1
        self.database.restore(self._snapshot)

    def close(self) -> None:
        self.closed = True


class FakeConnectionFactory:
    def __init__(self, database: FakeDatabase) -> None:
        self.database = database
        self.connections: list[FakeConnection] = []

    def __call__(self) -> FakeConnection:
        connection = FakeConnection(self.database)
        self.connections.append(connection)
        return connection


class FakeCursor:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.database = connection.database
        self.description: list[tuple[str]] | None = None
        self.rowcount = -1
        self.closed = False
        self._rows: list[tuple[Any, ...]] = []
        self._position = 0

    def _set_rows(self, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
        self.description = [(column.upper(),) for column in columns]
        self._rows = [tuple(row) for row in rows]
        self._position = 0
        self.rowcount = len(self._rows)

    def setinputsizes(self, *sizes: object) -> None:
        pass

    def _maybe_fail(self, sql: str) -> None:
        token = self.database.fail_sql_contains
        if token and token.upper() in sql:
            if self.database.fail_sql_match_number > 1:
                self.database.fail_sql_match_number -= 1
                return
            self.database.fail_sql_contains = None
            self.database.fail_sql_match_number = 1
            raise RuntimeError(f"injected SQL failure: {token}")

    def execute(
        self,
        operation: str,
        parameters: Sequence[Any] = (),
        /,
    ) -> object:
        with self.database.lock:
            return self._execute(operation, parameters)

    def _execute(
        self,
        operation: str,
        parameters: Sequence[Any],
        /,
    ) -> object:
        sql = " ".join(operation.upper().split())
        params = tuple(parameters)
        self._maybe_fail(sql)
        self.description = None
        self._rows = []
        self._position = 0

        if sql.startswith("SET SCHEMA "):
            self.rowcount = 0
            return 0
        if "FROM ALL_TABLES" in sql or "FROM USER_TABLES" in sql:
            name = str(params[-1]).lower()
            self._set_rows(("exists",), [(1,)] if name in self.database.tables else [])
            return self.rowcount
        if "FROM ALL_INDEXES" in sql or "FROM USER_INDEXES" in sql:
            name = str(params[-1]).lower()
            self._set_rows(("exists",), [(1,)] if name in self.database.indexes else [])
            return self.rowcount
        if "FROM ALL_TAB_COLUMNS" in sql or "FROM USER_TAB_COLUMNS" in sql:
            name = str(params[-1]).lower()
            rows = [(column.upper(),) for column in self.database.table_columns[name]]
            self._set_rows(("column_name",), rows)
            return self.rowcount
        if sql.startswith("CREATE TABLE "):
            name = re.match(r"CREATE TABLE ([A-Z0-9_]+)", sql).group(1).lower()  # type: ignore[union-attr]
            if name in self.database.tables:
                raise RuntimeError(f"table already exists: {name}")
            checkpoint_migration = next(
                (item for item in MIGRATIONS if item.name == name), None
            )
            if checkpoint_migration is not None:
                required_columns = checkpoint_migration.required_columns
            else:
                store_migration = next(
                    item for item in STORE_MIGRATIONS if item[1] == name
                )
                required_columns = store_migration[3]
            self.database.tables.add(name)
            self.database.table_columns[name] = set(required_columns)
            self.rowcount = 0
            return 0
        if sql.startswith("CREATE INDEX "):
            name = re.match(r"CREATE INDEX ([A-Z0-9_]+)", sql).group(1).lower()  # type: ignore[union-attr]
            if name in self.database.indexes:
                raise RuntimeError(f"index already exists: {name}")
            self.database.indexes.add(name)
            self.rowcount = 0
            return 0
        if sql.startswith("MERGE INTO CHECKPOINT_MIGRATIONS"):
            self.database.migrations.add(int(params[0]))
            self.rowcount = 1
            return 1
        if sql.startswith("SELECT 1 FROM CHECKPOINT_MIGRATIONS"):
            version = int(params[0])
            rows = [(1,)] if version in self.database.migrations else []
            self._set_rows(("exists",), rows)
            return self.rowcount
        if sql.startswith("MERGE INTO STORE_MIGRATIONS"):
            self.database.store_migrations.add(int(params[0]))
            self.rowcount = 1
            return 1
        if sql.startswith("SELECT 1 FROM STORE_MIGRATIONS"):
            version = int(params[0])
            rows = [(1,)] if version in self.database.store_migrations else []
            self._set_rows(("exists",), rows)
            return self.rowcount
        if sql.startswith("MERGE INTO LANGGRAPH_STORE"):
            namespace_data, ns_hash, item_key, item_value = params
            key = (str(ns_hash), str(item_key))
            now = datetime.now()
            if key in self.database.store_items:
                self.database.store_items[key].update(
                    namespace_data=namespace_data,
                    item_value=item_value,
                    updated_at=now,
                )
            else:
                self.database.store_items[key] = {
                    "namespace_data": namespace_data,
                    "namespace_hash": ns_hash,
                    "item_key": item_key,
                    "item_value": item_value,
                    "created_at": now,
                    "updated_at": now,
                }
            self.rowcount = 1
            return 1
        if sql.startswith("MERGE INTO CHECKPOINT_BLOBS"):
            row = dict(
                zip(
                    (
                        "thread_id",
                        "checkpoint_ns",
                        "checkpoint_ns_hash",
                        "channel",
                        "version",
                        "type_name",
                        "blob_data",
                    ),
                    params,
                )
            )
            key = (
                row["thread_id"],
                row["checkpoint_ns_hash"],
                row["channel"],
                row["version"],
            )
            self.database.blobs.setdefault(key, row)
            self.rowcount = 1
            return 1
        if sql.startswith("MERGE INTO CHECKPOINT_WRITES"):
            row = dict(
                zip(
                    (
                        "thread_id",
                        "checkpoint_ns",
                        "checkpoint_ns_hash",
                        "checkpoint_id",
                        "task_id",
                        "task_path",
                        "idx",
                        "channel",
                        "type_name",
                        "blob_data",
                    ),
                    params,
                )
            )
            key = (
                row["thread_id"],
                row["checkpoint_ns_hash"],
                row["checkpoint_id"],
                row["task_id"],
                row["idx"],
            )
            if key not in self.database.writes:
                self.database.writes[key] = row
            elif "WHEN MATCHED THEN UPDATE" in sql:
                self.database.writes[key].update(
                    channel=row["channel"],
                    type_name=row["type_name"],
                    blob_data=row["blob_data"],
                )
            self.rowcount = 1
            return 1
        if sql.startswith("MERGE INTO CHECKPOINTS"):
            row = dict(
                zip(
                    (
                        "thread_id",
                        "checkpoint_ns",
                        "checkpoint_ns_hash",
                        "checkpoint_id",
                        "parent_checkpoint_id",
                        "checkpoint",
                        "metadata",
                    ),
                    params,
                )
            )
            key = (
                row["thread_id"],
                row["checkpoint_ns_hash"],
                row["checkpoint_id"],
            )
            if key in self.database.checkpoints:
                self.database.checkpoints[key].update(
                    checkpoint=row["checkpoint"], metadata=row["metadata"]
                )
            else:
                self.database.checkpoints[key] = row
            self.rowcount = 1
            return 1
        if sql.startswith("DELETE FROM "):
            thread_id = str(params[0])
            if "LANGGRAPH_STORE" in sql:
                key = (str(params[0]), str(params[1]))
                self.rowcount = int(
                    self.database.store_items.pop(key, None) is not None
                )
                return self.rowcount
            if "CHECKPOINT_WRITES" in sql:
                table = self.database.writes
            elif "CHECKPOINT_BLOBS" in sql:
                table = self.database.blobs
            else:
                table = self.database.checkpoints
            removed = [key for key in table if key[0] == thread_id]
            if "CHECKPOINT_NS_HASH = ?" in sql:
                ns_hash = str(params[1])
                removed = [key for key in removed if key[1] == ns_hash]
            if "CHECKPOINT_ID <> ?" in sql:
                retained_ids = {str(value) for value in params[2:]}
                removed = [key for key in removed if key[2] not in retained_ids]
            for key in removed:
                del table[key]
            self.rowcount = len(removed)
            return self.rowcount
        if "FROM CHECKPOINT_BLOBS" in sql:
            keys = {tuple(params[i : i + 4]) for i in range(0, len(params), 4)}
            columns = (
                "thread_id",
                "checkpoint_ns_hash",
                "channel",
                "version",
                "type_name",
                "blob_data",
            )
            rows = [
                tuple(row[column] for column in columns)
                for key, row in self.database.blobs.items()
                if key in keys
            ]
            self._set_rows(columns, rows)
            return self.rowcount
        if "FROM CHECKPOINT_WRITES" in sql:
            sends = "TASK_PATH" in sql
            if sends and "WHERE THREAD_ID = ?" in sql:
                thread_id, ns_hash, channel = map(str, params)
                columns = (
                    "thread_id",
                    "checkpoint_ns_hash",
                    "task_path",
                    "task_id",
                    "idx",
                    "type_name",
                    "blob_data",
                )
                rows = [
                    tuple(row[column] for column in columns)
                    for row in self.database.writes.values()
                    if row["thread_id"] == thread_id
                    and row["checkpoint_ns_hash"] == ns_hash
                    and row["channel"] == channel
                ]
                self._set_rows(columns, rows)
                return self.rowcount
            channel = str(params[0]) if sends else None
            key_params = params[1:] if sends else params
            keys = {tuple(key_params[i : i + 3]) for i in range(0, len(key_params), 3)}
            columns = (
                (
                    "thread_id",
                    "checkpoint_ns_hash",
                    "checkpoint_id",
                    "task_path",
                    "task_id",
                    "idx",
                    "type_name",
                    "blob_data",
                )
                if sends
                else (
                    "thread_id",
                    "checkpoint_ns_hash",
                    "checkpoint_id",
                    "task_id",
                    "idx",
                    "channel",
                    "type_name",
                    "blob_data",
                )
            )
            rows = [
                tuple(row[column] for column in columns)
                for key, row in self.database.writes.items()
                if key[:3] in keys and (channel is None or row["channel"] == channel)
            ]
            self._set_rows(columns, rows)
            return self.rowcount
        if "FROM LANGGRAPH_STORE" in sql:
            records = list(self.database.store_items.values())
            if "WHERE NAMESPACE_HASH = ? AND ITEM_KEY = ?" in sql:
                key = (str(params[0]), str(params[1]))
                records = (
                    [self.database.store_items[key]]
                    if key in self.database.store_items
                    else []
                )
            columns = (
                "namespace_data",
                "namespace_hash",
                "item_key",
                "item_value",
                "created_at",
                "updated_at",
            )
            rows = [tuple(row[column] for column in columns) for row in records]
            self._set_rows(columns, rows)
            return self.rowcount
        if "FROM CHECKPOINTS" in sql:
            records = list(self.database.checkpoints.values())
            index = 0
            if "THREAD_ID = ?" in sql:
                expected = str(params[index])
                index += 1
                records = [row for row in records if row["thread_id"] == expected]
            if "CHECKPOINT_NS_HASH = ?" in sql:
                expected = str(params[index])
                index += 1
                records = [
                    row for row in records if row["checkpoint_ns_hash"] == expected
                ]
            if "CHECKPOINT_ID = ?" in sql:
                expected = str(params[index])
                index += 1
                records = [row for row in records if row["checkpoint_id"] == expected]
            if "CHECKPOINT_ID < ?" in sql:
                expected = str(params[index])
                records = [row for row in records if row["checkpoint_id"] < expected]
            records.sort(key=lambda row: row["checkpoint_ns_hash"])
            records.sort(key=lambda row: row["checkpoint_id"], reverse=True)
            limit_match = re.search(r"ROWNUM <= ([0-9]+)", sql)
            if limit_match:
                records = records[: int(limit_match.group(1))]
            columns = (
                "thread_id",
                "checkpoint_ns",
                "checkpoint_ns_hash",
                "checkpoint_id",
                "parent_checkpoint_id",
                "checkpoint",
                "metadata",
            )
            rows = [tuple(row[column] for column in columns) for row in records]
            self._set_rows(columns, rows)
            return self.rowcount
        raise AssertionError(f"Unhandled SQL in fake driver: {operation}")

    def executemany(
        self,
        operation: str,
        seq_of_parameters: Sequence[Sequence[Any]],
        /,
    ) -> object:
        count = 0
        for parameters in seq_of_parameters:
            self.execute(operation, parameters)
            count += 1
        self.rowcount = count
        return count

    def fetchone(self) -> tuple[Any, ...] | None:
        if self._position >= len(self._rows):
            return None
        row = self._rows[self._position]
        self._position += 1
        return row

    def fetchall(self) -> list[tuple[Any, ...]]:
        rows = self._rows[self._position :]
        self._position = len(self._rows)
        return rows

    def fetchmany(self, size: int = 1) -> list[tuple[Any, ...]]:
        rows = self._rows[self._position : self._position + size]
        self._position += len(rows)
        return rows

    def close(self) -> None:
        self.closed = True
