"""Synchronous LangGraph checkpointer backed by DM Database via dmPython."""

from __future__ import annotations

import re
import threading
import urllib.parse
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.serde.types import TASKS
from typing_extensions import Self

from . import _internal
from .base import (
    CHECKPOINT_COLUMNS,
    FILTER_BATCH_SIZE,
    INSERT_CHECKPOINT_WRITE_SQL,
    MIGRATION_VERSION_SQL,
    QUERY_BATCH_SIZE,
    UPSERT_CHECKPOINT_BLOB_SQL,
    UPSERT_CHECKPOINT_SQL,
    UPSERT_CHECKPOINT_WRITE_SQL,
    BaseDMDBSaver,
    Migration,
    blob_from_row,
    metadata_contains,
    namespace_hash,
    validate_namespace,
)

_SCHEMA_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_$#]*\Z")


@dataclass(frozen=True)
class DMConnectionConfig:
    host: str
    user: str
    password: str = field(repr=False)
    port: int = 5236
    schema: str | None = None


def _validate_schema(schema: str | None) -> str | None:
    if schema is None or schema == "":
        return None
    if not _SCHEMA_PATTERN.fullmatch(schema):
        raise ValueError(f"Unsafe DM schema name: {schema!r}")
    return schema.upper()


def _validate_conn_params(
    *,
    host: object,
    user: object,
    password: object,
    port: object,
    schema: object | None,
) -> DMConnectionConfig:
    host_value = str(host).strip()
    user_value = str(user).strip()
    if not host_value:
        raise ValueError("DMDB host is required")
    if not user_value:
        raise ValueError("DMDB user is required")
    try:
        port_value = int(str(port))
    except (TypeError, ValueError) as exc:
        raise ValueError("DMDB port must be an integer") from exc
    if not 1 <= port_value <= 65535:
        raise ValueError("DMDB port must be between 1 and 65535")
    schema_value = _validate_schema(None if schema is None else str(schema))
    return DMConnectionConfig(
        host=host_value,
        user=user_value,
        password=str(password),
        port=port_value,
        schema=schema_value,
    )


def _connection_factory(
    params: DMConnectionConfig,
) -> Callable[[], _internal.Connection]:
    def connect() -> _internal.Connection:
        try:
            import dmPython  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("dmPython is required; install dmpython==2.5.32") from exc

        conn = dmPython.connect(
            user=params.user,
            password=params.password,
            server=params.host,
            port=params.port,
            autoCommit=False,
        )
        return cast(_internal.Connection, conn)

    return connect


def _chunks(values: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _or_predicate(columns: Sequence[str], count: int) -> str:
    group = "(" + " AND ".join(f"{column} = ?" for column in columns) + ")"
    return " OR ".join([group] * count)


class DMDBSaver(BaseDMDBSaver):
    """Store LangGraph checkpoints in DM Database using synchronous DB-API calls."""

    def __init__(
        self,
        conn: _internal.Conn[_internal.Connection],
        *,
        serde: SerializerProtocol | None = None,
        schema: str | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self.conn = conn
        self.schema = _validate_schema(schema)
        self._direct_thread_id = (
            threading.get_ident() if _internal.is_connection(conn) else None
        )
        self._direct_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._closed = False

    @staticmethod
    def parse_conn_string(conn_string: str) -> DMConnectionConfig:
        parsed = urllib.parse.urlparse(conn_string)
        if parsed.scheme.lower() not in {"dm", "dmdb"}:
            raise ValueError("DMDB connection scheme must be 'dm' or 'dmdb'")
        if parsed.hostname is None:
            raise ValueError("DMDB host is required")
        if parsed.username is None:
            raise ValueError("DMDB user is required")
        try:
            port = parsed.port or 5236
        except ValueError as exc:
            raise ValueError("Invalid DMDB port") from exc
        schema = urllib.parse.unquote(parsed.path[1:]) if parsed.path else None
        return _validate_conn_params(
            host=parsed.hostname,
            user=urllib.parse.unquote(parsed.username),
            password=urllib.parse.unquote(parsed.password or ""),
            port=port,
            schema=schema,
        )

    @classmethod
    def from_conn_string(
        cls,
        conn_string: str,
        *,
        serde: SerializerProtocol | None = None,
    ) -> Self:
        params = cls.parse_conn_string(conn_string)
        return cls(
            _connection_factory(params),
            serde=serde,
            schema=params.schema,
        )

    @classmethod
    def from_conn_params(
        cls,
        *,
        host: str,
        user: str,
        password: str,
        port: int = 5236,
        schema: str | None = None,
        serde: SerializerProtocol | None = None,
    ) -> Self:
        params = _validate_conn_params(
            host=host,
            user=user,
            password=password,
            port=port,
            schema=schema,
        )
        return cls(
            _connection_factory(params),
            serde=serde,
            schema=params.schema,
        )

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        with self._state_lock:
            self._closed = True

    def _ensure_open(self) -> None:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("DMDBSaver is closed")

    @contextmanager
    def _connection(self) -> Iterator[_internal.Connection]:
        self._ensure_open()
        with _internal.get_connection(
            self.conn,
            direct_lock=self._direct_lock,
            direct_thread_id=self._direct_thread_id,
        ) as conn:
            if self.schema:
                cursor = conn.cursor()
                try:
                    cursor.execute(f"SET SCHEMA {self.schema}")
                except BaseException:
                    _internal.rollback_quietly(conn)
                    raise
                finally:
                    cursor.close()
            yield conn

    @contextmanager
    def _cursor(self, *, write: bool) -> Iterator[_internal.Cursor]:
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                yield cursor
                if write:
                    conn.commit()
                else:
                    conn.rollback()
            except BaseException:
                _internal.rollback_quietly(conn)
                raise
            finally:
                cursor.close()

    def _catalog_query(
        self,
        kind: str,
        name: str,
    ) -> tuple[str, tuple[Any, ...]]:
        name = name.upper()
        if kind == "table":
            catalog = "ALL_TABLES" if self.schema else "USER_TABLES"
            field_name = "TABLE_NAME"
        elif kind == "index":
            catalog = "ALL_INDEXES" if self.schema else "USER_INDEXES"
            field_name = "INDEX_NAME"
        else:
            raise ValueError(f"Unknown catalog object kind: {kind}")
        if self.schema:
            return (
                f"SELECT 1 FROM {catalog} WHERE OWNER = ? AND {field_name} = ?",
                (self.schema, name),
            )
        return (f"SELECT 1 FROM {catalog} WHERE {field_name} = ?", (name,))

    def _object_exists(self, cursor: _internal.Cursor, migration: Migration) -> bool:
        query, params = self._catalog_query(migration.kind, migration.name)
        cursor.execute(query, params)
        return cursor.fetchone() is not None

    def _validate_table(self, cursor: _internal.Cursor, migration: Migration) -> None:
        if not migration.required_columns:
            return
        if self.schema:
            cursor.execute(
                """SELECT COLUMN_NAME FROM ALL_TAB_COLUMNS
                WHERE OWNER = ? AND TABLE_NAME = ?""",
                (self.schema, migration.name.upper()),
            )
        else:
            cursor.execute(
                "SELECT COLUMN_NAME FROM USER_TAB_COLUMNS WHERE TABLE_NAME = ?",
                (migration.name.upper(),),
            )
        columns = {str(row[0]).lower() for row in cursor.fetchall()}
        missing = set(migration.required_columns) - columns
        if missing:
            missing_names = ", ".join(sorted(missing))
            raise RuntimeError(
                f"DMDB table {migration.name!r} is missing columns: {missing_names}"
            )

    @staticmethod
    def _migration_recorded(cursor: _internal.Cursor, version: int) -> bool:
        cursor.execute(
            "SELECT 1 FROM checkpoint_migrations WHERE v = ?",
            (version,),
        )
        return cursor.fetchone() is not None

    def setup(self) -> None:
        """Create and validate checkpoint tables and indexes idempotently."""
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                for version, migration in enumerate(self.MIGRATIONS):
                    if not self._object_exists(cursor, migration):
                        try:
                            cursor.execute(migration.sql)
                        except BaseException:
                            _internal.rollback_quietly(conn)
                            if not self._object_exists(cursor, migration):
                                raise
                    if migration.kind == "table":
                        self._validate_table(cursor, migration)
                    if self._migration_recorded(cursor, version):
                        conn.rollback()
                        continue
                    try:
                        cursor.execute(MIGRATION_VERSION_SQL, (version,))
                        conn.commit()
                    except BaseException:
                        _internal.rollback_quietly(conn)
                        if not self._object_exists(cursor, migration):
                            raise
                        if migration.kind == "table":
                            self._validate_table(cursor, migration)
                        if not self._migration_recorded(cursor, version):
                            raise
            except BaseException:
                _internal.rollback_quietly(conn)
                raise
            finally:
                cursor.close()

    def _search_where(
        self,
        config: RunnableConfig | None,
        before: RunnableConfig | None,
    ) -> tuple[str, list[Any]]:
        predicates: list[str] = []
        params: list[Any] = []
        configurable = (config or {}).get("configurable") or {}
        if thread_id := configurable.get("thread_id"):
            predicates.append("thread_id = ?")
            params.append(str(thread_id))
        if (
            "checkpoint_ns" in configurable
            and configurable["checkpoint_ns"] is not None
        ):
            checkpoint_ns = validate_namespace(configurable["checkpoint_ns"])
            predicates.append("checkpoint_ns_hash = ?")
            params.append(namespace_hash(checkpoint_ns))
        if configurable and (checkpoint_id := get_checkpoint_id(config or {})):
            predicates.append("checkpoint_id = ?")
            params.append(str(checkpoint_id))
        if before is not None:
            before_id = get_checkpoint_id(before)
            if not before_id:
                raise ValueError("before must contain a checkpoint_id")
            predicates.append("checkpoint_id < ?")
            params.append(str(before_id))
        return (
            "WHERE " + " AND ".join(predicates) if predicates else "",
            params,
        )

    def _prepare_checkpoint_rows(
        self, rows: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        prepared = []
        for row in rows:
            row = dict(row)
            row["thread_id"] = str(row["thread_id"])
            row["checkpoint_ns"] = str(row["checkpoint_ns"])
            row["checkpoint_ns_hash"] = str(row["checkpoint_ns_hash"]).strip()
            row["checkpoint_id"] = str(row["checkpoint_id"])
            if row.get("parent_checkpoint_id") is not None:
                row["parent_checkpoint_id"] = str(row["parent_checkpoint_id"])
            row["checkpoint"] = self._load_checkpoint(row["checkpoint"])
            row["metadata"] = self._load_metadata(row["metadata"])
            prepared.append(row)
        return prepared

    def _select_candidates(
        self,
        cursor: _internal.Cursor,
        config: RunnableConfig | None,
        filter: dict[str, Any] | None,
        before: RunnableConfig | None,
        limit: int | None,
    ) -> list[dict[str, Any]]:
        if limit is not None and limit < 0:
            raise ValueError("limit must not be negative")
        if limit == 0:
            return []
        where, params = self._search_where(config, before)
        ordered = (
            f"SELECT {CHECKPOINT_COLUMNS} FROM checkpoints {where} "
            "ORDER BY checkpoint_id DESC, checkpoint_ns_hash ASC"
        )
        if not filter:
            query = ordered
            if limit is not None:
                query = f"SELECT * FROM ({ordered}) WHERE ROWNUM <= {limit}"
            cursor.execute(query, tuple(params))
            return self._prepare_checkpoint_rows(_internal.fetchall_dict(cursor))

        cursor.execute(ordered, tuple(params))
        selected: list[dict[str, Any]] = []
        while True:
            batch = _internal.fetchmany_dict(cursor, FILTER_BATCH_SIZE)
            if not batch:
                break
            for row in self._prepare_checkpoint_rows(batch):
                if metadata_contains(row["metadata"], filter):
                    selected.append(row)
                    if limit is not None and len(selected) >= limit:
                        return selected
        return selected

    def _hydrate_blobs(
        self,
        cursor: _internal.Cursor,
        values: list[dict[str, Any]],
    ) -> None:
        keys = sorted(
            {
                (
                    value["thread_id"],
                    value["checkpoint_ns_hash"],
                    channel,
                    str(version),
                )
                for value in values
                for channel, version in value["checkpoint"]
                .get("channel_versions", {})
                .items()
            }
        )
        blobs: dict[tuple[str, str, str, str], tuple[str, bytes | None]] = {}
        for batch in _chunks(keys, QUERY_BATCH_SIZE):
            predicate = _or_predicate(
                ("thread_id", "checkpoint_ns_hash", "channel", "version"),
                len(batch),
            )
            params = tuple(item for key in batch for item in key)
            cursor.execute(
                """SELECT thread_id, checkpoint_ns_hash, channel, version,
                type_name, blob_data FROM checkpoint_blobs WHERE """
                + predicate,
                params,
            )
            for row in _internal.fetchall_dict(cursor):
                key = (
                    str(row["thread_id"]),
                    str(row["checkpoint_ns_hash"]).strip(),
                    str(row["channel"]),
                    str(row["version"]),
                )
                blobs[key] = (
                    str(row["type_name"]),
                    blob_from_row(row.get("blob_data")),
                )
        for value in values:
            value["channel_values"] = [
                (channel, *blobs[key])
                for channel, version in value["checkpoint"]
                .get("channel_versions", {})
                .items()
                if (
                    key := (
                        value["thread_id"],
                        value["checkpoint_ns_hash"],
                        channel,
                        str(version),
                    )
                )
                in blobs
            ]

    def _hydrate_writes(
        self,
        cursor: _internal.Cursor,
        values: list[dict[str, Any]],
    ) -> None:
        keys = sorted(
            {
                (
                    value["thread_id"],
                    value["checkpoint_ns_hash"],
                    value["checkpoint_id"],
                )
                for value in values
            }
        )
        grouped: dict[tuple[str, str, str], list[tuple[str, int, str, str, bytes]]] = (
            defaultdict(list)
        )
        for batch in _chunks(keys, QUERY_BATCH_SIZE):
            predicate = _or_predicate(
                ("thread_id", "checkpoint_ns_hash", "checkpoint_id"), len(batch)
            )
            params = tuple(item for key in batch for item in key)
            cursor.execute(
                """SELECT thread_id, checkpoint_ns_hash, checkpoint_id,
                task_id, idx, channel, type_name, blob_data
                FROM checkpoint_writes WHERE """
                + predicate,
                params,
            )
            for row in _internal.fetchall_dict(cursor):
                key = (
                    str(row["thread_id"]),
                    str(row["checkpoint_ns_hash"]).strip(),
                    str(row["checkpoint_id"]),
                )
                grouped[key].append(
                    (
                        str(row["task_id"]),
                        int(row["idx"]),
                        str(row["channel"]),
                        str(row["type_name"]),
                        cast(bytes, blob_from_row(row["blob_data"])),
                    )
                )
        for value in values:
            key = (
                value["thread_id"],
                value["checkpoint_ns_hash"],
                value["checkpoint_id"],
            )
            value["pending_writes"] = [
                (task_id, channel, type_name, blob)
                for task_id, _idx, channel, type_name, blob in sorted(
                    grouped[key], key=lambda item: (item[0], item[1])
                )
            ]

    def _hydrate_pending_sends(
        self,
        cursor: _internal.Cursor,
        values: list[dict[str, Any]],
    ) -> None:
        keys = sorted(
            {
                (
                    value["thread_id"],
                    value["checkpoint_ns_hash"],
                    value["parent_checkpoint_id"],
                )
                for value in values
                if value["checkpoint"].get("v", 0) < 4
                and value.get("parent_checkpoint_id")
            }
        )
        grouped: dict[tuple[str, str, str], list[tuple[str, str, int, str, bytes]]] = (
            defaultdict(list)
        )
        for batch in _chunks(keys, QUERY_BATCH_SIZE):
            predicate = _or_predicate(
                ("thread_id", "checkpoint_ns_hash", "checkpoint_id"), len(batch)
            )
            params = (TASKS, *(item for key in batch for item in key))
            cursor.execute(
                """SELECT thread_id, checkpoint_ns_hash, checkpoint_id,
                task_path, task_id, idx, type_name, blob_data
                FROM checkpoint_writes WHERE channel = ? AND ("""
                + predicate
                + ")",
                params,
            )
            for row in _internal.fetchall_dict(cursor):
                key = (
                    str(row["thread_id"]),
                    str(row["checkpoint_ns_hash"]).strip(),
                    str(row["checkpoint_id"]),
                )
                grouped[key].append(
                    (
                        str(row["task_path"]),
                        str(row["task_id"]),
                        int(row["idx"]),
                        str(row["type_name"]),
                        cast(bytes, blob_from_row(row["blob_data"])),
                    )
                )
        for value in values:
            parent_id = value.get("parent_checkpoint_id")
            if value["checkpoint"].get("v", 0) >= 4 or not parent_id:
                continue
            key = (
                value["thread_id"],
                value["checkpoint_ns_hash"],
                parent_id,
            )
            sends = [
                (type_name, blob)
                for _path, _task_id, _idx, type_name, blob in sorted(
                    grouped[key], key=lambda item: (item[0], item[1], item[2])
                )
            ]
            self._migrate_pending_sends(
                sends,
                value["checkpoint"],
                value["channel_values"],
            )

    def _hydrate(
        self,
        cursor: _internal.Cursor,
        values: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not values:
            return values
        self._hydrate_blobs(cursor, values)
        self._hydrate_writes(cursor, values)
        self._hydrate_pending_sends(cursor, values)
        return values

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        with self._cursor(write=False) as cursor:
            rows = self._select_candidates(cursor, config, filter, before, limit)
            results = [
                self._load_checkpoint_tuple(value)
                for value in self._hydrate(cursor, rows)
            ]
        return iter(results)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = validate_namespace(configurable.get("checkpoint_ns", ""))
        ns_hash = namespace_hash(checkpoint_ns)
        checkpoint_id = get_checkpoint_id(config)
        with self._cursor(write=False) as cursor:
            if checkpoint_id:
                cursor.execute(
                    f"""SELECT {CHECKPOINT_COLUMNS} FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns_hash = ?
                    AND checkpoint_id = ?""",
                    (thread_id, ns_hash, str(checkpoint_id)),
                )
            else:
                cursor.execute(
                    f"""SELECT * FROM (
                        SELECT {CHECKPOINT_COLUMNS} FROM checkpoints
                        WHERE thread_id = ? AND checkpoint_ns_hash = ?
                        ORDER BY checkpoint_id DESC
                    ) WHERE ROWNUM <= 1""",
                    (thread_id, ns_hash),
                )
            row = _internal.fetchone_dict(cursor)
            if row is None:
                return None
            prepared = self._prepare_checkpoint_rows([row])
            value = self._hydrate(cursor, prepared)[0]
            return self._load_checkpoint_tuple(value)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = validate_namespace(configurable.get("checkpoint_ns", ""))
        parent_id = get_checkpoint_id(config)
        checkpoint_id = str(checkpoint["id"])
        checkpoint_copy = checkpoint.copy()
        checkpoint_copy["channel_values"] = dict(
            checkpoint_copy.get("channel_values") or {}
        )
        blob_values: dict[str, Any] = {}
        for channel, value in checkpoint.get("channel_values", {}).items():
            if value is None or isinstance(value, (str, int, float, bool)):
                continue
            blob_values[channel] = checkpoint_copy["channel_values"].pop(channel)
        blob_versions = {
            channel: version
            for channel, version in new_versions.items()
            if channel in blob_values
        }
        with self._cursor(write=True) as cursor:
            if blobs := self._dump_blobs(
                thread_id,
                checkpoint_ns,
                blob_values,
                blob_versions,
            ):
                _internal.configure_input_sizes(
                    cursor, 150, 2000, 64, 150, 150, 150, "blob"
                )
                _internal.execute_batch(cursor, UPSERT_CHECKPOINT_BLOB_SQL, blobs)
            _internal.configure_input_sizes(
                cursor, 150, 2000, 64, 150, 150, "clob", "clob"
            )
            cursor.execute(
                UPSERT_CHECKPOINT_SQL,
                (
                    thread_id,
                    checkpoint_ns,
                    namespace_hash(checkpoint_ns),
                    checkpoint_id,
                    str(parent_id) if parent_id else None,
                    self._dump_checkpoint(checkpoint_copy),
                    self._dump_metadata(get_checkpoint_metadata(config, metadata)),
                ),
            )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        if not writes:
            return
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = validate_namespace(configurable.get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)
        if not checkpoint_id:
            raise ValueError("put_writes config must contain a checkpoint_id")
        query = (
            UPSERT_CHECKPOINT_WRITE_SQL
            if all(channel in WRITES_IDX_MAP for channel, _ in writes)
            else INSERT_CHECKPOINT_WRITE_SQL
        )
        values = self._dump_writes(
            thread_id,
            checkpoint_ns,
            str(checkpoint_id),
            str(task_id),
            str(task_path),
            writes,
        )
        with self._cursor(write=True) as cursor:
            _internal.configure_input_sizes(
                cursor,
                150,
                2000,
                64,
                150,
                150,
                2000,
                "number",
                150,
                150,
                "blob",
            )
            _internal.execute_batch(cursor, query, values)

    def delete_thread(self, thread_id: str) -> None:
        thread_id = str(thread_id)
        with self._cursor(write=True) as cursor:
            cursor.execute(
                "DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,)
            )
            cursor.execute(
                "DELETE FROM checkpoint_blobs WHERE thread_id = ?", (thread_id,)
            )
            cursor.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))


__all__ = ["DMDBSaver"]
