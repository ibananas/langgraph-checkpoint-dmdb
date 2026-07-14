"""Synchronous LangGraph Store backed by DM Database via dmPython."""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, cast

from langgraph.store.base import (
    BaseStore,
    GetOp,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchOp,
)
from typing_extensions import Self

from langgraph.checkpoint.dmdb import _internal
from langgraph.checkpoint.dmdb.dmpython import (
    DMConnectionConfig,
    DMDBSaver,
    _connection_factory,
    _validate_conn_params,
    _validate_schema,
)

from .base import (
    STORE_MIGRATION_VERSION_SQL,
    STORE_MIGRATIONS,
    UPSERT_STORE_ITEM_SQL,
    dump_namespace,
    dump_value,
    load_namespace,
    matches_filter,
    matches_namespace,
    namespace_hash,
    row_to_item,
    row_to_search_item,
)

STORE_COLUMNS = """namespace_data, namespace_hash, item_key, item_value,
created_at, updated_at"""


class DMDBStore(BaseStore):
    """LangGraph key-value Store implemented with DM Database."""

    def __init__(
        self,
        conn: _internal.Conn[_internal.Connection],
        *,
        deserializer: Callable[[bytes], dict[str, Any]] | None = None,
        schema: str | None = None,
    ) -> None:
        super().__init__()
        self.conn = conn
        self.schema = _validate_schema(schema)
        self._deserializer = deserializer
        self._direct_thread_id = (
            threading.get_ident() if _internal.is_connection(conn) else None
        )
        self._direct_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._closed = False

    @staticmethod
    def parse_conn_string(conn_string: str) -> DMConnectionConfig:
        return DMDBSaver.parse_conn_string(conn_string)

    @classmethod
    def from_conn_string(
        cls,
        conn_string: str,
        *,
        deserializer: Callable[[bytes], dict[str, Any]] | None = None,
    ) -> Self:
        params = cls.parse_conn_string(conn_string)
        return cls(
            _connection_factory(params),
            deserializer=deserializer,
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
        deserializer: Callable[[bytes], dict[str, Any]] | None = None,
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
            deserializer=deserializer,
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
                raise RuntimeError("DMDBStore is closed")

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

    def _catalog_query(self, kind: str, name: str) -> tuple[str, tuple[Any, ...]]:
        if kind == "table":
            catalog, field = (
                ("ALL_TABLES", "TABLE_NAME")
                if self.schema
                else ("USER_TABLES", "TABLE_NAME")
            )
        elif kind == "index":
            catalog, field = (
                ("ALL_INDEXES", "INDEX_NAME")
                if self.schema
                else ("USER_INDEXES", "INDEX_NAME")
            )
        else:
            raise ValueError(f"Unknown catalog kind: {kind}")
        if self.schema:
            return (
                f"SELECT 1 FROM {catalog} WHERE OWNER = ? AND {field} = ?",
                (self.schema, name.upper()),
            )
        return (f"SELECT 1 FROM {catalog} WHERE {field} = ?", (name.upper(),))

    def _object_exists(self, cursor: _internal.Cursor, kind: str, name: str) -> bool:
        query, params = self._catalog_query(kind, name)
        cursor.execute(query, params)
        return cursor.fetchone() is not None

    def _validate_table(
        self, cursor: _internal.Cursor, name: str, required_columns: Sequence[str]
    ) -> None:
        if self.schema:
            cursor.execute(
                """SELECT COLUMN_NAME FROM ALL_TAB_COLUMNS
                WHERE OWNER = ? AND TABLE_NAME = ?""",
                (self.schema, name.upper()),
            )
        else:
            cursor.execute(
                "SELECT COLUMN_NAME FROM USER_TAB_COLUMNS WHERE TABLE_NAME = ?",
                (name.upper(),),
            )
        columns = {str(row[0]).lower() for row in cursor.fetchall()}
        missing = set(required_columns) - columns
        if missing:
            raise RuntimeError(
                f"DMDB table {name!r} is missing columns: {', '.join(sorted(missing))}"
            )

    @staticmethod
    def _migration_recorded(cursor: _internal.Cursor, version: int) -> bool:
        cursor.execute("SELECT 1 FROM store_migrations WHERE v = ?", (version,))
        return cursor.fetchone() is not None

    def setup(self) -> None:
        with self._connection() as conn:
            cursor = conn.cursor()
            try:
                for version, (kind, name, sql, required_columns) in enumerate(
                    STORE_MIGRATIONS
                ):
                    if not self._object_exists(cursor, kind, name):
                        try:
                            cursor.execute(sql)
                        except BaseException:
                            _internal.rollback_quietly(conn)
                            if not self._object_exists(cursor, kind, name):
                                raise
                    if kind == "table":
                        self._validate_table(cursor, name, required_columns)
                    if self._migration_recorded(cursor, version):
                        conn.rollback()
                        continue
                    try:
                        cursor.execute(STORE_MIGRATION_VERSION_SQL, (version,))
                        conn.commit()
                    except BaseException:
                        _internal.rollback_quietly(conn)
                        if not self._migration_recorded(cursor, version):
                            raise
            except BaseException:
                _internal.rollback_quietly(conn)
                raise
            finally:
                cursor.close()

    def _fetch_all(self, cursor: _internal.Cursor) -> list[dict[str, Any]]:
        cursor.execute(f"SELECT {STORE_COLUMNS} FROM langgraph_store")
        rows = _internal.fetchall_dict(cursor)
        for row in rows:
            row["namespace_data"] = _internal.read_clob(row["namespace_data"])
            row["item_value"] = _internal.read_clob(row["item_value"])
        return rows

    def _get_ops(
        self,
        cursor: _internal.Cursor,
        ops: Sequence[tuple[int, GetOp]],
        results: list[Result],
    ) -> None:
        for index, op in ops:
            namespace_data = dump_namespace(op.namespace)
            cursor.execute(
                f"""SELECT {STORE_COLUMNS} FROM langgraph_store
                WHERE namespace_hash = ? AND item_key = ?""",
                (namespace_hash(namespace_data), op.key),
            )
            row = _internal.fetchone_dict(cursor)
            if row is not None:
                row["namespace_data"] = _internal.read_clob(row["namespace_data"])
                row["item_value"] = _internal.read_clob(row["item_value"])
                results[index] = row_to_item(row, loader=self._deserializer)

    def _search_ops(
        self,
        rows: Sequence[dict[str, Any]],
        ops: Sequence[tuple[int, SearchOp]],
        results: list[Result],
    ) -> None:
        for index, op in ops:
            candidates = []
            for row in rows:
                namespace = load_namespace(row["namespace_data"])
                if namespace[: len(op.namespace_prefix)] != op.namespace_prefix:
                    continue
                item = row_to_search_item(row, loader=self._deserializer)
                if op.filter and not matches_filter(item.value, op.filter):
                    continue
                candidates.append(item)
            candidates.sort(
                key=lambda item: (item.updated_at, item.namespace, item.key),
                reverse=True,
            )
            results[index] = candidates[op.offset : op.offset + op.limit]

    @staticmethod
    def _list_namespace_ops(
        rows: Sequence[dict[str, Any]],
        ops: Sequence[tuple[int, ListNamespacesOp]],
        results: list[Result],
    ) -> None:
        namespaces = {load_namespace(row["namespace_data"]) for row in rows}
        for index, op in ops:
            selected = {
                namespace[: op.max_depth] if op.max_depth is not None else namespace
                for namespace in namespaces
                if matches_namespace(namespace, op.match_conditions)
            }
            ordered = sorted(selected)
            results[index] = ordered[op.offset : op.offset + op.limit]

    @staticmethod
    def _put_ops(
        cursor: _internal.Cursor,
        ops: Sequence[tuple[int, PutOp]],
    ) -> None:
        deduped: dict[tuple[tuple[str, ...], str], PutOp] = {}
        for _, op in ops:
            deduped[(op.namespace, op.key)] = op
        for op in deduped.values():
            namespace_data = dump_namespace(op.namespace)
            ns_hash = namespace_hash(namespace_data)
            if op.value is None:
                cursor.execute(
                    "DELETE FROM langgraph_store WHERE namespace_hash = ? AND item_key = ?",
                    (ns_hash, op.key),
                )
            else:
                _internal.configure_input_sizes(cursor, 2000, 64, 150, "clob")
                cursor.execute(
                    UPSERT_STORE_ITEM_SQL,
                    (namespace_data, ns_hash, op.key, dump_value(op.value)),
                )

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        grouped: dict[type, list[tuple[int, Op]]] = defaultdict(list)
        count = 0
        for count, op in enumerate(ops, start=1):
            grouped[type(op)].append((count - 1, op))
        results: list[Result] = [None] * count
        with self._cursor(write=True) as cursor:
            if GetOp in grouped:
                self._get_ops(
                    cursor,
                    cast(Sequence[tuple[int, GetOp]], grouped[GetOp]),
                    results,
                )
            rows: list[dict[str, Any]] | None = None
            if SearchOp in grouped or ListNamespacesOp in grouped:
                rows = self._fetch_all(cursor)
            if SearchOp in grouped:
                self._search_ops(
                    cast(list[dict[str, Any]], rows),
                    cast(Sequence[tuple[int, SearchOp]], grouped[SearchOp]),
                    results,
                )
            if ListNamespacesOp in grouped:
                self._list_namespace_ops(
                    cast(list[dict[str, Any]], rows),
                    cast(
                        Sequence[tuple[int, ListNamespacesOp]],
                        grouped[ListNamespacesOp],
                    ),
                    results,
                )
            if PutOp in grouped:
                self._put_ops(
                    cursor,
                    cast(Sequence[tuple[int, PutOp]], grouped[PutOp]),
                )
        return results

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        import asyncio

        return await asyncio.to_thread(self.batch, list(ops))


__all__ = ["DMDBStore"]
