"""Internal DB-API helpers for the synchronous DMDB saver."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Protocol, TypeVar, Union, cast


class Cursor(Protocol):
    description: Sequence[Sequence[Any]] | None
    rowcount: int

    def execute(
        self,
        operation: str,
        parameters: Sequence[Any] = ...,
        /,
    ) -> object: ...

    def executemany(
        self,
        operation: str,
        seq_of_parameters: Sequence[Sequence[Any]],
        /,
    ) -> object: ...

    def fetchone(self) -> Sequence[Any] | None: ...

    def fetchall(self) -> Sequence[Sequence[Any]]: ...

    def fetchmany(self, size: int = ...) -> Sequence[Sequence[Any]]: ...

    def setinputsizes(self, *sizes: object) -> None: ...

    def close(self) -> None: ...


class Connection(Protocol):
    def cursor(self) -> Cursor: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...

    def close(self) -> None: ...


C = TypeVar("C", bound=Connection)
ConnectionFactory = Callable[[], C]
Conn = Union[C, ConnectionFactory[C]]


def is_connection(value: object) -> bool:
    try:
        return callable(value.cursor)  # type: ignore[attr-defined]
    except AttributeError:
        return False


@contextmanager
def get_connection(
    source: Conn[C],
    *,
    direct_lock: threading.RLock,
    direct_thread_id: int | None,
) -> Iterator[C]:
    """Yield a borrowed direct connection or an owned factory connection."""
    if is_connection(source):
        if direct_thread_id != threading.get_ident():
            raise RuntimeError(
                "A direct dmPython connection cannot be used from another thread; "
                "construct DMDBSaver with a connection factory instead."
            )
        with direct_lock:
            yield cast(C, source)
        return

    if not callable(source):
        raise TypeError(f"Invalid DMDB connection source: {type(source)!r}")

    conn = source()
    if not is_connection(conn):
        raise TypeError(f"Connection factory returned an invalid value: {type(conn)!r}")
    try:
        yield conn
    finally:
        conn.close()


def column_names(cursor: Cursor) -> list[str]:
    return [str(column[0]).lower() for column in cursor.description or ()]


def row_to_dict(columns: Sequence[str], row: Sequence[Any]) -> dict[str, Any]:
    return dict(zip(columns, row))


def fetchone_dict(cursor: Cursor) -> dict[str, Any] | None:
    columns = column_names(cursor)
    row = cursor.fetchone()
    return row_to_dict(columns, row) if row is not None else None


def fetchall_dict(cursor: Cursor) -> list[dict[str, Any]]:
    columns = column_names(cursor)
    return [row_to_dict(columns, row) for row in cursor.fetchall()]


def fetchmany_dict(cursor: Cursor, size: int) -> list[dict[str, Any]]:
    columns = column_names(cursor)
    return [row_to_dict(columns, row) for row in cursor.fetchmany(size)]


def execute_batch(
    cursor: Cursor,
    operation: str,
    parameters: Sequence[Sequence[Any]],
) -> None:
    """Execute DM MERGE rows individually within the caller's transaction.

    dmPython 2.5.32 may size executemany buffers from an earlier row and raise
    ``-70005 String truncated`` when later serialized BLOB values are larger.
    """
    for row in parameters:
        cursor.execute(operation, row)


def configure_input_sizes(cursor: Cursor, *sizes: int | str) -> None:
    """Configure dmPython bind sizes without importing the driver in test fakes."""
    try:
        import dmPython  # type: ignore[import-not-found]
    except ImportError:
        return
    try:
        resolved = [
            getattr(dmPython, size.upper()) if isinstance(size, str) else size
            for size in sizes
        ]
    except AttributeError:
        return
    cursor.setinputsizes(*resolved)


def _read_lob(value: object) -> object:
    read = getattr(value, "read", None)
    return _read_lob(read()) if callable(read) else value


def read_clob(value: object) -> str:
    value = _read_lob(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8")
    raise TypeError(f"Unsupported CLOB value: {type(value)!r}")


def read_blob(value: object) -> bytes:
    value = _read_lob(value)
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"Unsupported BLOB value: {type(value)!r}")


def rollback_quietly(conn: Connection) -> None:
    try:
        conn.rollback()
    except Exception:
        pass
