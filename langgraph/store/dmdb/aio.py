"""Async LangGraph Store facade for dmPython."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from typing import Any

from langgraph.store.base import BaseStore, Op, Result
from typing_extensions import Self

from langgraph.checkpoint.dmdb import _internal
from langgraph.checkpoint.dmdb.dmpython import (
    DMDBSaver,
    _connection_factory,
    _validate_conn_params,
)

from .dmpython import DMDBStore


class AsyncDMDBStore(BaseStore):
    """Async Store using a fresh dmPython connection in each worker call."""

    def __init__(
        self,
        conn: Callable[[], _internal.Connection],
        *,
        deserializer: Callable[[bytes], dict[str, Any]] | None = None,
        schema: str | None = None,
    ) -> None:
        if _internal.is_connection(conn):
            raise TypeError(
                "AsyncDMDBStore requires a connection factory; a dmPython connection "
                "cannot be shared with worker threads."
            )
        if not callable(conn):
            raise TypeError("AsyncDMDBStore requires a connection factory")
        super().__init__()
        self._sync = DMDBStore(conn, deserializer=deserializer, schema=schema)

    @classmethod
    def from_conn_string(
        cls,
        conn_string: str,
        *,
        deserializer: Callable[[bytes], dict[str, Any]] | None = None,
    ) -> Self:
        params = DMDBSaver.parse_conn_string(conn_string)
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

    async def __aenter__(self) -> Self:
        self._sync._ensure_open()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    def close(self) -> None:
        self._sync.close()

    async def aclose(self) -> None:
        self.close()

    async def setup(self) -> None:
        await asyncio.to_thread(self._sync.setup)

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        return self._sync.batch(ops)

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return await asyncio.to_thread(self._sync.batch, list(ops))


__all__ = ["AsyncDMDBStore"]
