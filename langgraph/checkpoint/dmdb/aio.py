"""Async facades for dmPython-backed checkpoint savers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.serde.base import SerializerProtocol
from typing_extensions import Self

from . import _internal
from .base import BaseDMDBSaver
from .dmpython import (
    DMDBSaver,
    _connection_factory,
    _validate_conn_params,
)
from .shallow import ShallowDMDBSaver


class AsyncDMDBSaver(BaseDMDBSaver):
    """Async CheckpointSaver using one factory-created connection per call."""

    sync_saver_class: type[DMDBSaver] = DMDBSaver

    def __init__(
        self,
        conn: Callable[[], _internal.Connection],
        *,
        serde: SerializerProtocol | None = None,
        schema: str | None = None,
    ) -> None:
        if _internal.is_connection(conn):
            raise TypeError(
                "AsyncDMDBSaver requires a connection factory; a dmPython connection "
                "cannot be shared with worker threads."
            )
        if not callable(conn):
            raise TypeError("AsyncDMDBSaver requires a connection factory")
        super().__init__(serde=serde)
        self._sync = self.sync_saver_class(conn, serde=self.serde, schema=schema)

    @classmethod
    def from_conn_string(
        cls,
        conn_string: str,
        *,
        serde: SerializerProtocol | None = None,
    ) -> Self:
        params = DMDBSaver.parse_conn_string(conn_string)
        return cls(_connection_factory(params), serde=serde, schema=params.schema)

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
        return cls(_connection_factory(params), serde=serde, schema=params.schema)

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

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        return self._sync.list(config, filter=filter, before=before, limit=limit)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        values = await asyncio.to_thread(
            lambda: list(
                self._sync.list(config, filter=filter, before=before, limit=limit)
            )
        )
        for value in values:
            yield value

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._sync.get_tuple(config)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self._sync.get_tuple, config)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self._sync.put(config, checkpoint, metadata, new_versions)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(
            self._sync.put, config, checkpoint, metadata, new_versions
        )

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._sync.put_writes(config, writes, task_id, task_path)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(
            self._sync.put_writes, config, writes, task_id, task_path
        )

    def delete_thread(self, thread_id: str) -> None:
        self._sync.delete_thread(thread_id)

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self._sync.delete_thread, thread_id)


class AsyncShallowDMDBSaver(AsyncDMDBSaver):
    """Async facade for :class:`ShallowDMDBSaver`."""

    sync_saver_class = ShallowDMDBSaver


__all__ = ["AsyncDMDBSaver", "AsyncShallowDMDBSaver"]
