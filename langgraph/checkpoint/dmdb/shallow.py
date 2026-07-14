"""Shallow DMDB checkpointer retaining only the latest checkpoint."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from langgraph.checkpoint.serde.types import TASKS

from . import _internal
from .base import (
    UPSERT_CHECKPOINT_BLOB_SQL,
    UPSERT_CHECKPOINT_SQL,
    namespace_hash,
    validate_namespace,
)
from .dmpython import DMDBSaver


class ShallowDMDBSaver(DMDBSaver):
    """DMDB saver that retains only the latest checkpoint per namespace.

    The class uses the same schema as :class:`DMDBSaver`, but prunes superseded
    checkpoints and blobs transactionally. Do not mix shallow and full savers in
    the same DM schema.
    """

    def _hydrate_pending_sends(
        self,
        cursor: _internal.Cursor,
        values: list[dict[str, Any]],
    ) -> None:
        keys = sorted(
            {(value["thread_id"], value["checkpoint_ns_hash"]) for value in values}
        )
        grouped: dict[tuple[str, str], list[tuple[str, str, int, str, bytes]]] = (
            defaultdict(list)
        )
        for thread_id, ns_hash in keys:
            cursor.execute(
                """SELECT thread_id, checkpoint_ns_hash, task_path, task_id,
                idx, type_name, blob_data FROM checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns_hash = ? AND channel = ?""",
                (thread_id, ns_hash, TASKS),
            )
            for row in _internal.fetchall_dict(cursor):
                grouped[
                    (str(row["thread_id"]), str(row["checkpoint_ns_hash"]).strip())
                ].append(
                    (
                        str(row["task_path"]),
                        str(row["task_id"]),
                        int(row["idx"]),
                        str(row["type_name"]),
                        _internal.read_blob(row["blob_data"]),
                    )
                )
        for value in values:
            sends = sorted(
                grouped[(value["thread_id"], value["checkpoint_ns_hash"])],
                key=lambda item: (item[0], item[1], item[2]),
            )
            value["checkpoint"]["pending_sends"] = [
                self.serde.loads_typed((type_name, blob))
                for _path, _task_id, _idx, type_name, blob in sends
            ]

    def _load_checkpoint_tuple(self, value: Mapping[str, Any]) -> CheckpointTuple:
        return super()._load_checkpoint_tuple({**value, "parent_checkpoint_id": None})

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = dict(config["configurable"])
        configurable.pop("checkpoint_id", None)
        return super().get_tuple({**config, "configurable": configurable})

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if config is not None:
            configurable = dict(config.get("configurable") or {})
            configurable.pop("checkpoint_id", None)
            config = {**config, "configurable": configurable}
        return super().list(config, filter=filter, before=before, limit=limit)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = self._validated_namespace(configurable.get("checkpoint_ns", ""))
        previous_id = get_checkpoint_id(config)
        checkpoint_id = str(checkpoint["id"])
        ns_hash = namespace_hash(checkpoint_ns)
        checkpoint_copy: dict[str, Any] = dict(checkpoint)
        channel_values = dict(checkpoint_copy.pop("channel_values", {}) or {})
        current_versions = checkpoint.get("channel_versions", {})
        blobs = self._dump_blobs(
            thread_id,
            checkpoint_ns,
            channel_values,
            current_versions,
        )
        with self._cursor(write=True) as cursor:
            cursor.execute(
                """DELETE FROM checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns_hash = ?
                AND checkpoint_id <> ? AND checkpoint_id <> ?""",
                (thread_id, ns_hash, checkpoint_id, str(previous_id or "")),
            )
            cursor.execute(
                "DELETE FROM checkpoint_blobs WHERE thread_id = ? AND checkpoint_ns_hash = ?",
                (thread_id, ns_hash),
            )
            if blobs:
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
                    ns_hash,
                    checkpoint_id,
                    str(previous_id) if previous_id else None,
                    self._dump_checkpoint(cast(Checkpoint, checkpoint_copy)),
                    self._dump_metadata(get_checkpoint_metadata(config, metadata)),
                ),
            )
            cursor.execute(
                """DELETE FROM checkpoints WHERE thread_id = ?
                AND checkpoint_ns_hash = ? AND checkpoint_id <> ?""",
                (thread_id, ns_hash, checkpoint_id),
            )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }

    @staticmethod
    def _validated_namespace(value: object) -> str:
        return validate_namespace(value)


__all__ = ["ShallowDMDBSaver"]
