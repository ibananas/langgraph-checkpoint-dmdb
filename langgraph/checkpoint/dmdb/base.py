"""Database-independent behavior and DM SQL for the synchronous saver."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.serde.types import TASKS

from ._internal import read_blob, read_clob

MAX_NAMESPACE_LENGTH = 2000
QUERY_BATCH_SIZE = 200
FILTER_BATCH_SIZE = 100


@dataclass(frozen=True)
class Migration:
    kind: Literal["table", "index"]
    name: str
    sql: str
    required_columns: tuple[str, ...] = ()


MIGRATIONS = (
    Migration(
        "table",
        "checkpoint_migrations",
        """CREATE TABLE checkpoint_migrations (
            v INTEGER NOT NULL,
            PRIMARY KEY (v)
        )""",
        ("v",),
    ),
    Migration(
        "table",
        "checkpoints",
        """CREATE TABLE checkpoints (
            thread_id VARCHAR(150) NOT NULL,
            checkpoint_ns VARCHAR(2000) NOT NULL,
            checkpoint_ns_hash CHAR(64) NOT NULL,
            checkpoint_id VARCHAR(150) NOT NULL,
            parent_checkpoint_id VARCHAR(150),
            checkpoint CLOB NOT NULL,
            metadata CLOB NOT NULL,
            PRIMARY KEY (thread_id, checkpoint_ns_hash, checkpoint_id)
        )""",
        (
            "thread_id",
            "checkpoint_ns",
            "checkpoint_ns_hash",
            "checkpoint_id",
            "parent_checkpoint_id",
            "checkpoint",
            "metadata",
        ),
    ),
    Migration(
        "table",
        "checkpoint_blobs",
        """CREATE TABLE checkpoint_blobs (
            thread_id VARCHAR(150) NOT NULL,
            checkpoint_ns VARCHAR(2000) NOT NULL,
            checkpoint_ns_hash CHAR(64) NOT NULL,
            channel VARCHAR(150) NOT NULL,
            version VARCHAR(150) NOT NULL,
            type_name VARCHAR(150) NOT NULL,
            blob_data BLOB,
            PRIMARY KEY (
                thread_id, checkpoint_ns_hash, channel, version
            )
        )""",
        (
            "thread_id",
            "checkpoint_ns",
            "checkpoint_ns_hash",
            "channel",
            "version",
            "type_name",
            "blob_data",
        ),
    ),
    Migration(
        "table",
        "checkpoint_writes",
        """CREATE TABLE checkpoint_writes (
            thread_id VARCHAR(150) NOT NULL,
            checkpoint_ns VARCHAR(2000) NOT NULL,
            checkpoint_ns_hash CHAR(64) NOT NULL,
            checkpoint_id VARCHAR(150) NOT NULL,
            task_id VARCHAR(150) NOT NULL,
            task_path VARCHAR(2000) NOT NULL,
            idx INTEGER NOT NULL,
            channel VARCHAR(150) NOT NULL,
            type_name VARCHAR(150) NOT NULL,
            blob_data BLOB NOT NULL,
            PRIMARY KEY (
                thread_id, checkpoint_ns_hash, checkpoint_id, task_id, idx
            )
        )""",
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
    ),
    Migration(
        "index",
        "checkpoints_thread_checkpoint_idx",
        """CREATE INDEX checkpoints_thread_checkpoint_idx
        ON checkpoints (thread_id, checkpoint_id, checkpoint_ns_hash)""",
    ),
    Migration(
        "index",
        "checkpoint_writes_thread_checkpoint_idx",
        """CREATE INDEX checkpoint_writes_thread_checkpoint_idx
        ON checkpoint_writes (thread_id, checkpoint_id)""",
    ),
)

MIGRATION_VERSION_SQL = """MERGE INTO checkpoint_migrations t
USING (SELECT CAST(? AS INTEGER) AS v FROM DUAL) s
ON (t.v = s.v)
WHEN NOT MATCHED THEN INSERT (v) VALUES (s.v)"""

UPSERT_CHECKPOINT_BLOB_SQL = """MERGE INTO checkpoint_blobs t
USING (
    SELECT CAST(? AS VARCHAR(150)) AS thread_id,
           CAST(? AS VARCHAR(2000)) AS checkpoint_ns,
           CAST(? AS CHAR(64)) AS checkpoint_ns_hash,
           CAST(? AS VARCHAR(150)) AS channel,
           CAST(? AS VARCHAR(150)) AS version,
           CAST(? AS VARCHAR(150)) AS type_name,
           CAST(? AS BLOB) AS blob_data
    FROM DUAL
) s
ON (
    t.thread_id = s.thread_id
    AND t.checkpoint_ns_hash = s.checkpoint_ns_hash
    AND t.channel = s.channel
    AND t.version = s.version
)
WHEN NOT MATCHED THEN INSERT (
    thread_id, checkpoint_ns, checkpoint_ns_hash,
    channel, version, type_name, blob_data
) VALUES (
    s.thread_id, s.checkpoint_ns, s.checkpoint_ns_hash,
    s.channel, s.version, s.type_name, s.blob_data
)"""

UPSERT_CHECKPOINT_SQL = """MERGE INTO checkpoints t
USING (
    SELECT CAST(? AS VARCHAR(150)) AS thread_id,
           CAST(? AS VARCHAR(2000)) AS checkpoint_ns,
           CAST(? AS CHAR(64)) AS checkpoint_ns_hash,
           CAST(? AS VARCHAR(150)) AS checkpoint_id,
           CAST(? AS VARCHAR(150)) AS parent_checkpoint_id,
           CAST(? AS CLOB) AS checkpoint,
           CAST(? AS CLOB) AS metadata
    FROM DUAL
) s
ON (
    t.thread_id = s.thread_id
    AND t.checkpoint_ns_hash = s.checkpoint_ns_hash
    AND t.checkpoint_id = s.checkpoint_id
)
WHEN MATCHED THEN UPDATE SET
    t.checkpoint = s.checkpoint,
    t.metadata = s.metadata
WHEN NOT MATCHED THEN INSERT (
    thread_id, checkpoint_ns, checkpoint_ns_hash,
    checkpoint_id, parent_checkpoint_id, checkpoint, metadata
) VALUES (
    s.thread_id, s.checkpoint_ns, s.checkpoint_ns_hash,
    s.checkpoint_id, s.parent_checkpoint_id, s.checkpoint, s.metadata
)"""

_WRITE_SOURCE_SQL = """MERGE INTO checkpoint_writes t
USING (
    SELECT CAST(? AS VARCHAR(150)) AS thread_id,
           CAST(? AS VARCHAR(2000)) AS checkpoint_ns,
           CAST(? AS CHAR(64)) AS checkpoint_ns_hash,
           CAST(? AS VARCHAR(150)) AS checkpoint_id,
           CAST(? AS VARCHAR(150)) AS task_id,
           CAST(? AS VARCHAR(2000)) AS task_path,
           CAST(? AS INTEGER) AS idx,
           CAST(? AS VARCHAR(150)) AS channel,
           CAST(? AS VARCHAR(150)) AS type_name,
           CAST(? AS BLOB) AS blob_data
    FROM DUAL
) s
ON (
    t.thread_id = s.thread_id
    AND t.checkpoint_ns_hash = s.checkpoint_ns_hash
    AND t.checkpoint_id = s.checkpoint_id
    AND t.task_id = s.task_id
    AND t.idx = s.idx
)"""

_WRITE_INSERT_SQL = """WHEN NOT MATCHED THEN INSERT (
    thread_id, checkpoint_ns, checkpoint_ns_hash,
    checkpoint_id, task_id, task_path, idx,
    channel, type_name, blob_data
) VALUES (
    s.thread_id, s.checkpoint_ns, s.checkpoint_ns_hash,
    s.checkpoint_id, s.task_id, s.task_path, s.idx,
    s.channel, s.type_name, s.blob_data
)"""

UPSERT_CHECKPOINT_WRITE_SQL = (
    _WRITE_SOURCE_SQL
    + """
WHEN MATCHED THEN UPDATE SET
    t.channel = s.channel,
    t.type_name = s.type_name,
    t.blob_data = s.blob_data
"""
    + _WRITE_INSERT_SQL
)
INSERT_CHECKPOINT_WRITE_SQL = _WRITE_SOURCE_SQL + "\n" + _WRITE_INSERT_SQL

CHECKPOINT_COLUMNS = """thread_id, checkpoint_ns, checkpoint_ns_hash,
checkpoint_id, parent_checkpoint_id, checkpoint, metadata"""


def namespace_hash(checkpoint_ns: str) -> str:
    return hashlib.sha256(checkpoint_ns.encode("utf-8")).hexdigest()


def validate_namespace(checkpoint_ns: object) -> str:
    if not isinstance(checkpoint_ns, str):
        raise TypeError("checkpoint_ns must be a string")
    if len(checkpoint_ns) > MAX_NAMESPACE_LENGTH:
        raise ValueError(
            f"checkpoint_ns exceeds the {MAX_NAMESPACE_LENGTH}-character limit"
        )
    return checkpoint_ns


def _strip_null_chars(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, list):
        return [_strip_null_chars(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_null_chars(item) for item in value)
    if isinstance(value, dict):
        return {
            _strip_null_chars(key): _strip_null_chars(item)
            for key, item in value.items()
        }
    return value


def metadata_contains(actual: Any, candidate: Any) -> bool:
    if isinstance(candidate, Mapping):
        return isinstance(actual, Mapping) and all(
            key in actual and metadata_contains(actual[key], value)
            for key, value in candidate.items()
        )
    if isinstance(candidate, list):
        return isinstance(actual, list) and all(
            any(metadata_contains(item, expected) for item in actual)
            for expected in candidate
        )
    if isinstance(candidate, bool) or isinstance(actual, bool):
        return type(actual) is type(candidate) and actual == candidate
    if isinstance(candidate, (int, float)) and isinstance(actual, (int, float)):
        return actual == candidate
    return type(actual) is type(candidate) and actual == candidate


class BaseDMDBSaver(BaseCheckpointSaver[str]):
    """Shared serialization behavior for the dmPython implementation."""

    MIGRATIONS = MIGRATIONS
    UPSERT_CHECKPOINT_BLOB_SQL = UPSERT_CHECKPOINT_BLOB_SQL
    UPSERT_CHECKPOINT_SQL = UPSERT_CHECKPOINT_SQL
    UPSERT_CHECKPOINT_WRITE_SQL = UPSERT_CHECKPOINT_WRITE_SQL
    INSERT_CHECKPOINT_WRITE_SQL = INSERT_CHECKPOINT_WRITE_SQL

    jsonplus_serde = JsonPlusSerializer()

    def _migrate_pending_sends(
        self,
        pending_sends: list[tuple[str, bytes]],
        checkpoint: Checkpoint,
        channel_values: list[tuple[str, str, bytes | None]],
    ) -> None:
        if not pending_sends:
            return
        type_name, blob = self.serde.dumps_typed(
            [self.serde.loads_typed(item) for item in pending_sends]
        )
        channel_values.append((TASKS, type_name, blob))
        checkpoint["channel_versions"][TASKS] = (
            max(checkpoint["channel_versions"].values())
            if checkpoint["channel_versions"]
            else self.get_next_version(None, None)
        )

    def _load_blobs(
        self, blob_values: Sequence[tuple[str, str, bytes | None]]
    ) -> dict[str, Any]:
        return {
            channel: self.serde.loads_typed((type_name, blob))
            for channel, type_name, blob in blob_values
            if type_name != "empty" and blob is not None
        }

    def _dump_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        values: Mapping[str, Any],
        versions: ChannelVersions,
    ) -> list[tuple[str, str, str, str, str, str, bytes | None]]:
        ns_hash = namespace_hash(checkpoint_ns)
        return [
            (
                thread_id,
                checkpoint_ns,
                ns_hash,
                channel,
                str(version),
                *(
                    self.serde.dumps_typed(values[channel])
                    if channel in values
                    else ("empty", None)
                ),
            )
            for channel, version in versions.items()
        ]

    def _load_writes(
        self, writes: Sequence[tuple[str, str, str, bytes]]
    ) -> list[tuple[str, str, Any]]:
        return [
            (task_id, channel, self.serde.loads_typed((type_name, blob)))
            for task_id, channel, type_name, blob in writes
        ]

    def _dump_writes(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        task_id: str,
        task_path: str,
        writes: Sequence[tuple[str, Any]],
    ) -> list[tuple[str, str, str, str, str, str, int, str, str, bytes]]:
        ns_hash = namespace_hash(checkpoint_ns)
        return [
            (
                thread_id,
                checkpoint_ns,
                ns_hash,
                checkpoint_id,
                task_id,
                task_path,
                WRITES_IDX_MAP.get(channel, idx),
                channel,
                *self.serde.dumps_typed(value),
            )
            for idx, (channel, value) in enumerate(writes)
        ]

    def _load_checkpoint(self, value: object) -> Checkpoint:
        return cast(Checkpoint, json.loads(read_clob(value)))

    def _dump_checkpoint(self, checkpoint: Checkpoint) -> str:
        return json.dumps(checkpoint, ensure_ascii=False, separators=(",", ":"))

    def _load_metadata(self, value: object) -> CheckpointMetadata:
        metadata = read_clob(value)
        try:
            return cast(CheckpointMetadata, json.loads(metadata))
        except (TypeError, json.JSONDecodeError):
            return cast(
                CheckpointMetadata, self.jsonplus_serde.loads(metadata.encode())
            )

    def _dump_metadata(self, metadata: CheckpointMetadata) -> str:
        metadata = cast(CheckpointMetadata, _strip_null_chars(metadata))
        try:
            return json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
        except TypeError:
            return self.jsonplus_serde.dumps(metadata).decode("utf-8")

    def _load_checkpoint_tuple(self, value: Mapping[str, Any]) -> CheckpointTuple:
        checkpoint = cast(Checkpoint, value["checkpoint"])
        inline_values = checkpoint.get("channel_values") or {}
        checkpoint_with_blobs = cast(
            Checkpoint,
            {
                **checkpoint,
                "channel_values": {
                    **inline_values,
                    **self._load_blobs(value.get("channel_values", ())),
                },
            },
        )
        parent_id = value.get("parent_checkpoint_id")
        return CheckpointTuple(
            {
                "configurable": {
                    "thread_id": str(value["thread_id"]),
                    "checkpoint_ns": str(value["checkpoint_ns"]),
                    "checkpoint_id": str(value["checkpoint_id"]),
                }
            },
            checkpoint_with_blobs,
            cast(CheckpointMetadata, value["metadata"]),
            (
                {
                    "configurable": {
                        "thread_id": str(value["thread_id"]),
                        "checkpoint_ns": str(value["checkpoint_ns"]),
                        "checkpoint_id": str(parent_id),
                    }
                }
                if parent_id
                else None
            ),
            self._load_writes(value.get("pending_writes", ())),
        )

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"


def blob_from_row(value: object | None) -> bytes | None:
    return read_blob(value) if value is not None else None
