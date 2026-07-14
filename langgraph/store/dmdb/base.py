"""DMDB SQL and Python value semantics for LangGraph Store."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from langgraph.store.base import Item, MatchCondition, SearchItem

from langgraph.checkpoint.dmdb._internal import read_clob

MAX_NAMESPACE_TEXT_LENGTH = 2000

STORE_MIGRATIONS = (
    (
        "table",
        "store_migrations",
        """CREATE TABLE store_migrations (
            v INTEGER NOT NULL,
            PRIMARY KEY (v)
        )""",
        ("v",),
    ),
    (
        "table",
        "langgraph_store",
        """CREATE TABLE langgraph_store (
            namespace_data VARCHAR(2000) NOT NULL,
            namespace_hash CHAR(64) NOT NULL,
            item_key VARCHAR(150) NOT NULL,
            item_value CLOB NOT NULL,
            created_at TIMESTAMP NOT NULL,
            updated_at TIMESTAMP NOT NULL,
            PRIMARY KEY (namespace_hash, item_key)
        )""",
        (
            "namespace_data",
            "namespace_hash",
            "item_key",
            "item_value",
            "created_at",
            "updated_at",
        ),
    ),
    (
        "index",
        "langgraph_store_updated_idx",
        "CREATE INDEX langgraph_store_updated_idx ON langgraph_store (updated_at)",
        (),
    ),
)

STORE_MIGRATION_VERSION_SQL = """MERGE INTO store_migrations t
USING (SELECT CAST(? AS INTEGER) AS v FROM DUAL) s
ON (t.v = s.v)
WHEN NOT MATCHED THEN INSERT (v) VALUES (s.v)"""

UPSERT_STORE_ITEM_SQL = """MERGE INTO langgraph_store t
USING (
    SELECT CAST(? AS VARCHAR(2000)) AS namespace_data,
           CAST(? AS CHAR(64)) AS namespace_hash,
           CAST(? AS VARCHAR(150)) AS item_key,
           CAST(? AS CLOB) AS item_value
    FROM DUAL
) s
ON (t.namespace_hash = s.namespace_hash AND t.item_key = s.item_key)
WHEN MATCHED THEN UPDATE SET
    t.namespace_data = s.namespace_data,
    t.item_value = s.item_value,
    t.updated_at = CURRENT_TIMESTAMP
WHEN NOT MATCHED THEN INSERT (
    namespace_data, namespace_hash, item_key, item_value,
    created_at, updated_at
) VALUES (
    s.namespace_data, s.namespace_hash, s.item_key, s.item_value,
    CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
)"""


def dump_namespace(namespace: tuple[str, ...]) -> str:
    value = json.dumps(namespace, ensure_ascii=False, separators=(",", ":"))
    if len(value) > MAX_NAMESPACE_TEXT_LENGTH:
        raise ValueError(
            f"Serialized namespace exceeds {MAX_NAMESPACE_TEXT_LENGTH} characters"
        )
    return value


def load_namespace(value: object) -> tuple[str, ...]:
    loaded = json.loads(read_clob(value) if not isinstance(value, str) else value)
    if not isinstance(loaded, list) or not all(
        isinstance(item, str) for item in loaded
    ):
        raise ValueError("Invalid namespace stored in DMDB")
    return tuple(loaded)


def namespace_hash(namespace_data: str) -> str:
    return hashlib.sha256(namespace_data.encode("utf-8")).hexdigest()


def dump_value(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_value(
    value: object,
    loader: Callable[[bytes], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    text = read_clob(value)
    if loader is not None:
        return loader(text.encode("utf-8"))
    loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError("LangGraph Store values must deserialize to a dictionary")
    return loaded


def normalize_datetime(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    raise TypeError(f"Unsupported DMDB timestamp value: {type(value)!r}")


def row_to_item(
    row: Mapping[str, Any],
    *,
    loader: Callable[[bytes], dict[str, Any]] | None = None,
) -> Item:
    return Item(
        value=load_value(row["item_value"], loader),
        key=str(row["item_key"]),
        namespace=load_namespace(row["namespace_data"]),
        created_at=normalize_datetime(row["created_at"]),
        updated_at=normalize_datetime(row["updated_at"]),
    )


def row_to_search_item(
    row: Mapping[str, Any],
    *,
    loader: Callable[[bytes], dict[str, Any]] | None = None,
) -> SearchItem:
    item = row_to_item(row, loader=loader)
    return SearchItem(
        value=item.value,
        key=item.key,
        namespace=item.namespace,
        created_at=item.created_at,
        updated_at=item.updated_at,
        score=None,
    )


_MISSING = object()


def _path_value(value: Mapping[str, Any], path: str) -> object:
    current: object = value
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _json_equal(actual: object, expected: object) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    return actual == expected


def matches_filter(value: Mapping[str, Any], filter_value: Mapping[str, Any]) -> bool:
    for key, condition in filter_value.items():
        actual = _path_value(value, key)
        if actual is _MISSING:
            return False
        if isinstance(condition, Mapping) and any(
            str(operator).startswith("$") for operator in condition
        ):
            for operator, expected in condition.items():
                if operator == "$eq":
                    matched = _json_equal(actual, expected)
                elif operator == "$ne":
                    matched = not _json_equal(actual, expected)
                elif operator == "$gt":
                    matched = actual > expected
                elif operator == "$gte":
                    matched = actual >= expected
                elif operator == "$lt":
                    matched = actual < expected
                elif operator == "$lte":
                    matched = actual <= expected
                else:
                    raise ValueError(f"Unsupported operator: {operator}")
                if not matched:
                    return False
        elif not _json_equal(actual, condition):
            return False
    return True


def _path_matches(
    namespace: tuple[str, ...],
    condition: MatchCondition,
) -> bool:
    path = tuple(condition.path)
    if len(path) > len(namespace):
        return False
    if condition.match_type == "prefix":
        candidate = namespace[: len(path)]
    elif condition.match_type == "suffix":
        candidate = namespace[-len(path) :] if path else ()
    else:
        return False
    return all(
        expected == "*" or expected == actual
        for expected, actual in zip(path, candidate)
    )


def matches_namespace(
    namespace: tuple[str, ...],
    conditions: tuple[MatchCondition, ...] | None,
) -> bool:
    return not conditions or all(_path_matches(namespace, item) for item in conditions)


__all__ = [
    "STORE_MIGRATIONS",
    "STORE_MIGRATION_VERSION_SQL",
    "UPSERT_STORE_ITEM_SQL",
    "dump_namespace",
    "dump_value",
    "load_namespace",
    "matches_filter",
    "matches_namespace",
    "namespace_hash",
    "row_to_item",
    "row_to_search_item",
]
