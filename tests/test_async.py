from __future__ import annotations

import pytest
from langgraph.checkpoint.base import create_checkpoint, empty_checkpoint
from langgraph.checkpoint.serde.types import TASKS
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from langgraph.checkpoint.dmdb import AsyncDMDBSaver
from tests.fakes import FakeConnectionFactory, FakeDatabase


class State(TypedDict):
    question: str
    answer: str


def _build_graph(saver: AsyncDMDBSaver):
    def ask(state: State) -> dict[str, str]:
        answer = interrupt(state["question"])
        return {"answer": str(answer)}

    builder = StateGraph(State)
    builder.add_node("ask", ask)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    return builder.compile(checkpointer=saver)


@pytest.mark.anyio
async def test_async_graph_interrupt_resume_and_history() -> None:
    database = FakeDatabase()
    config = {"configurable": {"thread_id": "async-graph"}}
    saver_1 = AsyncDMDBSaver(FakeConnectionFactory(database))
    await saver_1.setup()
    graph_1 = _build_graph(saver_1)
    events = [
        event
        async for event in graph_1.astream(
            {"question": "continue?", "answer": ""},
            config,
            stream_mode="updates",
        )
    ]
    assert events[-1]["__interrupt__"]
    await saver_1.aclose()

    saver_2 = AsyncDMDBSaver(FakeConnectionFactory(database))
    await saver_2.setup()
    graph_2 = _build_graph(saver_2)
    result = await graph_2.ainvoke(Command(resume="approved"), config)
    history = [item async for item in graph_2.aget_state_history(config)]
    await saver_2.aclose()

    assert result["answer"] == "approved"
    assert len(history) >= 3


@pytest.mark.anyio
async def test_async_pending_sends_and_sync_facade() -> None:
    database = FakeDatabase()
    saver = AsyncDMDBSaver(FakeConnectionFactory(database))
    await saver.setup()
    config = {"configurable": {"thread_id": "async-pending", "checkpoint_ns": ""}}
    first = empty_checkpoint()
    first["id"] = "0001"
    saved_first = await saver.aput(config, first, {}, {})
    await saver.aput_writes(saved_first, [(TASKS, "one"), (TASKS, "two")], "task")
    second = create_checkpoint(first, {}, 1, id="0002")
    saved_second = await saver.aput(saved_first, second, {}, {})

    loaded = await saver.aget_tuple(saved_second)
    sync_loaded = saver.get_tuple(saved_second)
    await saver.aclose()

    assert loaded is not None
    assert loaded.checkpoint["channel_values"][TASKS] == ["one", "two"]
    assert sync_loaded is not None
    assert sync_loaded.config == loaded.config
    assert (
        sync_loaded.checkpoint["channel_values"] == loaded.checkpoint["channel_values"]
    )
    assert sync_loaded.pending_writes == loaded.pending_writes
