from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from langgraph.checkpoint.dmdb import DMDBSaver
from tests.fakes import FakeConnection, FakeConnectionFactory, FakeDatabase


class State(TypedDict):
    question: str
    answer: str


def _build_graph(saver: DMDBSaver):
    def ask_human(state: State) -> dict[str, str]:
        answer = interrupt({"question": state["question"]})
        return {"answer": str(answer)}

    builder = StateGraph(State)
    builder.add_node("ask_human", ask_human)
    builder.add_edge(START, "ask_human")
    builder.add_edge("ask_human", END)
    return builder.compile(checkpointer=saver)


def test_interrupt_resume_after_rebuilding_graph() -> None:
    database = FakeDatabase()
    config = {"configurable": {"thread_id": "real-builder-shape"}}

    saver_1 = DMDBSaver(FakeConnectionFactory(database))
    saver_1.setup()
    graph_1 = _build_graph(saver_1)
    events = list(
        graph_1.stream(
            {"question": "continue?", "answer": ""},
            config,
            stream_mode="updates",
        )
    )
    assert events[-1]["__interrupt__"]
    assert graph_1.get_state(config).next == ("ask_human",)
    saver_1.close()

    saver_2 = DMDBSaver(FakeConnectionFactory(database))
    saver_2.setup()
    graph_2 = _build_graph(saver_2)
    result = graph_2.invoke(Command(resume="approved"), config)

    assert result["answer"] == "approved"
    assert graph_2.get_state(config).next == ()
    assert len(list(graph_2.get_state_history(config))) >= 3


def test_structured_dm_config_outlives_builder_and_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = FakeDatabase()
    connections: list[FakeConnection] = []
    connect_calls: list[dict[str, object]] = []
    dm_config = SimpleNamespace(
        host="localhost",
        port="5236",
        username="sysdba",
        password="p@ss:/word",
        database="test_schema",
    )

    def connect(**kwargs: object) -> FakeConnection:
        connect_calls.append(kwargs)
        connection = FakeConnection(database)
        connections.append(connection)
        return connection

    monkeypatch.setitem(sys.modules, "dmPython", SimpleNamespace(connect=connect))

    def build_from_application_config():
        saver = DMDBSaver.from_conn_params(
            host=dm_config.host,
            port=int(dm_config.port),
            user=dm_config.username,
            password=dm_config.password,
            schema=dm_config.database,
        )
        saver.setup()
        return _build_graph(saver), saver

    config = {"configurable": {"thread_id": "structured-config"}}
    graph_1, saver_1 = build_from_application_config()
    events = list(
        graph_1.stream(
            {"question": "continue?", "answer": ""},
            config,
            stream_mode="updates",
        )
    )
    assert events[-1]["__interrupt__"]
    saver_1.close()

    graph_2, saver_2 = build_from_application_config()
    result = graph_2.invoke(Command(resume="approved"), config)
    saver_2.close()

    assert result["answer"] == "approved"
    assert connect_calls
    assert all(call["password"] == "p@ss:/word" for call in connect_calls)
    assert len({id(connection) for connection in connections}) == len(connections)
    assert all(connection.closed for connection in connections)
