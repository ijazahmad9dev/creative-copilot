"""The LangGraph agent: START -> agent -> (tools -> agent)* -> END.

* `agent` node: LLM with both tools bound; decides per turn whether to query ads, search uploads, both, or neither.
* `tools` node: executes the tool calls (errors are returned to the model rather than crashing the turn).
* Conversation state is checkpointed to SQLite (thread_id = conversation id), so it survives restarts.
"""
from __future__ import annotations

import sqlite3

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ..config import cfg
from ..llm import get_chat_model
from .prompts import build_system_prompt
from .tools import TOOLS


def text_of(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(b if isinstance(b, str) else b.get("text", "") for b in c if isinstance(b, (str, dict)) and
                   (isinstance(b, str) or b.get("type") == "text"))


def repair_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """If a previous turn crashed between an AI tool call and its result, the stored history has a dangling
    tool call, which providers reject. Insert a synthetic error result so the conversation can continue."""
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    out: list[BaseMessage] = []
    for m in messages:
        out.append(m)
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call["id"] not in answered:
                    out.append(ToolMessage(content="Tool call was interrupted and returned no result.",
                                           tool_call_id=call["id"], name=call["name"]))
    return out


def prepare_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Bound the prompt: keep the last N messages, always starting on a human turn (never an orphan tool result)."""
    return trim_messages(repair_history(messages), max_tokens=cfg().max_history_messages, token_counter=len,
                         strategy="last", start_on="human", include_system=False, allow_partial=False)


def build_graph(checkpointer, model=None):
    llm = (model or get_chat_model()).bind_tools(TOOLS)

    def agent(state: MessagesState, config: RunnableConfig):
        prompt = [SystemMessage(build_system_prompt())] + prepare_messages(state["messages"])
        return {"messages": [llm.invoke(prompt, config)]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer)


def make_checkpointer() -> SqliteSaver:
    cfg().data_dir.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(cfg().checkpoint_path, check_same_thread=False))
