"""The Commander: the ONLY LLM step in Sentinel. A small LangGraph loop:

    START -> commander (Claude decides: answer, or call tools) -> tools -> commander -> ... -> END

Every tool call is recorded with the agent's own reason, and returned to the UI.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import AgentLog
from .tools import AgentContext, build_tools

log = logging.getLogger(__name__)
MAX_STEPS = 10


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def load_prompt(name: str | None = None) -> tuple[str, str]:
    s = get_settings()
    name = name or s.commander_prompt
    return (s.prompts_dir / name).read_text(encoding="utf-8"), name.removesuffix(".md")


def make_llm():
    from langchain_anthropic import ChatAnthropic

    s = get_settings()
    if not s.anthropic_api_key or s.anthropic_api_key.startswith("sk-ant-your"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set in .env")
    return ChatAnthropic(model=s.anthropic_model, api_key=s.anthropic_api_key, max_tokens=2500)  # newer Claude models do not accept `temperature`


def build_graph(ctx: AgentContext, system_prompt: str, llm=None):
    tools = build_tools(ctx)
    by_name = {t.name: t for t in tools}
    llm = (llm or make_llm()).bind_tools(tools)

    def commander(state: State):
        return {"messages": [llm.invoke([SystemMessage(system_prompt), *state["messages"]])]}

    def run_tools(state: State):
        last: AIMessage = state["messages"][-1]
        out = []
        for call in last.tool_calls:
            tool = by_name.get(call["name"])
            try:
                content = tool.invoke(call["args"]) if tool else f"Unknown tool {call['name']}"
            except Exception as e:  # validation or runtime error: tell the model, keep going
                log.warning("Tool %s failed: %s", call["name"], e)
                ctx.trace.append({"tool": call["name"], "why": call["args"].get("reason", ""),
                                  "args": call["args"], "result_summary": f"error: {e.__class__.__name__}"})
                content = f"Tool error: {e}"
            out.append(ToolMessage(content=content, tool_call_id=call["id"]))
        return {"messages": out}

    def route(state: State):
        last = state["messages"][-1]
        return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

    g = StateGraph(State)
    g.add_node("commander", commander)
    g.add_node("tools", run_tools)
    g.add_edge(START, "commander")
    g.add_conditional_edges("commander", route, {"tools": "tools", END: END})
    g.add_edge("tools", "commander")
    return g.compile()


def _text(msg: AIMessage) -> str:
    if isinstance(msg.content, str):
        return msg.content
    return "\n".join(b.get("text", "") for b in msg.content if isinstance(b, dict) and b.get("type") == "text")


def parse_confidence(answer: str) -> str:
    m = re.search(r"confidence\W{0,4}(high|medium|low)", answer, re.IGNORECASE)
    return m.group(1).lower() if m else "medium"


def ask(db: Session, question: str, as_of=None, event_id=None, prompt_name: str | None = None, llm=None) -> dict:
    t0 = time.perf_counter()
    system_prompt, version = load_prompt(prompt_name)
    ctx = AgentContext(db=db, as_of=as_of, event_id=event_id)
    if as_of:
        question = f"[Time Machine: answer as of {as_of.isoformat()} using only data available then]\n{question}"
    graph = build_graph(ctx, system_prompt, llm)
    final = graph.invoke({"messages": [HumanMessage(question)]}, {"recursion_limit": 2 * MAX_STEPS + 1})
    answer = _text(final["messages"][-1]).strip() or "No answer produced."
    latency = int((time.perf_counter() - t0) * 1000)

    seen, sources = set(), []
    for s in ctx.sources:  # de-duplicate sources, keep order
        key = (s["document"], s.get("page"))
        if key not in seen:
            seen.add(key)
            sources.append(s)
    db.add(AgentLog(question=question, tools_called=ctx.trace, answer=answer, latency_ms=latency, prompt_version=version))
    db.commit()
    return {"answer": answer, "tools_used": ctx.trace, "sources": sources, "confidence": parse_confidence(answer),
            "plan_id": ctx.plan_id, "prompt_version": version, "latency_ms": latency}
