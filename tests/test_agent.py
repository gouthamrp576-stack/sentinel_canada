"""Agent: RAG no-match rule, draft_alert never sends, tool trace records which tool and why."""
from langchain_core.messages import AIMessage

from backend.app.agent import commander
from backend.app.agent.tools import AgentContext, build_tools
from backend.app.models import Community, GuideChunk, Plan
from backend.app.services import rag


def test_rag_no_match_returns_nothing_below_threshold(db):
    db.add(GuideChunk(document="Flood guide", page=3, url=None, text="Move valuables upstairs.", embedding=[1.0, 0.0, 0.0]))
    db.commit()
    assert rag.search(db, "x", query_vec=[0.0, 1.0, 0.0]) == []  # orthogonal -> no match
    hits = rag.search(db, "x", query_vec=[0.9, 0.1, 0.0])
    assert hits and hits[0]["document"] == "Flood guide" and hits[0]["page"] == 3


def test_draft_alert_is_saved_as_pending_not_sent(db):
    ctx = AgentContext(db=db)
    tool = {t.name: t for t in build_tools(ctx)}["draft_alert"]
    tool.invoke({"reason": "User asked for an alert", "hazard": "fire", "summary": "Fire 7 is high risk near Town A.",
                 "alert_text": "Residents of Town A: prepare to leave. Follow official orders."})
    plan = db.get(Plan, ctx.plan_id)
    assert plan.status == "pending"
    assert ctx.trace[-1]["tool"] == "draft_alert" and ctx.trace[-1]["why"] == "User asked for an alert"


class FakeLLM:
    """Stands in for Claude: first asks for a tool, then answers. Lets us test the graph offline."""

    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[{"id": "t1", "name": "communities_at_risk", "args": {
                "reason": "Check who lives near the fire", "lat": 52.9, "lon": -118.1, "radius_km": 30}}])
        return AIMessage(content="**Situation** ...\n**Confidence:** low - test data only")


def test_agent_records_tool_and_reason(db):
    db.add(Community(name="Jasper", province="AB", lat=52.88, lon=-118.08, population=4700, seniors_share=0.148,
                     remote_access=False, first_nation=False))
    db.commit()
    out = commander.ask(db, "Is anyone near the fire in danger?", llm=FakeLLM())
    assert out["tools_used"][0]["tool"] == "communities_at_risk"
    assert out["tools_used"][0]["why"] == "Check who lives near the fire"
    assert out["confidence"] == "low"
    assert any("StatCan" in s["document"] for s in out["sources"])
