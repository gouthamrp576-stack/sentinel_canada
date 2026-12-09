"""Agent evaluation: run the fixed question set against each prompt version.

    python -m scripts.eval_agent                      # all prompt versions (v1, v2, v3)
    python -m scripts.eval_agent --versions commander_v3.md

For each question we check:
- tool choice: did the agent call the expected tool(s)? (no tools expected = none called)
- answer: does it contain the expected text (e.g. a %, or "No matching guidance found")?
  For guide questions it must also cite at least one guide source.
Results -> ml/models/agent_eval.json (shown on the Model insights screen).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from backend.app.agent import commander  # noqa: E402
from backend.app.db import SessionLocal  # noqa: E402
from backend.app.models import Event  # noqa: E402

QUESTIONS = ROOT / "tests" / "agent_eval_questions.json"
OUT = ROOT / "ml" / "models" / "agent_eval.json"


def grade(q: dict, res: dict) -> dict:
    called = [t["tool"] for t in res["tools_used"]]
    exp = q["expected_tools"]
    tool_ok = (not called) if not exp else any(t in called for t in exp)
    ans = res["answer"].lower()
    text_ok = any(s.lower() in ans for s in q["expect_any"]) if q["expect_any"] else True
    text_ok = text_ok and all(s.lower() in ans for s in q.get("expect_all", []))
    if q.get("expect_source"):
        text_ok = text_ok and any(s.get("page") for s in res["sources"])
    return {"tool_ok": tool_ok, "answer_ok": text_ok, "correct": tool_ok and text_ok, "called": called}


def run(version: str, questions: list[dict], events: dict) -> dict:
    db = SessionLocal()
    rows = []
    try:
        for q in questions:
            ev = events.get(q["replay"]) if q.get("replay") else None
            as_of = None
            if ev:
                from datetime import timedelta

                as_of = ev.start + timedelta(hours=q.get("replay_hour", 0))
            try:
                res = commander.ask(db, q["question"], as_of=as_of, event_id=ev.id if ev else None, prompt_name=version)
                g = grade(q, res)
                rows.append({"id": q["id"], "question": q["question"], **g, "expected_tools": q["expected_tools"],
                             "answer": res["answer"][:600], "latency_ms": res["latency_ms"]})
            except Exception as e:
                rows.append({"id": q["id"], "question": q["question"], "tool_ok": False, "answer_ok": False,
                             "correct": False, "called": [], "error": str(e)[:300]})
            mark = "PASS" if rows[-1]["correct"] else "FAIL"
            print(f"  [{version}] {q['id']} {mark} tools={rows[-1]['called']}")
    finally:
        db.close()
    n = len(rows)
    return {"total": n, "correct": sum(r["correct"] for r in rows),
            "tool_accuracy": round(sum(r["tool_ok"] for r in rows) / n, 3), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="*", default=["commander_v1.md", "commander_v2.md", "commander_v3.md"])
    args = ap.parse_args()
    questions = json.loads(QUESTIONS.read_text())
    db = SessionLocal()
    events = {e.hazard: e for e in db.scalars(select(Event))}
    db.close()
    by_version = {}
    for v in args.versions:
        print(f"Evaluating {v} on {len(questions)} questions...")
        by_version[v.removesuffix(".md")] = run(v, questions, events)
    final_key = list(by_version)[-1]
    final = by_version[final_key]
    failures = [r for r in final["rows"] if not r["correct"]]
    out = {"prompt_version": final_key, "total": final["total"], "correct": final["correct"],
           "tool_accuracy": final["tool_accuracy"],
           "by_version": {k: {"total": v["total"], "correct": v["correct"], "tool_accuracy": v["tool_accuracy"]}
                          for k, v in by_version.items()},
           "failures": failures, "rows": final["rows"]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, default=str))
    print("\n=== Agent evaluation ===")
    for k, v in by_version.items():
        print(f"{k}: {v['correct']}/{v['total']} correct, tool accuracy {v['tool_accuracy']:.0%}")
    print(f"Failures for {final_key}: {[f['id'] for f in failures]}")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
