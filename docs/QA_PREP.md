# Demo Q&A prep: every member reads this

Any member can be asked about any part. Short, honest answers win.

## Problem and data
**Why 200 ha?** It's the CCFM/SCICS line: about 97% of Canadian fires are contained under 200 ha, and the other 3% cause 95–98% of the area burned. Knowing early which fires become the 3% is what helps crews.
**Where does the data come from?** The NRCan National Fire Database (every reported fire, with final size) and NRCan's weather-station FWI archive, joined by nearest station on the fire's start day. Everything is public, with no personal data.
**What's FWI?** The Canadian Fire Weather Index System. It turns noon temperature, humidity, wind and rain into fuel-moisture codes (FFMC, DMC, DC) and fire-behaviour indices (ISI, BUI, FWI). We wrote the equations ourselves (`ml/fwi.py`) and tested them against the official worked example.

## Model
**Why split by time and not randomly?** A random split mixes the same fire seasons into train and test, so the model "sees the future". Training on 2000–2018 and testing on 2022–2024 is like real deployment.
**How do you avoid leakage?** Only day-1 information goes in as features. Final size, out date and attack date are never features. The final size is used only to make the label. A unit test checks this.
**Why not accuracy?** Only ~3% of fires escape, so "never escapes" would be 97% accurate and useless. We use recall (catching escapes), precision (not flooding crews with false alarms), F1 and PR-AUC.
**How did you pick the threshold?** On the validation years only: the highest precision with recall ≥ 0.80. Then we evaluated once on the test years. In crew terms: "out of 100 flagged fires, about N truly escape."
**What's the baseline?** A simple rule, "FWI ≥ X means escape" (X chosen the same way), plus logistic regression. XGBoost has to beat both.
**Class imbalance?** `scale_pos_weight` (class weights) in XGBoost, and judging by PR curves rather than accuracy.
**Overfitting?** Optuna tunes on validation only. We compare train vs validation vs test PR-AUC on the insights screen.
**Where does it fail?** See error analysis: recall by cause, distance and agency. Remote lightning fires far from stations are harder because the weather is measured far away.

## Explainability
**What's SHAP?** For each prediction, it splits the model's output into a contribution per feature. We show the top 3 in plain words. XGBoost computes exact TreeSHAP values (`pred_contribs=True`).
**Can it mislead?** Yes. It shows what the model relied on, not what causes fires. And it can be wrong in conditions that are rare in training (record heat).

## Agent, RAG, prompts
**What's the LLM's job?** Only the Commander uses an LLM (Claude via LangGraph). It decides which tools to call, then writes the answer in a fixed format. All numbers come from tools.
**How does it choose tools?** Claude's native tool calling. Each tool has a description and a schema. The v3 prompt has a "which tool for which question" table, and every call must include a `reason`, which the UI shows.
**What's in RAG?** 10 official Government of Canada and PreparedBC guides. They're split into ~1,100-character chunks, embedded with Voyage AI and searched with pgvector cosine similarity. Each passage keeps its document and page.
**No-match rule?** If no chunk scores above the similarity threshold (0.45), the tool returns nothing and the agent must say "No matching guidance found in our documents." Two test questions check this.
**Why 3 prompt versions?** v1 was vague and invented steps. v2 added rules and a tool guide. v3 added the fixed format, the never-"safe" rule and the out-of-scope rule. Each was scored on the same 18 questions.
**Could the agent send an alert by itself?** No. `draft_alert` only saves a plan as *pending*. Sending happens in `POST /plans/{id}/approve` after a human clicks Approve, and every decision is logged.
**Could the agent run harmful SQL?** No. `query_history` only runs fixed, parameterised queries, never SQL written by the LLM.

## Engineering
**How does it run?** Docker for PostgreSQL + pgvector, FastAPI with Uvicorn, React with Vite. All the steps are in the README.
**Tests?** 13 pytest tests run in GitHub Actions on every PR: FWI equations, leakage, threshold rule, validation errors, predictions, approval flow, replay, RAG no-match, agent trace. The agent test uses a fake LLM, so CI needs no API key.
**Secrets?** Only in `.env`, which is git-ignored. `.env.example` holds fake values, and CI fails if `.env` or a key pattern is committed.
**Live data in December?** River levels and weather warnings are live. Wildfire hotspots only exist May–September, so the Time Machine replays a real outbreak using only the data available at each hour.

## Responsible AI
**Main harm?** False confidence: a low score could make someone ignore a fire. **Fixes:** a high-recall threshold, an amber "uncertain" band, the UI never says "safe", a source on every fact, human approval, and a "decision support only" label.
**Fairness?** Remote and First Nations communities have less data. The community layer ranks them *higher* (slower to evacuate), and error analysis checks recall by distance.
