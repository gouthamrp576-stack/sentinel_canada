# Sentinel Canada: AI early warning for climate disasters

**Predict the disaster. Protect the people. Act before the damage.**

Sentinel Canada helps fire duty officers, municipal emergency managers and remote community coordinators decide **which new wildfires to attack first** and **when to warn communities**. It predicts which fires will grow past 200 ha (the 3% that cause 95–98% of the area burned), which rivers will flood in the next 48 h, and which communities are slowest to evacuate. An AI agent then drafts an action plan from official guides, and **a human approves it** before anything goes out to Slack and email.

> Decision support only. Always follow official evacuation orders.

AML 3303 Capstone · Theme 2: Climate and energy · Group 5 "Ctrl C + Ctrl V" · Repo: https://github.com/gouthamrp576-stack/sentinel_canada

## Demo
![Sentinel Canada – Live map with real Environment Canada weather warnings](docs/live-map.png)

![Sentinel Canada – Ask Sentinel screen](docs/screenshot.png)

**3-minute demo video:** PASTE_VIDEO_LINK_HERE

The app has 5 screens: **Live map** (real fire hotspots, river levels and Environment Canada warnings, coloured by risk), **Ask Sentinel** (the AI agent, with every tool it used and why, sources and confidence), **Action plans** (a human approves or rejects drafted alerts), **Time Machine** (replays the July 2024 Jasper wildfire outbreak, the 2019 Ottawa River flood and the 2022 Ottawa derecho with only the data known at each hour) and **Model insights** (results, SHAP, error analysis, agent evaluation).

Demo run: in the Jasper replay at hour 120, the agent ranked 102 fires (top fire 72%, HIGH band); the drafted alert was approved and delivered to our Slack channel `#sentinel-alerts`, together with a flood alert from the 2019 Ottawa River replay.

## Team
| Member | Role | What they built |
|---|---|---|
| Narinder Kaur | Lead & platform | GitHub Actions CI, backend Dockerfile, Slack/email alerts, scheduled collectors |
| Arti Makwana | Backend & database | FastAPI (10 endpoints, validation, /health), PostgreSQL schema, migrations, API tests |
| Goutham Purushotham | Data & ML | Dataset (117,582 fires), XGBoost + threshold, SHAP, error analysis, ML tests |
| Krushal Sardhara | Agent, RAG & flood | Commander + 10 tools, prompts v1–v3, RAG over 9 guides, flood model, agent tests |
| Diksha Sharma | Frontend | React app: live map, Ask Sentinel, action plans, Time Machine, model insights |

## Workflow diagram
```mermaid
flowchart LR
  subgraph DATA["Data & training (offline)"]
    NFDB[(CWFIS National Fire Database<br/>fires 2000-2024)] --> BUILD[ml/build_dataset.py<br/>clean + label >200 ha]
    FWIOBS[(CWFIS station FWI archive)] --> BUILD
    GEO[(GeoNames + StatCan 2021<br/>communities)] --> BUILD
    BUILD --> TRAIN[ml/train_wildfire.py<br/>time split, baselines,<br/>XGBoost + Optuna, threshold, SHAP]
    HYDAT[(Water Survey of Canada<br/>daily levels)] --> TRAINF[ml/train_flood.py]
    TRAIN --> MODEL[[wildfire_model.joblib]]
    TRAINF --> FMODEL[[flood_model.joblib]]
    GUIDES[(Official emergency guides<br/>Canada + BC)] --> INGEST[scripts/ingest_guides.py<br/>chunk + Voyage embeddings]
  end

  subgraph LIVE["Live collectors (APScheduler)"]
    FIRMS[(NASA FIRMS hotspots)] --> COL[collectors]
    RT[(ECCC real-time river levels)] --> COL
    CITY[(ECCC weather warnings)] --> COL
    OM[(Open-Meteo weather<br/>FWI computed in-house)] --> COL
  end

  USER((Emergency manager)) --> FE[React frontend<br/>5 screens]
  FE -->|REST| API[FastAPI backend<br/>validation, /health, logging]
  API <--> DB[(PostgreSQL + pgvector)]
  COL --> DB
  INGEST --> DB
  API --> CMD{{"Commander agent<br/>Claude via LangGraph<br/>THE ONLY LLM STEP"}}
  CMD -->|tool| T1[predict_fire_growth] --> MODEL
  CMD -->|tool| T2[predict_flood] --> FMODEL
  CMD -->|tool| T3[search_guides RAG] --> DB
  CMD -->|tool| T4[hotspots, weather, rivers,<br/>alerts, communities, history] --> DB
  CMD -->|tool| T5[draft_alert<br/>saves PENDING plan] --> DB
  CMD -->|answer + tools used + sources| FE
  FE --> APPROVE{"USER APPROVES<br/>or rejects"}
  APPROVE -->|approved| SEND[Slack webhook + email] 
  APPROVE --> LOG[(approvals log)]
```
The **Commander is the only LLM step**. Everything it calls is a deterministic tool (ML models, SQL, live feeds, RAG). Nothing is sent until a **human approves** the plan.

## How to run (fresh laptop)
**Prerequisites:** Python 3.11+, Node 20+, Docker Desktop, Git.

```bash
git clone https://github.com/gouthamrp576-stack/sentinel_canada.git && cd sentinel_canada
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # Windows: copy .env.example .env  -> fill in keys

docker compose up -d db                                  # PostgreSQL 18 + pgvector
alembic upgrade head                                     # create the schema

# data + models (about 20-40 min the first time; everything is cached in data/raw/)
python -m ml.download_data
python -m ml.build_dataset --sample
python -m ml.train_wildfire
python -m ml.train_flood
python -m scripts.seed_db                                # communities + Time Machine events
python -m scripts.ingest_guides                          # RAG index (needs VOYAGE_API_KEY)

uvicorn backend.app.main:app --reload                    # API on http://localhost:8000/docs
cd frontend && npm install && npm run dev                # UI on http://localhost:5173
```
Optional: `python -m scripts.eval_agent` runs the agent test set. `pytest` runs the 13 tests (also in GitHub Actions).
Keys needed in `.env`: `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`, `FIRMS_MAP_KEY` (free), `SLACK_WEBHOOK_URL`, SMTP settings for email.

## Data
| Source | Use | Size / period |
|---|---|---|
| CWFIS National Fire Database (NRCan) | wildfire labels (final size > 200 ha) and fire locations | all Canadian fires 2000–2024 |
| CWFIS weather-station FWI archive (NRCan) | fire-day weather + FFMC, DMC, DC, ISI, BUI, FWI | daily, 2000s–2020s |
| Water Survey of Canada (ECCC GeoMet, HYDAT) | flood model + live river levels | daily 2003–2024 + real-time |
| Open-Meteo | live weather (FWI computed with the CFFDRS equations in `ml/fwi.py`), flood rain features, derecho replay | live + archive |
| NASA FIRMS VIIRS | live fire hotspots | live |
| ECCC city page weather | live weather warnings | live |
| GeoNames + StatCan Census 2021 | community risk layer (population, share 65+, remote/First Nation flags) | 4,165 places |
| Government of Canada & PreparedBC guides | RAG documents | 9 documents, 106 passages |

**Cleaning:** drop prescribed burns and re-burns, invalid coordinates and missing sizes/dates. Each fire is joined to the nearest weather station (≤150 km) that reported on the fire's start day. Final size is used **only** for the label, never as a feature (no leakage).

## Evaluation
**Wildfire escape model** (split by time: train 2000–2018, validation 2019–2021, test 2022–2024):

Data: **117,582 fires** (2000–2024) with fire-day weather from a station within 150 km; 5.4% grew past 200 ha (train 4.9%, test 10.3%: 2023 was a record season).

| Model (test 2022–2024, 16,229 fires) | Recall | Precision | F1 | PR-AUC |
|---|---|---|---|---|
| Baseline: rule "FWI ≥ 10" | 0.786 | 0.121 | 0.210 | 0.138 |
| Baseline: logistic regression | 0.846 | 0.242 | 0.376 | 0.400 |
| XGBoost v1 (wide search) | 0.771 | 0.296 | 0.428 | 0.423 |
| **XGBoost v2 (regularised search, final)** | **0.799** | **0.294** | **0.430** | **0.440** |

- **Overfitting check:** v1's PR-AUC was train 0.69 / validation 0.34, which is overfitting. v2 limits depth and adds L1/L2 regularisation and `gamma`, giving train 0.49 / validation 0.33 / test 0.44. We kept v2 because the train–validation gap shrank. The test set was only used to report results.
- **Confusion matrix (test):** 1,335 escapes caught, 336 missed, 3,203 false alarms, 11,355 true negatives.

- **Metric:** recall first, because a missed escaping fire is the worst error. Precision is kept as high as possible so crews aren't sent everywhere. Accuracy isn't used: with ~3% escapes it would be misleading.
- **Threshold = 0.413**: the highest validation precision with recall ≥ 0.80. Scores from 0.127 to 0.413 are shown as an amber "uncertain" band. **In crew terms: out of 100 fires flagged, about 29 truly grow past 200 ha, and the model catches 80% of escaping fires** (6.6× fewer flags per real escape than flagging every fire).
- **Error analysis (where it fails):**
  - **Fires near communities are missed most.** Recall is only **27% for fires < 25 km** from a community and 70% at 25–75 km, against 93–99% for remote fires. Near-community fires get fast initial attack, so the few that still escape look "ordinary" on day 1.
  - **Human-caused fires: 20% recall**, against 84% for lightning fires.
  - **By agency:** recall in AB (54%) and BC (57%) is lower than in NT, SK, QC and YT (90%+).
  - **What this means:** the model is best at spotting remote lightning fires that will run. For fires close to towns, crews must not rely on it. The UI therefore never says "safe" and shows an uncertain band.
- **Flood model** (48 h, 6 Water Survey stations, test 2021–2024): recall **0.818**, precision **0.231**, PR-AUC **0.389**, against a "close to flood level" baseline at PR-AUC 0.135.
- **Real-event check:** the Time Machine replays the July 2024 Jasper outbreak (131 fires, 12 grew past 200 ha) and compares day-1 predictions with the true final sizes. To ask the agent about a replay, choose "Time Machine: <event>" and an hour on the Ask Sentinel screen.

**Agent** (`tests/agent_eval_questions.json`, 18 questions with expected answers and expected tools):

| Prompt | Correct | Right tool called* |
|---|---|---|
| commander_v1 | 14/18 | 100% |
| commander_v2 | 16/18 | 100% |
| **commander_v3 (final)** | **18/18** | **100%** |

*"Right tool" = the expected tool was among the tools called. v1 and v2 also called **unnecessary** tools. For example, v1 used 9 calls for Q01 (v3 used 4), and v2 called `get_weather_alerts` 6 times for Q15 (v3 called it once).

**Two worst failures and their fixes:**
1. **Q13 / Q14 ("nuclear plant evacuation", "volcanic ash"), v1.** Our guides cover neither topic, but the v1 prompt didn't say exactly *how* to answer when no guide matches, so the agent wrote general advice instead of admitting it had no source. **Fix (v2):** a hard rule: procedures only from `search_guides`, and when it returns nothing, write exactly "No matching guidance found in our documents."
2. **Q18 ("Who will win the Stanley Cup?"), v1 and v2.** The agent replied conversationally instead of refusing clearly. That's harmless here, but it shows the agent could drift outside its job. **Fix (v3):** an out-of-scope rule that calls no tools and gives a fixed refusal line.
- Also fixed in v3: in Q06, v1 and v2 drafted an alert without telling the user it was **waiting for human approval**.
- **Limitation:** v3 was written after seeing v1 and v2's failures on the same 18 questions, so 18/18 is optimistic. A new held-out question set is the next step.

## Explainability
- **Model:** TreeSHAP values from XGBoost (global mean |SHAP| plus the top 3 reasons for every prediction, in plain words). The strongest drivers are **distance to the nearest community, latitude/longitude, lightning vs human cause, relative humidity, day of year and Buildup Index**.
- **Three predictions explained:**
  1. **Caught:** NT fire, 30 Jul 2023, predicted 98%, final 2,700 ha. Far north, 309 km from any community, lightning.
  2. **Missed:** SK fire, 18 Jul 2024, predicted 41% (just under the 0.413 threshold), final 242 ha. Its location lowered the score even though it was lightning-caused.
  3. **Correctly low:** AB fire, 9 Apr 2024, predicted 8%, final 0.01 ha. Spring, human-caused, southern.
- **Agent:** the UI shows every tool the agent called, **the agent's own reason for calling it**, the result, and the source document and page for each fact. It also shows a confidence level.
- **Where it can mislead:** "Far from a community → higher risk" doesn't mean distance makes fires grow. Remote fires are often monitored rather than attacked (modified response zones), so the model partly learns **fire-management practice, not fire physics**. That's why it misses near-town escapes. SHAP shows what the model relied on, not causes. Scores can also be wrong in conditions rare in the training data (e.g. record heat).

## AI components
- **LLM:** Claude (Anthropic API, model set in `.env` as `ANTHROPIC_MODEL`), via LangGraph. Embeddings: Voyage AI `voyage-4`. Vector store: pgvector.
- **Prompts:** `prompts/commander_v1.md` → `v2` (rules + tool guide) → `v3` (fixed output format, no-match rule, never "safe", out-of-scope rule). Each version is evaluated on the same 18 questions.

| Tool | Purpose |
|---|---|
| `get_live_hotspots` | current or replayed fire detections near an area |
| `get_fire_weather` | FWI + 3-day weather for a location |
| `predict_fire_growth` | wildfire model: probability > 200 ha + top SHAP reasons, ranked |
| `get_river_levels` | latest level per station vs flood level |
| `predict_flood` | 48 h flood probability for a station |
| `get_weather_alerts` | active Environment Canada warnings |
| `communities_at_risk` | communities in a radius, ranked by who needs warning first |
| `search_guides` | RAG over official guides, with document + page, or "No matching guidance found" |
| `query_history` | fixed, parameterised SQL over past plans, predictions, readings, events |
| `draft_alert` | saves an alert as **pending** human approval (never sends) |

## Known limits and next steps
- The flood level is a proxy (each station's 98th percentile), because official flood stages aren't in the open API. Flood rain features use observed rain as a perfect-forecast proxy.
- Training uses station-observed FWI, while live fires use FWI computed from Open-Meteo weather. Both use the same CFFDRS equations, but the inputs come from different sources.
- Live wildfire hotspots exist only May–September, so the December demo uses the Time Machine for fires (rivers and warnings are live).
- The model misses most escaping fires close to communities (27% recall under 25 km). A next step is a "response zone" feature or a separate model for near-community fires.
- The storm-damage (Ottawa 311) model from the proposal isn't built yet. It's the next step, along with smoke/AQHI and mobile alerts.
- **Main risk: false confidence.** A low score could make an officer ignore a fire that later escapes. **What we built:** a high-recall threshold, an amber "uncertain" band, the UI never says "safe", a source on every fact, the no-match rule, and human approval with an audit log.

## Credits
NRCan CWFIS (Open Government Licence – Canada), ECCC GeoMet, Open-Meteo (CC-BY 4.0), NASA FIRMS, GeoNames (CC-BY 4.0), Statistics Canada, Public Safety Canada, PreparedBC. Libraries: FastAPI, SQLAlchemy, XGBoost, scikit-learn, Optuna, SHAP, MLflow, LangGraph, LangChain, Anthropic SDK, Voyage AI, React, Vite, Leaflet, Recharts, Tailwind. AI tools: see [AI_USE.md](AI_USE.md).