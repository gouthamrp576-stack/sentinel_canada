# AI use log

The course allows AI coding tools. Every team member reviewed, ran and can explain the code below.

| Tool | Used for | How we checked it |
|---|---|---|
| Claude (claude.ai) | Planning the build, scaffolding the FastAPI routes, SQLAlchemy models, LangGraph loop, React screens, README drafts | Ran every script, read every file in review, added tests |
| Claude (in the product) | The Commander agent's LLM at runtime | 18-question evaluation set, tool-choice accuracy, prompt versions v1–v3 |
| Voyage AI | Embeddings for the RAG index | Checked retrieved passages by hand for 10 questions |
| _add others (Copilot, Cursor, ChatGPT...)_ | | |

## A case where the AI was wrong and how we caught it
**What happened:** the first plan was to compute the Fire Weather Index for 25 years of training fires from Open-Meteo weather. The AI-written plan didn't account for Open-Meteo's free-tier limits: a 200-day request counts as about 14 calls. Our estimate showed the job would need more than 40,000 calls (over 4 days of the free quota).

**How we caught it:** we estimated the request count before running anything, and checked the CWFIS data catalogue.

**Fix:** we switched training to NRCan's official station FWI archive. We kept our own FWI code (`ml/fwi.py`) for live fires and verified it against the published Van Wagner example (FFMC 87.7, DMC 8.5, DC 19.0, ISI 10.9, BUI 8.5, FWI 10.1). That check is a unit test (`tests/test_ml.py`).

## Other cases we caught
- **Wrong data source:** the first fire download used NRCan's WFS map service, which only returns **large** fires. The dataset showed a 99% escape rate instead of the real ~5%. We caught it from that number and switched to the full NFDB text file (168,712 fires since 2000).
- **Text-chunking bug:** the AI-written RAG chunker produced 2,166 chunks for a 20-page PDF, because the last piece of every page was repeated hundreds of times. We caught it from the chunk count, fixed the loop, and added a check.
- **Outdated API setting:** the agent code passed `temperature=0`, which the current Claude model rejects ("temperature is deprecated for this model"). We read the full error and removed the setting.
- **Wrong vector query:** the pgvector similarity query used an ORM method that wasn't available on our custom column type, so every guide search failed. The agent correctly refused to answer without sources, which made the bug visible. We rewrote it as plain SQL with the `<=>` operator.
