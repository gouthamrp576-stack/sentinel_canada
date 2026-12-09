# Team Git workflow

Repo: https://github.com/Krushal16/sentinel-canada (owner: Krushal)

Every member commits **their own package** from **their own laptop and GitHub account**,
on their own branch, and opens a pull request that another member reviews.

| Package | Member | Role | Branch | Reviewer |
|---|---|---|---|---|
| 0 | Krushal | Repo owner: project skeleton on `main` | `main` | – |
| 1 | Narinder | Lead & platform: CI, Docker, Slack/email alerts, scheduler | `feat/ci-alerts-scheduler` | Arti |
| 2 | Arti | Backend & database: FastAPI, schema, validation, API tests | `feat/api-schema` | Narinder |
| 3 | Goutham | Data & ML: dataset, wildfire model, threshold, SHAP | `feat/wildfire-model` | Krushal |
| 4 | Krushal | Agent, RAG & flood: prompts v1-v3, tools, RAG, flood model, agent eval | `feat/agent-rag` | Goutham |
| 5 | Diksha | Frontend: React app, 5 screens | `feat/frontend` | Narinder |

**Merge order:** 0 → 2 → 3 → 4 → 1 → 5. GitHub Actions (CI) turns green after all parts are merged.

## One-time setup (everyone)
```bash
git config --global user.name "Your Name"
git config --global user.email "the-email-on-your-github-account"
```
Accept the collaborator invite from Krushal (GitHub email / notifications).

## Package 0 – Krushal (first, on main)
```bash
git clone https://github.com/Krushal16/sentinel-canada.git
cd sentinel-canada
# unzip pkg0_krushal_main.zip into this folder (keep the folders)
git add .
git commit -m "Project skeleton: README, Docker, requirements, docs"
git push origin main
```

## Packages 1-5 – each member
```bash
git clone https://github.com/Krushal16/sentinel-canada.git
cd sentinel-canada
git checkout -b <your-branch>
# unzip YOUR package into this folder (keep the folders)
git add .
git commit -m "<what you added>"
git push -u origin <your-branch>
```
Then on GitHub: **Compare & pull request** → write in your own words what it does → add your reviewer.
The reviewer leaves at least one comment, approves, and clicks **Merge**.

**Package 4 only (prompt history):** commit the three prompt versions separately, before the rest:
```bash
git add prompts/commander_v1.md && git commit -m "Prompt v1: basic commander"
git add prompts/commander_v2.md && git commit -m "Prompt v2: rules, tool guide, no-match rule"
git add prompts/commander_v3.md && git commit -m "Prompt v3: fixed format, never 'safe', out-of-scope rule"
git add . && git commit -m "Agent tools, RAG, flood model, agent evaluation"
```

## Rules
- Never commit `.env` (it is in `.gitignore`; CI fails if a key is committed).
- Before the demo, read `docs/QA_PREP.md` and be able to explain every file in your package.
