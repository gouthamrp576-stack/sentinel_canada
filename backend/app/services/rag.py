"""RAG over official emergency guides: Voyage AI embeddings + pgvector cosine search.

No-match rule: if the best chunk is below RAG_MIN_SIMILARITY, we return no chunks and
the agent must answer "No matching guidance found in our documents".
"""
from __future__ import annotations

import logging
import math

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import GuideChunk

log = logging.getLogger(__name__)
NO_MATCH = "No matching guidance found in our documents."


def embed(texts: list[str], input_type: str = "document") -> list[list[float]]:
    s = get_settings()
    if not s.voyage_api_key or s.voyage_api_key.startswith("pa-your"):
        raise RuntimeError("VOYAGE_API_KEY is not set in .env")
    import time

    import voyageai

    client = voyageai.Client(api_key=s.voyage_api_key, max_retries=0)
    out: list[list[float]] = []
    batch = 12  # ~12 chunks x ~300 tokens stays under the free tier's 10K tokens/minute
    for i in range(0, len(texts), batch):
        for attempt in range(8):
            try:
                res = client.embed(texts[i : i + batch], model=s.voyage_model, input_type=input_type)
                break
            except voyageai.error.RateLimitError:
                wait = 25
                log.warning("Voyage rate limit - waiting %ss (free tier: 3 requests / 10K tokens per minute)", wait)
                print(f"  Voyage rate limit - waiting {wait}s...")
                time.sleep(wait)
        else:
            raise RuntimeError("Voyage rate limit: still blocked after several retries")
        out.extend(res.embeddings)
        if len(texts) > batch and i + batch < len(texts):
            print(f"  embedded {i + batch}/{len(texts)}")
            time.sleep(21)  # free tier: max 3 requests per minute
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def search(db: Session, query: str, k: int = 4, query_vec: list[float] | None = None) -> list[dict]:
    """Return up to k chunks above the similarity threshold, best first."""
    qv = query_vec if query_vec is not None else embed([query], input_type="query")[0]
    min_sim = get_settings().rag_min_similarity
    if db.bind.dialect.name == "postgresql":
        # pgvector: <=> is cosine distance, so similarity = 1 - distance
        vec = "[" + ",".join(f"{x:.7f}" for x in qv) + "]"
        rows = db.execute(
            text("SELECT id, 1 - (embedding <=> CAST(:q AS vector)) AS sim FROM guide_chunks "
                 "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"),
            {"q": vec, "k": k},
        ).all()
        by_id = {c.id: c for c in db.scalars(select(GuideChunk).where(GuideChunk.id.in_([r.id for r in rows])))}
        scored = [(by_id[r.id], float(r.sim)) for r in rows]
    else:  # SQLite in tests: brute force
        chunks = db.scalars(select(GuideChunk)).all()
        scored = sorted(((c, _cosine(qv, c.embedding)) for c in chunks), key=lambda t: -t[1])[:k]
    hits = [
        {
            "document": c.document,
            "page": c.page,
            "url": c.url,
            "text": c.text,
            "similarity": round(float(sim), 3),
        }
        for c, sim in scored
        if sim >= min_sim
    ]
    log.info("RAG '%s' -> %d hits (best=%.3f)", query[:60], len(hits), scored[0][1] if scored else 0)
    return hits
