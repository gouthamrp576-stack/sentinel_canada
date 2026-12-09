"""Build the RAG index: download official emergency guides, split into chunks, embed with
Voyage AI and store in PostgreSQL (pgvector).

    python -m scripts.ingest_guides

Any extra PDF you drop into data/guides/ is ingested too.
"""
from __future__ import annotations

import io
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import httpx
from sqlalchemy import delete

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.db import SessionLocal  # noqa: E402
from backend.app.models import GuideChunk  # noqa: E402
from backend.app.services.rag import embed  # noqa: E402

GUIDES_DIR = ROOT / "data" / "guides"
CHUNK_CHARS, OVERLAP = 1100, 200

# (title shown as the source, url). All official Government of Canada / Province of BC pages.
GUIDES = [
    ("PreparedBC Wildfire Preparedness Guide",
     "https://www2.gov.bc.ca/assets/gov/public-safety-and-emergency-services/emergency-preparedness-response-recovery/embc/preparedbc/preparedbc-guides/wildfire_preparedness_guide.pdf"),
    ("PreparedBC Flood Preparedness Guide",
     "https://www2.gov.bc.ca/assets/gov/public-safety-and-emergency-services/emergency-preparedness-response-recovery/embc/preparedbc/preparedbc-guides/preparedbc_flood_preparedness_guide_fillable.pdf"),
]
# Government of Canada "Get Prepared" pages are saved as text files in data/guides/ (canada.ca
# blocks scripted downloads). Each file starts with "TITLE: ..." and "URL: ..." lines.


class _Text(HTMLParser):
    """Keeps text from <main>, drops scripts/styles/nav."""

    def __init__(self):
        super().__init__()
        self.parts, self.skip, self.in_main = [], 0, False

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.in_main = True
        if tag in ("script", "style", "nav", "header", "footer"):
            self.skip += 1
        if tag in ("p", "li", "h1", "h2", "h3", "h4", "br", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "header", "footer") and self.skip:
            self.skip -= 1
        if tag == "main":
            self.in_main = False

    def handle_data(self, data):
        if self.in_main and not self.skip:
            self.parts.append(data)


def pdf_pages(data: bytes) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def html_pages(data: bytes) -> list[tuple[int, str]]:
    p = _Text()
    p.feed(data.decode("utf-8", errors="ignore"))
    return [(1, "".join(p.parts))]


def clean(t: str) -> str:
    t = re.sub(r"(/gid\d+)+", " ", t)  # glyph codes some PDFs emit instead of text
    t = t.replace("\u00a2", "-")       # PDF bullet glyph read as a cent sign
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def chunk(text: str) -> list[str]:
    text = clean(text)
    if len(text) < 80:
        return []
    out, i = [], 0
    while i < len(text):
        if i + CHUNK_CHARS >= len(text):  # last piece: take the rest and stop
            out.append(text[i:].strip())
            break
        piece = text[i: i + CHUNK_CHARS]
        cut = max(piece.rfind(". "), piece.rfind("\n"))  # end on a sentence/line break if possible
        if cut > CHUNK_CHARS * 0.5:
            piece = piece[: cut + 1]
        out.append(piece.strip())
        i += len(piece) - OVERLAP  # always moves forward (piece >= 550 chars > OVERLAP)
    return [c for c in out if len(c) >= 80 and sum(ch.isalpha() for ch in c) / len(c) > 0.6]


def main() -> None:
    GUIDES_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for title, url in GUIDES:
        try:
            r = httpx.get(url, timeout=120, follow_redirects=True, headers={"User-Agent": "SentinelCanada/1.0 (student project)"})
            r.raise_for_status()
        except httpx.HTTPError as e:
            print(f"  SKIP {title}: {e}")
            continue
        try:
            is_pdf = r.content[:5] == b"%PDF-"
            pages = pdf_pages(r.content) if is_pdf else html_pages(r.content)
        except Exception as e:  # a broken or unexpected file must not stop the others
            print(f"  SKIP {title}: could not read ({e.__class__.__name__})")
            continue
        n0 = len(records)
        for page, text in pages:
            for c in chunk(text):
                records.append({"document": title, "page": page, "url": url, "text": c})
        print(f"  {title}: {len(pages)} pages -> {len(records) - n0} chunks")
    for txt in sorted(GUIDES_DIR.glob("*.txt")):  # saved Government of Canada pages
        lines = txt.read_text(encoding="utf-8").splitlines()
        title = lines[0].removeprefix("TITLE:").strip() if lines and lines[0].startswith("TITLE:") else txt.stem
        url = lines[1].removeprefix("URL:").strip() if len(lines) > 1 and lines[1].startswith("URL:") else None
        body = "\n".join(lines[2:])
        n0 = len(records)
        for c in chunk(body):
            records.append({"document": title, "page": 1, "url": url, "text": c})
        print(f"  {title}: local file -> {len(records) - n0} chunks")
    for pdf in GUIDES_DIR.glob("*.pdf"):  # extra local PDFs
        for page, text in pdf_pages(pdf.read_bytes()):
            for c in chunk(text):
                records.append({"document": pdf.stem.replace("_", " "), "page": page, "url": None, "text": c})
    if not records:
        raise SystemExit("No guide text collected - check your internet connection.")
    print(f"Embedding {len(records)} chunks with Voyage AI...")
    vectors = embed([r["text"] for r in records], input_type="document")
    db = SessionLocal()
    try:
        db.execute(delete(GuideChunk))
        db.add_all(GuideChunk(**r, embedding=v) for r, v in zip(records, vectors))
        db.commit()
    finally:
        db.close()
    print(f"Stored {len(records)} chunks in guide_chunks. RAG is ready.")


if __name__ == "__main__":
    main()
