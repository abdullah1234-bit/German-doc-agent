"""Generate fictional German PDFs plus an answer key.

    python -m synth.generate                       # 10 of each type into data/synthetic
    python -m synth.generate --per-type 2 --out samples --seed 7
    python -m synth.generate --hard --out data/synthetic_hard   # varied layouts, worse scans

For every document it writes:
    <id>.pdf        a normal digital PDF (has a text layer)
    <id>_scan.pdf   the same pages as a degraded image (needs OCR)
and one gold.jsonl line with the document type, the correct field values,
the evidence quote and its page number, and test questions.

The same seed always gives the same documents, so the eval set does not need
to be committed to git; CI rebuilds it.
"""
from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate

from dokument_assistent.config import SYNTH_DIR
from dokument_assistent.schemas import DocType

from .documents import BUILDERS, SynthDoc
from .scan import make_scan

PREFIX = {DocType.RECHNUNG: "re", DocType.VERTRAG: "vt", DocType.BEHOERDENBRIEF: "bb"}


def norm(text: str) -> str:
    """Collapse all whitespace so a quote matches across line and cell breaks."""
    return re.sub(r"\s+", " ", text).strip()


def render(doc: SynthDoc) -> bytes:
    buf = io.BytesIO()
    pdf = SimpleDocTemplate(buf, pagesize=A4, leftMargin=22 * mm, rightMargin=20 * mm, topMargin=20 * mm,
                            bottomMargin=20 * mm, title=doc.title, author="Synthetic test data", invariant=1)
    pdf.build(doc.story)
    return buf.getvalue()


def locate(pdf_bytes: bytes, quote: str) -> int:
    """Return the 1-based page number where `quote` appears, or raise."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for i, page in enumerate(pdf, start=1):
            if norm(quote) in norm(page.get_text()):
                return i
    raise ValueError(f"Evidence quote not found in the PDF: {quote!r}")


def gold_record(doc: SynthDoc, pdf_bytes: bytes, hard: bool = False) -> dict:
    fields = {}
    for name, (value, quote) in doc.fields.items():
        fields[name] = {"value": value, "quote": quote, "page": locate(pdf_bytes, quote) if quote else None}
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        pages = pdf.page_count
    return {
        "doc_id": doc.doc_id, "doc_type": doc.doc_type.value, "title": doc.title, "pages": pages,
        **({"set": "hard"} if hard else {}),
        "files": {"digital": f"{doc.doc_id}.pdf", "scan": f"{doc.doc_id}_scan.pdf"},
        "fields": fields,
        "questions": [{"q": q.q, "lang": q.lang, "field": q.field, "answer": q.answer,
                       "page": fields[q.field]["page"] if q.field else None} for q in doc.questions],
    }


def generate(out: Path, per_type: int, seed: int, scans: bool = True, hard: bool = False) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for t_index, (doc_type, build) in enumerate(BUILDERS.items()):
        for i in range(per_type):
            doc_seed = seed * 100_000 + t_index * 1_000 + i
            doc = build(f"{PREFIX[doc_type]}_{i + 1:03d}", doc_seed, hard=hard)
            pdf_bytes = render(doc)
            (out / f"{doc.doc_id}.pdf").write_bytes(pdf_bytes)
            if scans:
                (out / f"{doc.doc_id}_scan.pdf").write_bytes(make_scan(pdf_bytes, doc_seed, "hard" if hard else "normal"))
            records.append(gold_record(doc, pdf_bytes, hard))
    with open(out / "gold.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=SYNTH_DIR)
    ap.add_argument("--per-type", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-scans", action="store_true", help="skip the scanned versions (faster)")
    ap.add_argument("--hard", action="store_true", help="the hard test set: varied wording and layouts, worse scans")
    args = ap.parse_args()
    records = generate(args.out, args.per_type, args.seed, scans=not args.no_scans, hard=args.hard)
    print(f"Wrote {len(records)} documents and gold.jsonl to {args.out}")


if __name__ == "__main__":
    main()
