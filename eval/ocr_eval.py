"""How well does OCR read the fake scans?

For every document in the eval set we compare the OCR text of the scan with
the text layer of the digital PDF (which is the exact truth).

  CER (character error rate) = edits needed to turn the OCR text into the
      true text, divided by the true text's length. 0.02 means 2 wrong
      characters in 100. Lower is better.
  Quote recall = share of the answer key's evidence quotes ("Zahlbar bis:
      26.03.2026") that appear word for word in the OCR text. This is what
      matters for extraction: a field whose sentence is misread is at risk.

    python -m eval.ocr_eval                       # uses data/synthetic
    python -m eval.ocr_eval --max-cer 0.05 --min-quote-recall 0.9 --summary out.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from dokument_assistent.cleaning import normalize_ws
from dokument_assistent.config import SYNTH_DIR
from dokument_assistent.loaders import load_pdf


def run(data: Path) -> dict:
    gold = [json.loads(line) for line in (data / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    rows, quotes_total, quotes_found = [], 0, 0
    misses = []
    for rec in gold:
        start = time.time()
        truth = load_pdf(data / rec["files"]["digital"], ocr="never")
        scan = load_pdf(data / rec["files"]["scan"], ocr="auto")
        t, o = normalize_ws(truth.text), normalize_ws(scan.text)
        cer = Levenshtein.distance(t, o) / max(len(t), 1)
        found = 0
        quotes = [g["quote"] for g in rec["fields"].values() if g["quote"]]
        for q in quotes:
            if normalize_ws(q) in o:
                found += 1
            else:
                misses.append((rec["doc_id"], q))
        quotes_total += len(quotes)
        quotes_found += found
        rows.append({"doc_id": rec["doc_id"], "doc_type": rec["doc_type"], "pages": rec["pages"], "cer": round(cer, 4),
                     "ocr_confidence": scan.ocr_confidence, "quotes": f"{found}/{len(quotes)}",
                     "seconds": round(time.time() - start, 1)})
        print(f"{rec['doc_id']}: CER {cer:.2%}  quotes {found}/{len(quotes)}  conf {scan.ocr_confidence}", flush=True)
    mean_cer = sum(r["cer"] for r in rows) / len(rows)
    return {"documents": len(rows), "mean_cer": round(mean_cer, 4),
            "quote_recall": round(quotes_found / max(quotes_total, 1), 4),
            "rows": rows, "missed_quotes": misses}


def summary_markdown(result: dict, title: str = "") -> str:
    lines = [f"## OCR eval (fake scans vs digital text){title}", "",
             f"- Documents: {result['documents']}",
             f"- Mean character error rate: **{result['mean_cer']:.2%}**",
             f"- Evidence quotes read word for word: **{result['quote_recall']:.1%}**", ""]
    by_type: dict[str, list] = {}
    for r in result["rows"]:
        by_type.setdefault(r["doc_type"], []).append(r["cer"])
    lines += ["| Document type | Mean CER |", "| --- | --- |"]
    lines += [f"| {t} | {sum(v) / len(v):.2%} |" for t, v in by_type.items()]
    if result["missed_quotes"]:
        lines += ["", "<details><summary>Quotes OCR did not read exactly</summary>", ""]
        lines += [f"- `{d}`: {q}" for d, q in result["missed_quotes"]]
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=SYNTH_DIR)
    ap.add_argument("--max-cer", type=float, default=None, help="fail if the mean CER is above this")
    ap.add_argument("--min-quote-recall", type=float, default=None, help="fail if quote recall is below this")
    ap.add_argument("--summary", type=Path, default=None, help="append a Markdown summary to this file")
    ap.add_argument("--out", type=Path, default=Path("eval/results/ocr.json"))
    args = ap.parse_args()

    result = run(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    md = summary_markdown(result, f": `{args.data}`" if args.data != SYNTH_DIR else "")
    print("\n" + md)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write(md)
    failed = (args.max_cer is not None and result["mean_cer"] > args.max_cer) or \
             (args.min_quote_recall is not None and result["quote_recall"] < args.min_quote_recall)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
