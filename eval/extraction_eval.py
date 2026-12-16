"""Field-level accuracy of the extractor on the synthetic eval set.

For each document: load it (digital PDF and/or fake scan), classify it,
extract the fields with the model, and compare every clean value with the
answer key in gold.jsonl.

    python -m eval.extraction_eval --variant digital --limit 6     # quick look
    python -m eval.extraction_eval --variant both --delay 5        # full run

Model answers are cached in data/cache/llm, so a rerun after changing the
validators costs no quota. Use --no-cache to force fresh answers.

Free tier: each document needs one model call (two if the keyword classifier
is unsure). Gemini Flash-Lite has its own daily quota; --delay waits between
calls to stay under the per-minute limit.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz

from dokument_assistent.cleaning import normalize_ws
from dokument_assistent.config import SYNTH_DIR
from dokument_assistent.extract import classify, extract_fields
from dokument_assistent.llm import LLM, make_llm, sleep_between_calls
from dokument_assistent.loaders import load_pdf
from dokument_assistent.schemas import DocType, Kind, spec


def same_value(kind: Kind, predicted, gold) -> bool:
    """Is the extracted value right? Exact for numbers, dates and codes; lenient for names and text."""
    if gold is None or predicted is None:
        return gold is None and predicted is None
    if kind in (Kind.AMOUNT, Kind.PERCENT):
        return abs(float(predicted) - float(gold)) < 0.005
    if kind == Kind.TEXT:
        p, g = normalize_ws(str(predicted)).casefold(), normalize_ws(str(gold)).casefold()
        return p == g or fuzz.token_set_ratio(p, g) >= 90
    return predicted == gold


def evaluate(data: Path, llm: LLM, variants: list[str], limit: int | None, delay: float) -> dict:
    gold = [json.loads(line) for line in (data / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    if limit:   # take documents round-robin across types so a small run still covers all three
        by_type = defaultdict(list)
        for rec in gold:
            by_type[rec["doc_type"]].append(rec)
        gold = [rec for group in zip(*by_type.values()) for rec in group][:limit]
    rows = []
    for rec in gold:
        doc_type = DocType(rec["doc_type"])
        for variant in variants:
            doc = load_pdf(data / rec["files"][variant])
            cls = classify(doc)            # rules only here; the model fallback is used inside extract
            start = time.time()
            result = extract_fields(doc, llm, doc_type=doc_type if cls.doc_type == doc_type else None)
            seconds = round(time.time() - start, 1)
            for name, g in rec["fields"].items():
                f = result.fields.get(name)
                kind = spec(doc_type, name).kind
                pred = f.value if f else None
                rows.append({
                    "doc_id": rec["doc_id"], "variant": variant, "doc_type": doc_type.value, "field": name,
                    "gold": g["value"], "predicted": pred, "correct": same_value(kind, pred, g["value"]),
                    "page_correct": (g["page"] is None) or (f is not None and f.page == g["page"]),
                    "grounded": f.grounded if f else None,
                    "flagged": bool(f and any(i.level != "info" for i in f.issues)),
                    "classified_as": result.doc_type.value, "class_method": cls.method,
                })
            correct = sum(r["correct"] for r in rows if r["doc_id"] == rec["doc_id"] and r["variant"] == variant)
            print(f"{rec['doc_id']} {variant:7s} {correct}/{len(rec['fields'])} fields correct "
                  f"({seconds}s{', cached' if seconds < 0.2 else ''})", flush=True)
            if seconds >= 0.2:
                sleep_between_calls(delay)
    return summarize(rows, llm.model)


def summarize(rows: list[dict], model: str) -> dict:
    def acc(items):
        return round(sum(r["correct"] for r in items) / len(items), 4) if items else None

    per_field = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per_field[(r["doc_type"], r["field"])][r["variant"]].append(r)
    docs = {(r["doc_id"], r["variant"]): r for r in rows}
    wrong = [r for r in rows if not r["correct"]]
    flagged_wrong = [r for r in wrong if r["flagged"]]
    return {
        "model": model,
        "documents": len(docs),
        "fields": len(rows),
        "accuracy": acc(rows),
        "accuracy_by_variant": {v: acc([r for r in rows if r["variant"] == v]) for v in sorted({r["variant"] for r in rows})},
        "classification_accuracy": round(sum(r["classified_as"] == r["doc_type"] for r in docs.values()) / len(docs), 4),
        "page_accuracy": round(sum(r["page_correct"] for r in rows if r["gold"] is not None) /
                               max(1, sum(r["gold"] is not None for r in rows)), 4),
        "errors_caught_by_validation": f"{len(flagged_wrong)}/{len(wrong)}",
        "per_field": {f"{t}.{f}": {v: acc(items) for v, items in by_var.items()} for (t, f), by_var in per_field.items()},
        "mistakes": [{k: r[k] for k in ("doc_id", "variant", "field", "gold", "predicted", "flagged")} for r in wrong],
    }


def summary_markdown(s: dict) -> str:
    variants = sorted(s["accuracy_by_variant"])
    lines = [f"## Extraction eval ({s['model']})", "",
             f"- Documents: {s['documents']}, fields: {s['fields']}",
             f"- Field accuracy: **{s['accuracy']:.1%}** (" +
             ", ".join(f"{v} {a:.1%}" for v, a in s["accuracy_by_variant"].items()) + ")",
             f"- Document type correct: {s['classification_accuracy']:.1%}",
             f"- Cited page correct: {s['page_accuracy']:.1%}",
             f"- Wrong values flagged by the validators: {s['errors_caught_by_validation']}", "",
             "| Field | " + " | ".join(variants) + " |", "| --- |" + " --- |" * len(variants)]
    for name, by_var in s["per_field"].items():
        lines.append(f"| {name} | " + " | ".join(f"{by_var.get(v):.0%}" if by_var.get(v) is not None else "" for v in variants) + " |")
    if s["mistakes"]:
        lines += ["", "<details><summary>Wrong values</summary>", "", "| Document | Field | Expected | Got | Flagged |",
                  "| --- | --- | --- | --- | --- |"]
        lines += [f"| {m['doc_id']} ({m['variant']}) | {m['field']} | {m['gold']} | {m['predicted']} | {'yes' if m['flagged'] else 'no'} |"
                  for m in s["mistakes"]]
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=SYNTH_DIR)
    ap.add_argument("--variant", choices=["digital", "scan", "both"], default="digital")
    ap.add_argument("--limit", type=int, default=None, help="only the first N documents (mixed types)")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds to wait after each uncached model call")
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--min-accuracy", type=float, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("eval/results/extraction.json"))
    args = ap.parse_args()

    llm = make_llm(args.provider, args.model, cache=not args.no_cache)
    variants = ["digital", "scan"] if args.variant == "both" else [args.variant]
    s = evaluate(args.data, llm, variants, args.limit, args.delay)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    md = summary_markdown(s)
    print("\n" + md)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as fh:
            fh.write(md)
    sys.exit(1 if args.min_accuracy is not None and s["accuracy"] < args.min_accuracy else 0)


if __name__ == "__main__":
    main()
