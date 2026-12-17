"""Does search find the passage that answers each test question? No API key needed.

All 30 digital documents go into one index. For every answerable question we
search within its document (as the agent does) and check whether one of the
top-k chunks is on the right page and contains the evidence quote.

The interesting comparison is German vs English questions: keyword search
(bm25) cannot match "When do I have to pay?" to "Zahlbar bis"; the
multilingual embeddings can.

    python -m eval.retrieval_eval                    # bm25, vector, hybrid
    python -m eval.retrieval_eval --rerank           # also hybrid_rerank (downloads 1.1 GB)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dokument_assistent.cleaning import normalize_ws
from dokument_assistent.config import SYNTH_DIR
from dokument_assistent.index import DocumentIndex
from dokument_assistent.loaders import load_pdf
from dokument_assistent.validators import quote_on_page


def run(data: Path, modes: list[str], ks=(1, 3)) -> dict:
    gold = [json.loads(line) for line in (data / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    index = DocumentIndex()
    if index.embedder is None:
        modes = [m for m in modes if m == "bm25"]
    for rec in gold:
        index.add(rec["doc_id"], load_pdf(data / rec["files"]["digital"], ocr="never"))
    results = {m: {lang: {k: [] for k in ks} for lang in ("de", "en")} for m in modes}
    for rec in gold:
        for q in rec["questions"]:
            if q["field"] is None:
                continue
            g = rec["fields"][q["field"]]
            for mode in modes:
                hits = index.search(q["q"], k=max(ks), doc_ids={rec["doc_id"]}, mode=mode)
                ok = [h.page == g["page"] and quote_on_page(g["quote"], h.chunk.text) for h in hits]
                for k in ks:
                    results[mode][q["lang"]][k].append(any(ok[:k]))
    table = {m: {lang: {f"hit@{k}": round(sum(v) / len(v), 3) for k, v in by_k.items() if v}
                 for lang, by_k in by_lang.items()} for m, by_lang in results.items()}
    n = {lang: len(results[modes[0]][lang][ks[0]]) for lang in ("de", "en")} if modes else {}
    return {"embedder": getattr(index.embedder, "name", None), "questions": n, "results": table}


def summary_markdown(r: dict) -> str:
    lines = ["## Retrieval eval (search inside the right document)", "",
             f"Embedding model: `{r['embedder']}`. Questions: {r['questions'].get('de', 0)} German, "
             f"{r['questions'].get('en', 0)} English. A hit = a top-k chunk on the right page containing the evidence.", "",
             "| Mode | DE Hit@1 | DE Hit@3 | EN Hit@1 | EN Hit@3 |", "| --- | --- | --- | --- | --- |"]
    for mode, by_lang in r["results"].items():
        de, en = by_lang["de"], by_lang["en"]
        lines.append(f"| {mode} | {de['hit@1']:.0%} | {de['hit@3']:.0%} | {en['hit@1']:.0%} | {en['hit@3']:.0%} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=SYNTH_DIR)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--min-hit3", type=float, default=None, help="fail if hybrid Hit@3 (DE and EN) is below this")
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("eval/results/retrieval.json"))
    args = ap.parse_args()
    modes = ["bm25", "vector", "hybrid"] + (["hybrid_rerank"] if args.rerank else [])
    r = run(args.data, modes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    md = summary_markdown(r)
    print(md)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as fh:
            fh.write(md)
    if args.min_hit3 is not None:
        hy = r["results"].get("hybrid")
        if hy is None:
            print("No embedding model available, cannot check the hybrid threshold.", file=sys.stderr)
            sys.exit(1)
        sys.exit(0 if min(hy["de"]["hit@3"], hy["en"]["hit@3"]) >= args.min_hit3 else 1)


if __name__ == "__main__":
    main()
