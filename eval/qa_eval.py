"""End-to-end question answering with the real model.

For each document: open it in a fresh workspace (read, extract, index), then
ask its test questions (German and English) one by one and check:
  - correct: the answer contains the right value in any usual format
    (1.234,56 / 1,234.56; 26.03.2026 / 26. März 2026 / March 26, 2026 ...)
  - cited: one of the answer's citations points to the page with the evidence
  - not found: for the question the document cannot answer, the agent says so

    python -m eval.qa_eval --limit 3           # 3 documents, about 13 questions
Free tier: a question takes 2 to 4 model calls. Extraction answers are reused
from the cache that eval.extraction_eval fills.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

from dokument_assistent.agent import detect_language, make_agent
from dokument_assistent.cleaning import normalize_ws
from dokument_assistent.config import SYNTH_DIR
from dokument_assistent.llm import make_llm, sleep_between_calls
from dokument_assistent.schemas import DocType, Kind, spec
from dokument_assistent.workspace import Workspace
from synth.german_format import MONATE

MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
WORDS = {1: ["one", "ein", "einen", "einem", "einer", "eins"], 3: ["three", "drei"], 4: ["four", "vier"],
         6: ["six", "sechs"], 12: ["twelve", "zwölf"], 24: ["twenty-four", "vierundzwanzig"]}
NOT_FOUND = ["nicht enthalten", "nicht angegeben", "keine angabe", "keine information", "nicht im dokument",
             "nicht genannt", "nicht aufgeführt", "nicht gefunden", "nicht erwähnt", "keine steuer-id", "nicht ersichtlich",
             "not mention", "not contain", "no information", "not specified", "not stated", "not include",
             "not found", "does not say", "doesn't say", "isn't mentioned", "is not mentioned", "no mention",
             "not provided", "not listed", "no penalty", "no order number", "not in the document", "cannot find"]


def value_variants(kind: Kind, value) -> list[str]:
    if kind == Kind.AMOUNT:
        v = float(value)
        en = f"{v:,.2f}"
        de = en.replace(",", "X").replace(".", ",").replace("X", ".")
        out = [de, en, f"{v:.2f}"]
        if v.is_integer():
            out += [f"{int(v)} €", f"{int(v)} euro", f"€{int(v)}", f"{int(v)},-", f"eur {int(v)}"]
        return out
    if kind == Kind.DATE:
        d = date.fromisoformat(value)
        return [d.strftime("%d.%m.%Y"), f"{d.day}.{d.month}.{d.year}", f"{d.day}. {MONATE[d.month - 1]} {d.year}",
                f"{MONTHS_EN[d.month - 1]} {d.day}, {d.year}", f"{d.day} {MONTHS_EN[d.month - 1]} {d.year}",
                d.isoformat(), d.strftime("%d/%m/%Y")]
    if kind == Kind.INT:
        return [str(value)] + WORDS.get(int(value), [])
    if kind == Kind.IBAN:
        return [value]
    return [str(value)]


def is_correct(kind: Kind, value, answer: str) -> bool:
    text = normalize_ws(answer).lower()
    if kind == Kind.IBAN:
        return value.lower() in text.replace(" ", "")
    if kind == Kind.INT:
        return any(re.search(rf"\b{re.escape(v.lower())}\b", text) for v in value_variants(kind, value))
    return any(normalize_ws(v).lower() in text for v in value_variants(kind, value))


def says_not_found(answer: str) -> bool:
    text = normalize_ws(answer).lower().replace("’", "'")
    return any(p in text for p in NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=SYNTH_DIR)
    ap.add_argument("--variant", choices=["digital", "scan"], default="digital")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--delay", type=float, default=5.0)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("eval/results/qa.json"))
    args = ap.parse_args()

    gold = [json.loads(l) for l in (args.data / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
    by_type = defaultdict(list)
    for rec in gold:
        by_type[rec["doc_type"]].append(rec)
    gold = [r for group in zip(*by_type.values()) for r in group][: args.limit]

    llm = make_llm(args.provider, args.model)
    rows = []
    for rec in gold:
        ws = Workspace(llm=llm)
        entry = ws.add_pdf(args.data / rec["files"][args.variant])
        for q in rec["questions"]:
            agent = make_agent(ws, args.provider, model=args.model)
            try:
                ans = agent.ask(q["q"])
                text, cits, calls = ans.text, ans.citations, len(ans.trace)
            except Exception as e:  # quota errors etc.: record and go on
                text, cits, calls = f"ERROR {type(e).__name__}: {e}", [], 0
            if q["field"] is None:
                correct, cited = says_not_found(text), None
            else:
                kind = spec(DocType(rec["doc_type"]), q["field"]).kind
                correct = is_correct(kind, q["answer"], text)
                cited = any(c.page == q["page"] and c.doc_name == entry.doc.name for c in cits)
            same_lang = detect_language(text) == q["lang"]
            rows.append({"doc_id": rec["doc_id"], "lang": q["lang"], "q": q["q"], "answerable": q["field"] is not None,
                         "same_language": same_lang,
                         "expected": q["answer"], "answer": text, "correct": correct, "cited": cited, "tool_calls": calls})
            print(f"{rec['doc_id']} [{q['lang']}] {'OK ' if correct else 'BAD'} {q['q']}\n    -> {text[:160]!r}", flush=True)
            sleep_between_calls(args.delay)

    def rate(items, key):
        items = [r for r in items if r[key] is not None]
        return round(sum(r[key] for r in items) / len(items), 3) if items else None

    answerable = [r for r in rows if r["answerable"]]
    s = {"model": llm.model, "documents": len(gold), "questions": len(rows),
         "answer_accuracy": rate(answerable, "correct"),
         "answer_accuracy_de": rate([r for r in answerable if r["lang"] == "de"], "correct"),
         "answer_accuracy_en": rate([r for r in answerable if r["lang"] == "en"], "correct"),
         "citation_on_right_page": rate(answerable, "cited"),
         "answered_in_question_language": rate(rows, "same_language"),
         "not_found_handled": rate([r for r in rows if not r["answerable"]], "correct"),
         "mean_tool_calls": round(sum(r["tool_calls"] for r in rows) / max(1, len(rows)), 2),
         "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(s, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"
    md = "\n".join([
        f"## Q&A eval ({s['model']}, {args.variant})", "",
        f"- Documents: {s['documents']}, questions: {s['questions']}",
        f"- Correct answers: **{pct(s['answer_accuracy'])}** (German {pct(s['answer_accuracy_de'])}, English {pct(s['answer_accuracy_en'])})",
        f"- Cited the right page: {pct(s['citation_on_right_page'])}",
        f"- Answered in the language of the question: {pct(s['answered_in_question_language'])}",
        f"- Said \"not in the document\" when it isn't: {pct(s['not_found_handled'])}",
        f"- Tool calls per question: {s['mean_tool_calls']}", ""]) + "\n"
    print("\n" + md)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as fh:
            fh.write(md)


if __name__ == "__main__":
    main()
