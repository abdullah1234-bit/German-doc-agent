"""Chat with documents in the terminal.

    python -m dokument_assistent.chat samples/re_001.pdf samples/bb_001_scan.pdf

Each PDF is read (with OCR if needed), its fields are extracted and checked,
then you can ask questions in German or English. Type "exit" to quit.
"""
from __future__ import annotations

import sys

from .agent import make_agent
from .extract import format_fact_sheet
from .llm import make_llm
from .workspace import Workspace


def main(paths: list[str]) -> None:
    ws = Workspace(llm=make_llm())
    for path in paths:
        entry = ws.add_pdf(path)
        print(format_fact_sheet(entry.extraction) if entry.extraction else entry.doc.name, "\n")
    agent = make_agent(ws)
    while True:
        try:
            q = input("Frage / question> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", ""}:
            break
        ans = agent.ask(q, on_event=lambda e: print(f"  · {e['name']}({e['input']})"))
        print("\n" + ans.text)
        for c in ans.citations:
            print(f"  [{c.number}] {c.title}: \"{c.quotes[0][:120]}\"")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
