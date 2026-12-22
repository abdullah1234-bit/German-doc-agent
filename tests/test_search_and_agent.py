"""Search, tools and the agent loop, offline (toy embedder, fake model clients)."""
from datetime import date
from types import SimpleNamespace as NS

import pytest
from google.genai import types

from dokument_assistent.agent import ToolBox, add_to_date
from dokument_assistent.agent_claude import ClaudeAgent
from dokument_assistent.agent_gemini import GeminiAgent
from dokument_assistent.bm25 import tokenize
from dokument_assistent.embeddings import HashEmbedder
from dokument_assistent.index import DocumentIndex, rrf_fuse
from dokument_assistent.loaders import LoadedDocument, Page
from dokument_assistent.workspace import Workspace

PAGES = [
    "Mobilfunkvertrag\nVertragsnummer: V-123456\nDer Vertrag beginnt am 01.04.2026 und hat eine Mindestlaufzeit von 24 Monaten.",
    "§ 7 Kündigung\nDer Vertrag kann mit einer Frist von drei Monaten zum Ende der Mindestlaufzeit gekündigt werden.",
]


def make_doc(name="vertrag.pdf"):
    return LoadedDocument(name, [Page(i + 1, t, "text") for i, t in enumerate(PAGES)])


@pytest.fixture
def ws():
    w = Workspace(llm=None, embedder=HashEmbedder())
    doc = make_doc()
    w.index.add("vertrag", doc)
    from dokument_assistent.extract import classify
    from dokument_assistent.workspace import DocEntry
    w.docs["vertrag"] = DocEntry("vertrag", doc, classify(doc), None)
    return w


def test_german_tokenizer():
    toks = tokenize("Die Kündigungsfristen betragen drei Monate; Aktenzeichen HSt-950/2026, Zahlbar bis 03.03.2026")
    assert "kündigungsfrist" in toks and "950" in toks and "03.03.2026" in toks
    assert "die" not in toks
    assert tokenize("Kündigungsfrist") == tokenize("Kündigungsfristen")


def test_rrf_prefers_items_both_lists_like():
    assert rrf_fuse([[1, 2, 3], [3, 1, 4]])[0][0] in (1, 3)
    assert [i for i, _ in rrf_fuse([[1, 2], [2, 1]])][:2] in ([1, 2], [2, 1])


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_search_finds_the_right_page(ws, mode):
    hits = ws.index.search("Kündigung Frist Monaten", k=1, mode=mode)
    assert hits[0].page == 2


def test_search_respects_document_filter(ws):
    other = LoadedDocument("rechnung.pdf", [Page(1, "Rechnung über Kündigung Service", "text")])
    ws.index.add("rechnung", other)
    hits = ws.index.search("Kündigung", k=5, doc_ids={"rechnung"})
    assert {h.chunk.doc_id for h in hits} == {"rechnung"}
    ws.index.remove("rechnung")
    assert all(c.doc_id != "rechnung" for c in ws.index.chunks)


def test_add_to_date_handles_month_ends():
    assert add_to_date("2026-01-31", 1, "months").isoformat() == "2026-02-28"
    assert add_to_date("2026-03-03", 14, "days").isoformat() == "2026-03-17"
    assert add_to_date("2026-03-03", 2, "weeks").isoformat() == "2026-03-17"
    assert add_to_date("2026-11-30", 3, "months").isoformat() == "2027-02-28"
    assert add_to_date("2028-02-29", 1, "years").isoformat() == "2029-02-28"


def test_toolbox_labels_and_citations(ws):
    tb = ToolBox(ws)
    out = tb.run("search_documents", {"query": "Kündigung", "doc_id": "vertrag"})
    assert "[S1]" in out["result"] and "Seite" in out["result"]
    text, cits = tb.render_with_citations("Drei Monate [S1]. Erfunden [S9].")
    assert text.startswith("Drei Monate [1].") and "[S9]" not in text
    assert cits[0].doc_name == "vertrag.pdf"
    assert tb.run("add_to_date", {"start_date": "2026-03-03", "amount": 1, "unit": "months"})["german"] == "03.04.2026"
    assert tb.run("list_documents", {})["documents"][0]["type"] == "vertrag"
    assert "error" in tb.run("get_fields", {"doc_id": "nope"})


# ------------------------------------------------------------ agent loops
def gemini_response(parts, calls=None):
    content = types.Content(role="model", parts=parts)
    return NS(usage_metadata=None, function_calls=calls,
              candidates=[NS(content=content, finish_reason="STOP")])


class FakeGeminiModels:
    def __init__(self):
        self.calls = []
        call = NS(name="search_documents", args={"query": "Frist Kündigung", "doc_id": "vertrag"})
        self.script = [
            gemini_response([types.Part.from_function_call(name=call.name, args=call.args)], [call]),
            gemini_response([types.Part.from_text(text="The notice period is three months [S1].")]),
        ]

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self.script[len(self.calls) - 1]


def test_gemini_loop_runs_tool_then_answers(ws):
    fake = FakeGeminiModels()
    agent = GeminiAgent(ws, client=NS(models=fake), today=date(2026, 5, 1))
    ans = agent.ask("What is the notice period?")
    assert len(fake.calls) == 2
    assert ans.text == "The notice period is three months [1]."
    assert ans.citations[0].page == 2
    assert [m.role for m in agent.contents] == ["user", "model", "user", "model"]
    assert ans.trace[0]["name"] == "search_documents"


class FakeClaudeMessages:
    def __init__(self):
        self.calls = []
        u = NS(input_tokens=10, output_tokens=5)
        self.script = [
            NS(stop_reason="tool_use", usage=u, content=[
                NS(type="tool_use", id="tu_1", name="search_documents", input={"query": "Frist Kündigung"})]),
            NS(stop_reason="end_turn", usage=u, content=[NS(type="text", text="Drei Monate [S1].")]),
        ]

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.script[len(self.calls) - 1]


def test_claude_loop_runs_tool_then_answers(ws):
    fake = FakeClaudeMessages()
    agent = ClaudeAgent(ws, client=NS(messages=fake), today=date(2026, 5, 1))
    ans = agent.ask("Wie lange ist die Kündigungsfrist?")
    assert ans.text == "Drei Monate [1]." and ans.citations[0].page == 2
    assert agent.messages[2]["content"][0]["tool_use_id"] == "tu_1"


def test_language_detection_and_reminder():
    from dokument_assistent.agent import detect_language, user_turn
    import json
    from pathlib import Path
    gold = [json.loads(l) for l in (Path(__file__).parent.parent / "samples" / "gold.jsonl").read_text().splitlines()]
    for rec in gold:
        for q in rec["questions"]:
            assert detect_language(q["q"]) == q["lang"], q["q"]
    assert user_turn("When is it due?").endswith("(Answer in English.)")


def test_bad_citation_tags_are_removed(ws):
    tb = ToolBox(ws)
    tb.run("search_documents", {"query": "Kündigung"})
    text, _ = tb.render_with_citations("Nicht enthalten [S1-S11]. Keine Gebühr [vt_001]. Frist [S1].")
    assert text == "Nicht enthalten. Keine Gebühr. Frist [1]."
