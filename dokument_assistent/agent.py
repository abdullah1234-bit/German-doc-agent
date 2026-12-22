"""Step 8: the agent. The parts shared by both model providers.

The model gets four tools and decides which to call:

  list_documents     what is open in this session
  get_fields         the validated fact sheet of one document (fast, exact)
  search_documents   hybrid search over the document text, for everything else
  add_to_date        date arithmetic ("one month after 3 March"), so the model
                     never counts days in its head

The loop is the same for every provider (see agent_gemini.py, agent_claude.py):
  1. send the conversation + tool definitions to the model
  2. if it asks for tools: run them, append the results, go to 1
  3. otherwise it wrote the final answer: stop (with a cap on the steps)

Citations: every passage or field we hand to the model gets a label such as
[S3]. The model cites labels; `render_with_citations` turns them into [1], [2]
with document name, page and the quoted text. Labels the model invents are dropped.
"""
from __future__ import annotations

import calendar
import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from . import config
from .workspace import Workspace

MAX_STEPS = 8
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

TOOLS = [
    {"name": "list_documents",
     "description": "List the documents open in this session: id, file name, document type, pages, whether OCR was used.",
     "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "get_fields",
     "description": ("Get the validated key fields of one document (e.g. amounts, IBAN, deadlines, file reference, "
                     "parties, notice period), each with page, evidence quote, source label and any validation warnings. "
                     "Use this first for questions about key facts."),
     "parameters": {"type": "object", "properties": {"doc_id": {"type": "string", "description": "id from list_documents"}},
                    "required": ["doc_id"]}},
    {"name": "search_documents",
     "description": ("Search the full text of the documents (keyword + multilingual semantic search). Returns passages "
                     "with labels like [S3], document and page. Write the query in German, the way the document would "
                     "phrase it (e.g. 'Kündigungsfrist Monate'). Search again with other words if results are off-topic."),
     "parameters": {"type": "object",
                    "properties": {"query": {"type": "string"},
                                   "doc_id": {"type": "string", "description": "optional: only search this document"}},
                    "required": ["query"]}},
    {"name": "add_to_date",
     "description": "Add (or subtract, with a negative amount) days, weeks, months or years to a date. Use for every date calculation.",
     "parameters": {"type": "object",
                    "properties": {"start_date": {"type": "string", "description": "ISO date, e.g. 2026-03-03"},
                                   "amount": {"type": "integer"},
                                   "unit": {"type": "string", "enum": ["days", "weeks", "months", "years"]}},
                    "required": ["start_date", "amount", "unit"]}},
]


def system_prompt(today: date) -> str:
    return f"""You are a document assistant for German documents such as invoices (Rechnungen), contracts (Verträge) and letters from authorities (Behördenbriefe). Today is {today.isoformat()} ({WOCHENTAGE[today.weekday()]}).

How to work:
- You only see the documents through your tools. Call list_documents if you do not know the document ids.
- For key facts (amounts, dates, deadlines, IBAN, file reference, parties, notice periods) call get_fields first. For anything else, or when a field is missing or has a warning, use search_documents.
- Never do date arithmetic yourself; use add_to_date.

How to answer:
- Answer in the language of the user's question (German or English), even though the documents are German. Quote German terms from the document where useful.
- Every factual statement must cite its source label in square brackets right after it, e.g. "Die Frist endet am 26.03.2026 [S2]." Only cite labels that appeared in tool results, one or more single labels like [S2][S5]; never ranges and never document ids.
- If the documents do not contain the answer, say so clearly. Do not guess.
- If a field has a validation warning, mention it.
- For deadlines and legal questions, give the facts from the document and add one short sentence that this is not legal advice.
- Be concise."""


@dataclass
class Source:
    label: str
    doc_name: str
    page: int
    text: str


@dataclass
class Citation:
    number: int
    doc_name: str
    page: int
    quotes: list[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        return f"{self.doc_name}, S. {self.page}"


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    trace: list[dict]
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""


def add_to_date(start_date: str, amount: int, unit: str) -> date:
    d = date.fromisoformat(start_date)
    if unit == "days":
        return d + timedelta(days=amount)
    if unit == "weeks":
        return d + timedelta(weeks=amount)
    months = amount * (12 if unit == "years" else 1)
    if unit not in ("months", "years"):
        raise ValueError(f"unknown unit {unit!r}")
    m = d.month - 1 + months
    year, month = d.year + m // 12, m % 12 + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


LABEL = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
# Things that look like citations but are not labels we handed out: ranges ("[S1-S11]"),
# or a document id in brackets ("[vt_001]"). They are removed from the answer.
BAD_CITATION = re.compile(r"\s?\[(?:S\d+\s*[-–]\s*S?\d+|[a-z]{2,}_\d{2,})\]")

_DE = set("der die das und ist nicht ich sie wie wann was welche welcher muss bis zum zur mein meine ein eine "
          "ich wir habe hat gibt es für auf mit bezahlen zahlen frist vertrag rechnung brief".split())
_EN = set("the and is not what when which who how do does did i my is are of to by for in this that have has "
          "must pay invoice contract letter there any".split())


def detect_language(text: str) -> str:
    """'de' or 'en' from a word count. Umlauts and ß count as German."""
    words = re.findall(r"[a-zäöüß]+", text.lower())
    de = sum(w in _DE for w in words) + 2 * len(re.findall(r"[äöüß]", text.lower()))
    en = sum(w in _EN for w in words)
    return "en" if en > de else "de"


def user_turn(question: str) -> str:
    """The question plus a one-line reminder of the answer language.

    The system prompt already says "answer in the language of the question",
    but after reading German tool results the model sometimes drifted into
    German for English questions (found by eval/qa_eval.py). Detecting the
    language in code and repeating it with every question fixed that.
    """
    lang = "English" if detect_language(question) == "en" else "German"
    return f"{question}\n\n(Answer in {lang}.)"


class ToolBox:
    """Runs the tools against a Workspace and keeps the [S#] labels for citations."""

    def __init__(self, workspace: Workspace):
        self.ws = workspace
        self.sources: dict[str, Source] = {}
        self._label_of: dict[tuple, str] = {}

    def label(self, doc_name: str, page: int, text: str) -> str:
        key = (doc_name, page, text)
        if key not in self._label_of:
            lab = f"S{len(self.sources) + 1}"
            self._label_of[key] = lab
            self.sources[lab] = Source(lab, doc_name, page, text)
        return self._label_of[key]

    def run(self, name: str, args: dict) -> dict:
        if name == "list_documents":
            return {"documents": [
                {"doc_id": e.doc_id, "name": e.doc.name, "type": e.classification.doc_type.value,
                 "pages": len(e.doc.pages), "ocr": e.doc.used_ocr} for e in self.ws.docs.values()]}
        if name == "get_fields":
            entry = self.ws.docs.get(args.get("doc_id", ""))
            if entry is None:
                return {"error": f"Unknown doc_id. Known: {list(self.ws.docs)}"}
            if entry.extraction is None:
                return {"error": "No fields were extracted for this document; use search_documents."}
            out = []
            for f in entry.extraction.fields.values():
                item = {"field": f.name, "label": f.label, "value": f.value, "as_written": f.raw, "page": f.page}
                if f.grounded and f.quote and f.page:
                    item["source"] = self.label(entry.doc.name, f.page, f.quote)
                    item["quote"] = f.quote
                problems = [i.message for i in f.issues if i.level != "info"]
                if problems:
                    item["warnings"] = problems
                out.append(item)
            return {"doc_id": entry.doc_id, "type": entry.extraction.doc_type.value, "fields": out}
        if name == "search_documents":
            doc_id = args.get("doc_id")
            hits = self.ws.index.search(args["query"], k=5, doc_ids={doc_id} if doc_id else None)
            if not hits:
                return {"result": "Nothing found."}
            return {"result": "\n\n".join(
                f"[{self.label(h.chunk.doc_name, h.page, h.chunk.text)}] {h.chunk.doc_name}, Seite {h.page}:\n{h.chunk.text}"
                for h in hits)}
        if name == "add_to_date":
            d = add_to_date(args["start_date"], int(args["amount"]), args["unit"])
            return {"date": d.isoformat(), "german": d.strftime("%d.%m.%Y"), "weekday": WOCHENTAGE[d.weekday()]}
        raise ValueError(f"Unknown tool: {name}")

    def render_with_citations(self, text: str) -> tuple[str, list[Citation]]:
        """Replace [S3] labels with [1], [2] numbered by (document, page)."""
        by_page: dict[tuple, Citation] = {}

        def replace(match: re.Match) -> str:
            numbers = []
            for lab in re.split(r"\s*,\s*", match.group(1)):
                src = self.sources.get(lab)
                if src is None:   # invented label: drop it rather than mislead
                    continue
                key = (src.doc_name, src.page)
                cit = by_page.get(key)
                if cit is None:
                    cit = by_page[key] = Citation(len(by_page) + 1, src.doc_name, src.page)
                if src.text not in cit.quotes:
                    cit.quotes.append(src.text)
                if cit.number not in numbers:
                    numbers.append(cit.number)
            return "".join(f"[{n}]" for n in numbers)

        rendered = LABEL.sub(replace, text)
        rendered = BAD_CITATION.sub("", rendered)
        rendered = re.sub(r"(\[\d+\])\s+(?=\[\d+\])", r"\1", rendered)
        rendered = re.sub(r"(\[(\d+)\])(\[\2\])+", r"\1", rendered)
        return rendered.strip(), list(by_page.values())


def tool_result_text(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, default=str)


def make_agent(workspace: Workspace, provider: str | None = None, **kwargs):
    provider = (provider or config.PROVIDER).lower()
    if provider == "gemini":
        from .agent_gemini import GeminiAgent
        return GeminiAgent(workspace, **kwargs)
    if provider == "claude":
        from .agent_claude import ClaudeAgent
        return ClaudeAgent(workspace, **kwargs)
    raise ValueError(f"Unknown provider {provider!r}; use 'gemini' or 'claude'")
