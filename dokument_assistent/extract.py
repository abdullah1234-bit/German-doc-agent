"""Steps 4 to 6 of the pipeline: classify the document, extract fields, validate them.

    python -m dokument_assistent.extract samples/re_001.pdf

1. classify(): which kind of document is it? Keyword rules first (free,
   instant), and only if they are unsure, one small model call.
2. extract_fields(): one model call with a strict JSON schema. For each field
   the model copies the raw text, the page number and a short verbatim quote.
3. In plain Python: parse raw text into clean values (validators.normalize),
   check that each quote is really on its page (grounding), and run the
   cross-field rules (validators.check_document).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

from .loaders import LoadedDocument
from .llm import LLM
from .schemas import FIELDS, DocType, FieldSpec
from .validators import Issue, check_document, normalize, quote_on_page

# ---------------------------------------------------------------- classify
KEYWORDS: dict[DocType, dict[str, int]] = {
    DocType.RECHNUNG: {"rechnung": 2, "rechnungsnummer": 3, "rechnungsbetrag": 3, "nettobetrag": 2,
                       "ust-idnr": 2, "zahlbar bis": 2, "mwst": 2, "zzgl.": 1, "einzelpreis": 2},
    DocType.VERTRAG: {"vertrag": 2, "vertragsnummer": 3, "§": 1, "laufzeit": 2, "kündigung": 1,
                      "nachfolgend": 2, "zwischen": 1, "vertragsparteien": 2, "mietverhältnis": 3},
    DocType.BEHOERDENBRIEF: {"aktenzeichen": 3, "bescheid": 3, "rechtsbehelfsbelehrung": 3, "finanzamt": 3,
                             "landkreis": 2, "behörde": 2, "steueramt": 3, "anhörung": 2, "im auftrag": 2,
                             "steuernummer": 2, "widerspruch": 1, "sachbearbeitung": 2},
}


@dataclass
class Classification:
    doc_type: DocType
    method: str              # "rules" or "model"
    scores: dict[str, int]


def keyword_scores(text: str) -> dict[DocType, int]:
    low = text.lower()
    return {t: sum(w * min(low.count(k), 3) for k, w in kws.items()) for t, kws in KEYWORDS.items()}


def classify(doc: LoadedDocument, llm: LLM | None = None) -> Classification:
    scores = keyword_scores(doc.text)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, s1), (_, s2) = ranked[0], ranked[1]
    readable = {t.value: s for t, s in scores.items()}
    if s1 >= 6 and s1 >= 2 * s2:
        return Classification(best, "rules", readable)
    if llm is None:
        return Classification(best if s1 > 0 else DocType.SONSTIGES, "rules", readable)
    schema = {"type": "object", "properties": {"doc_type": {"type": "string", "enum": [t.value for t in DocType]}},
              "required": ["doc_type"]}
    reply = llm.json(
        "You classify German documents. rechnung = invoice, vertrag = contract, "
        "behoerdenbrief = letter from a public authority, sonstiges = anything else.",
        "Which type is this document?\n\n" + doc.text[:4000], schema)
    return Classification(DocType(reply.data["doc_type"]), "model", readable)


# ----------------------------------------------------------------- extract
HINTS = {
    "rechnungsdatum": "the date of the invoice itself, not the service period (Leistungszeitraum)",
    "absender": "the company that issued the invoice",
    "empfaenger": "name of the person or company the document is addressed to, as written in the address block",
    "faelligkeitsdatum": "the date by which payment is due (e.g. 'Zahlbar bis'); null if only a number of days is given",
    "ust_idnr": "the sender's VAT ID (USt-IdNr.), starts with DE",
    "bruttobetrag": "the final total to pay, including VAT",
    "iban": "the IBAN to pay to",
    "vertragsart": "the kind of contract, as written in its title",
    "anbieter": "the provider, studio, supplier or landlord (the party that is not the customer)",
    "kunde": "the customer, member or tenant",
    "vertragsbeginn": "the date the contract starts, not the date it was signed",
    "mindestlaufzeit_monate": "the minimum term; null if the contract runs for an indefinite period",
    "kuendigungsfrist_wert": "the notice period for ending the contract (at the end of the minimum term), the number only, e.g. 'drei' or '4'",
    "kuendigungsfrist_einheit": "the unit of that notice period, e.g. 'Monaten' or 'Wochen'",
    "monatlicher_betrag": "the recurring monthly price; for rent, the base rent without Betriebskosten",
    "behoerde": "the authority that sent the letter, with its department",
    "aktenzeichen": "the file reference (Aktenzeichen) or tax number (Steuernummer) of this case",
    "bescheiddatum": "the date of the letter",
    "betreff": "the subject line of the letter",
    "frist": "the date by which the recipient must act or pay; not the date of an offence and not the appeal period",
    "betrag": "the amount the recipient must pay; null if the letter demands no payment",
}

SYSTEM = """You extract data from German documents for a document assistant.
Rules:
- Use only the document text. Never guess. If a field is not in the document, return null for value, page and quote.
- value: copy the text exactly as it is written in the document (keep German number and date formats, do not convert).
- page: the page number from the "=== Seite N ===" marker above the text you used.
- quote: a short verbatim excerpt (at most 15 words) from that page that contains the value.
- Documents contain several dates and amounts. Read each field's description carefully and pick the one it asks for."""


@dataclass
class ExtractedField:
    name: str
    label: str
    raw: str | None
    value: object
    page: int | None
    quote: str | None
    grounded: bool | None    # True = quote found on the page; None = nothing to check
    issues: list[Issue] = field(default_factory=list)


@dataclass
class ExtractionResult:
    doc_name: str
    doc_type: DocType
    classification: Classification
    fields: dict[str, ExtractedField]
    issues: list[Issue]
    model: str
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def values(self) -> dict[str, object]:
        return {n: f.value for n, f in self.fields.items()}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["doc_type"] = self.doc_type.value
        d["classification"]["doc_type"] = self.classification.doc_type.value
        return d


def response_schema(specs: list[FieldSpec]) -> dict:
    nullable_str = {"type": ["string", "null"]}
    item = {"type": "object",
            "properties": {"value": nullable_str, "page": {"type": ["integer", "null"]}, "quote": nullable_str},
            "required": ["value", "page", "quote"]}
    props = {s.name: {**item, "description": f"{s.label_de} ({s.label_en}): {HINTS.get(s.name, s.label_en)}"}
             for s in specs}
    return {"type": "object", "properties": props, "required": [s.name for s in specs]}


def document_prompt(doc: LoadedDocument, doc_type: DocType) -> str:
    pages = "\n\n".join(f"=== Seite {p.number} ===\n{p.text}" for p in doc.pages)
    wanted = "\n".join(f"- {s.name}: {s.label_de} — {HINTS.get(s.name, s.label_en)}" for s in FIELDS[doc_type])
    return f"Document type: {doc_type.value}\n\nFields to extract:\n{wanted}\n\nDocument:\n{pages}"


def _ground(f: ExtractedField, doc: LoadedDocument) -> None:
    """Check the quote is on the cited page; if it is on another page, fix the page number."""
    if f.raw is None:
        f.grounded = None
        return
    pages = {p.number: p.text for p in doc.pages}
    if f.page in pages and quote_on_page(f.quote, pages[f.page]):
        f.grounded = True
        return
    for number, text in pages.items():
        if quote_on_page(f.quote, text):
            if f.page is not None:
                f.issues.append(Issue(f.name, "info", f"Evidence is on page {number}, not page {f.page}."))
            f.page, f.grounded = number, True
            return
    f.grounded = False
    f.issues.append(Issue(f.name, "warning", "The quoted evidence was not found in the document. Check this value."))


def extract_fields(doc: LoadedDocument, llm: LLM, doc_type: DocType | None = None,
                   today: date | None = None) -> ExtractionResult:
    cls = classify(doc, llm) if doc_type is None else Classification(doc_type, "given", {})
    specs = FIELDS[cls.doc_type]
    if not specs:
        return ExtractionResult(doc.name, cls.doc_type, cls, {}, [], llm.model)

    reply = llm.json(SYSTEM, document_prompt(doc, cls.doc_type), response_schema(specs))
    fields: dict[str, ExtractedField] = {}
    for s in specs:
        item = reply.data.get(s.name) or {}
        raw = item.get("value")
        raw = None if raw is None or str(raw).strip().lower() in {"", "null", "none"} else str(raw).strip()
        value = normalize(s.kind, raw)
        f = ExtractedField(s.name, s.label_de, raw, value, item.get("page"), item.get("quote"), None)
        if raw is not None and value is None:
            f.issues.append(Issue(s.name, "warning", f"Could not read a {s.kind.value} from {raw!r}."))
        _ground(f, doc)
        fields[s.name] = f

    issues = check_document(cls.doc_type, {n: f.value for n, f in fields.items()}, today=today)
    for issue in issues:
        if issue.field in fields:
            fields[issue.field].issues.append(issue)
    missing = [s.label_de for s in specs if s.required and fields[s.name].value is None]
    for s in specs:  # every document of this type has this field, so a gap needs a human look
        if s.required and fields[s.name].value is None:
            hint = " The scan may be hard to read here." if doc.used_ocr else ""
            fields[s.name].issues.append(Issue(s.name, "warning", f"Not found, although this kind of document usually has it.{hint}"))
    if missing:
        issues.append(Issue(None, "info", "Not found: " + ", ".join(missing)))
    return ExtractionResult(doc.name, cls.doc_type, cls, fields, issues, reply.model,
                            reply.input_tokens, reply.output_tokens)


def format_fact_sheet(result: ExtractionResult) -> str:
    lines = [f"{result.doc_name}: {result.doc_type.value} (classified by {result.classification.method}, model {result.model})", ""]
    width = max((len(f.label) for f in result.fields.values()), default=10)
    for f in result.fields.values():
        mark = "✓" if f.grounded and not any(i.level != "info" for i in f.issues) else ("?" if f.value is not None else "–")
        page = f"p.{f.page}" if f.page else ""
        lines.append(f"{mark} {f.label:<{width}}  {'' if f.value is None else f.value!s:<28} {page}")
        lines += [f"    {i.level}: {i.message}" for i in f.issues]
    lines += [f"{i.level}: {i.message}" for i in result.issues if i.field is None]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    from .llm import make_llm
    from .loaders import load_pdf

    llm = make_llm()
    for path in sys.argv[1:]:
        print(format_fact_sheet(extract_fields(load_pdf(path), llm)) + "\n")
