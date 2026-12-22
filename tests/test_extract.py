"""The extraction pipeline with a fake model that answers from the answer key.

No API key needed. This checks everything around the model: the schema we send,
parsing German raw strings, grounding quotes to pages, and the validators.
"""
import json
from datetime import date
from pathlib import Path

import pytest

from dokument_assistent.extract import classify, extract_fields, response_schema
from dokument_assistent.llm import FakeLLM
from dokument_assistent.loaders import load_pdf
from dokument_assistent.schemas import FIELDS, DocType, Kind, spec
from eval.extraction_eval import same_value
from synth.german_format import datum, euro, iban_print

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
GOLD = [json.loads(l) for l in (SAMPLES / "gold.jsonl").read_text(encoding="utf-8").splitlines()]


def printed(kind: Kind, value):
    """Turn a clean gold value back into the way the document prints it."""
    if value is None:
        return None
    return {Kind.AMOUNT: lambda v: euro(v), Kind.DATE: lambda v: datum(date.fromisoformat(v)),
            Kind.IBAN: iban_print, Kind.PERCENT: lambda v: f"{v} %"}.get(kind, str)(value)


def oracle(rec, wrong_page=False, invent=None):
    doc_type = DocType(rec["doc_type"])

    def answer(system, prompt, schema):
        out = {}
        for name, g in rec["fields"].items():
            raw = printed(spec(doc_type, name).kind, g["value"])
            page = g["page"]
            if wrong_page and page:
                page = rec["pages"] + 1 - page if rec["pages"] > 1 else 99
            out[name] = {"value": raw, "page": page if raw else None, "quote": g["quote"] if raw else None}
        if invent:
            out[invent] = {"value": "01.01.2030", "page": 1, "quote": "Frist: 01.01.2030"}
        return out
    return answer


@pytest.mark.parametrize("rec", GOLD, ids=[r["doc_id"] for r in GOLD])
def test_rules_classify_every_sample(rec):
    assert classify(load_pdf(SAMPLES / rec["files"]["digital"])).doc_type.value == rec["doc_type"]


@pytest.mark.parametrize("rec", GOLD, ids=[r["doc_id"] for r in GOLD])
def test_pipeline_with_perfect_model_matches_gold(rec):
    doc = load_pdf(SAMPLES / rec["files"]["digital"])
    llm = FakeLLM(oracle(rec))
    result = extract_fields(doc, llm, today=date(2026, 1, 1))
    assert result.doc_type.value == rec["doc_type"]
    doc_type = DocType(rec["doc_type"])
    for name, g in rec["fields"].items():
        f = result.fields[name]
        assert same_value(spec(doc_type, name).kind, f.value, g["value"]), name
        if g["value"] is not None:
            assert f.grounded and f.page == g["page"], name
    assert not [i for f in result.fields.values() for i in f.issues if i.level == "error"]


def test_wrong_page_is_corrected_and_invented_quote_is_flagged():
    rec = next(r for r in GOLD if r["doc_type"] == "behoerdenbrief")
    doc = load_pdf(SAMPLES / rec["files"]["digital"])
    result = extract_fields(doc, FakeLLM(oracle(rec, wrong_page=True, invent="frist")), today=date(2026, 1, 1))
    assert result.fields["aktenzeichen"].page == rec["fields"]["aktenzeichen"]["page"]
    frist = result.fields["frist"]
    assert frist.grounded is False
    assert any("not found" in i.message for i in frist.issues)


def test_missing_required_field_is_flagged_but_optional_is_not():
    rec = next(r for r in GOLD if r["doc_type"] == "rechnung")
    doc = load_pdf(SAMPLES / rec["files"]["digital"])

    def without_iban(system, prompt, schema):
        out = oracle(rec)(system, prompt, schema)
        out["iban"] = {"value": None, "page": None, "quote": None}
        return out

    result = extract_fields(doc, FakeLLM(without_iban), today=date(2026, 1, 1))
    assert any(i.level == "warning" and "Not found" in i.message for i in result.fields["iban"].issues)
    assert not any("Not found" in i.message for i in result.fields["rechnungsnummer"].issues)


def test_schema_lists_every_field_with_a_description():
    schema = response_schema(FIELDS[DocType.RECHNUNG])
    assert set(schema["required"]) == {f.name for f in FIELDS[DocType.RECHNUNG]}
    assert all(p["description"] for p in schema["properties"].values())


def test_same_value_rules():
    assert same_value(Kind.AMOUNT, 1234.56, 1234.56)
    assert not same_value(Kind.AMOUNT, 1234.65, 1234.56)
    assert same_value(Kind.TEXT, "Dr. Anna  Schmidt", "dr. anna schmidt")
    assert not same_value(Kind.DATE, "2026-03-04", "2026-03-03")
    assert same_value(Kind.INT, None, None)


def test_qa_answer_matching():
    from eval.qa_eval import is_correct, says_not_found
    assert is_correct(Kind.AMOUNT, 1583.53, "Der Rechnungsbetrag beträgt 1.583,53 € [1].")
    assert is_correct(Kind.AMOUNT, 1583.53, "The total is EUR 1,583.53 [1].")
    assert is_correct(Kind.DATE, "2026-07-03", "You must pay by July 3, 2026 [1].")
    assert is_correct(Kind.DATE, "2026-07-03", "Bis zum 3. Juli 2026.")
    assert is_correct(Kind.INT, 3, "The notice period is three months.")
    assert not is_correct(Kind.INT, 3, "The notice period is 13 weeks.")
    assert is_correct(Kind.IBAN, "DE89370400440532013000", "IBAN: DE89 3704 0044 0532 0130 00")
    assert says_not_found("Das Dokument enthält keine Information zur Steuer-ID.")
    assert not says_not_found("Die Frist endet am 03.07.2026.")
