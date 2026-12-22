"""Checks on the synthetic data generator: same seed, same documents; answers are consistent."""
import hashlib
from datetime import date

import pymupdf
from schwifty import IBAN

from dokument_assistent.schemas import FIELDS, DocType
from synth.generate import generate, render
from synth.documents import BUILDERS
from synth.german_format import datum, datum_lang, euro, iban_print
from synth.scan import make_scan


def test_german_number_and_date_format():
    assert euro(1234.5) == "1.234,50 €"
    assert euro(0.99) == "0,99 €"
    assert euro(1234567.891) == "1.234.567,89 €"
    assert datum(date(2026, 3, 3)) == "03.03.2026"
    assert datum_lang(date(2026, 3, 3)) == "3. März 2026"
    assert iban_print("DE89370400440532013000") == "DE89 3704 0044 0532 0130 00"


def test_same_seed_gives_identical_documents(tmp_path):
    a = generate(tmp_path / "a", per_type=2, seed=1, scans=False)
    b = generate(tmp_path / "b", per_type=2, seed=1, scans=False)
    assert a == b
    for rec in a:
        name = rec["files"]["digital"]
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        assert digest(tmp_path / "a" / name) == digest(tmp_path / "b" / name)


def test_gold_matches_schema_and_pages(tmp_path):
    for rec in generate(tmp_path, per_type=3, seed=2, scans=False):
        doc_type = DocType(rec["doc_type"])
        assert set(rec["fields"]) == {f.name for f in FIELDS[doc_type]}
        for name, gold in rec["fields"].items():
            if gold["value"] is not None:
                assert gold["quote"], name
                assert 1 <= gold["page"] <= rec["pages"]
        for q in rec["questions"]:
            assert q["lang"] in {"de", "en"}
            assert (q["field"] is None) == (q["answer"] is None)


def test_invoice_totals_add_up_and_iban_is_valid():
    for i in range(20):
        doc = BUILDERS[DocType.RECHNUNG](f"t{i}", 500 + i)
        f = {k: v[0] for k, v in doc.fields.items()}
        assert round(f["nettobetrag"] + f["ust_betrag"], 2) == f["bruttobetrag"]
        assert round(f["nettobetrag"] * f["ust_satz"] / 100, 2) == f["ust_betrag"]
        IBAN(f["iban"])  # raises if the checksum is wrong
        assert f["rechnungsdatum"] < f["faelligkeitsdatum"]


def test_scan_has_no_text_layer():
    doc = BUILDERS[DocType.BEHOERDENBRIEF]("t", 3)
    digital = render(doc)
    scan = make_scan(digital, seed=3)
    with pymupdf.open(stream=scan, filetype="pdf") as pdf:
        assert all(page.get_text().strip() == "" for page in pdf)
        assert pdf.page_count == pymupdf.open(stream=digital, filetype="pdf").page_count
