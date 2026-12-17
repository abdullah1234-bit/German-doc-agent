import pytest

from dokument_assistent.loaders import load_pdf, tesseract_available
from synth.documents import BUILDERS
from synth.generate import render
from synth.scan import make_scan
from dokument_assistent.schemas import DocType


@pytest.fixture(scope="module")
def letter():
    doc = BUILDERS[DocType.BEHOERDENBRIEF]("t", 11)
    return doc, render(doc)


def test_digital_pdf_is_read_without_ocr(letter):
    doc, pdf = letter
    loaded = load_pdf(pdf, name="brief.pdf")
    assert loaded.name == "brief.pdf"
    assert not loaded.used_ocr
    assert loaded.pages[0].number == 1
    assert doc.fields["aktenzeichen"][0] in loaded.text


def test_scan_without_ocr_gives_empty_pages(letter):
    _, pdf = letter
    loaded = load_pdf(make_scan(pdf, seed=1), ocr="never")
    assert all(p.text == "" for p in loaded.pages)


@pytest.mark.skipif(not tesseract_available(), reason="Tesseract is not installed")
def test_scan_is_read_with_ocr(letter):
    doc, pdf = letter
    loaded = load_pdf(make_scan(pdf, seed=1))
    assert loaded.used_ocr and loaded.ocr_confidence > 80
    assert doc.fields["aktenzeichen"][0] in loaded.text
