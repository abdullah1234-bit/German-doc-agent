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


@pytest.mark.parametrize("tilt", [-2.5, -1.0, 1.5, 3.0])
def test_skew_angle_finds_the_tilt(letter, tilt):
    import pymupdf
    from PIL import Image

    from dokument_assistent.loaders import skew_angle

    _, pdf = letter
    with pymupdf.open(stream=pdf, filetype="pdf") as d:
        pix = d[0].get_pixmap(dpi=100, colorspace=pymupdf.csGRAY)
    page = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    tilted = page.rotate(tilt, resample=Image.BICUBIC, fillcolor=255)
    assert skew_angle(tilted) == pytest.approx(-tilt, abs=0.2)
    assert abs(skew_angle(page)) <= 0.1


def test_hard_documents_keep_their_gold_quotes(tmp_path):
    from synth.generate import generate

    records = generate(tmp_path, per_type=4, seed=3, scans=False, hard=True)
    assert all(r.get("set") == "hard" for r in records)
    labels = {r["fields"]["bruttobetrag"]["quote"].split(":")[0] for r in records if r["doc_type"] == "rechnung"}
    assert len(labels) > 1  # the hard set really varies its wording
