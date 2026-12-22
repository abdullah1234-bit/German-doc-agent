"""Step 1 and 2 of the pipeline: read a PDF page by page, with OCR when needed.

A "digital" PDF (made by a computer program) contains the text itself, and
PyMuPDF can read it directly. A scanned PDF only contains pictures of pages:
PyMuPDF finds no text, so we render the page to an image and run Tesseract
OCR with the German language pack.

We keep the page number on everything, because citations point to pages.
For OCR pages we also keep Tesseract's average word confidence (0-100), so
the app can warn when a scan was hard to read.

Before OCR, a tilted scan is straightened (deskew). With `--psm 4` Tesseract
reads each line straight across, so a page tilted by 2 degrees makes it mix
neighbouring lines: on the hard test set that alone caused 30-40% character
errors on some pages, and under 1% after straightening.
"""
from __future__ import annotations

import io
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from .cleaning import clean_text, fix_ocr_errors

OCR_DPI = 300          # Tesseract works best at around 300 dots per inch
MIN_TEXT_CHARS = 25    # fewer characters than this on a page = treat it as a scan
OCR_LANG = "deu"       # German model; knows ä, ö, ü, ß. "deu+eng" also works for mixed letters
# Page segmentation mode 4 = "one column of text of variable sizes". It reads each line
# straight across, so a table row "Nettobetrag: 1.234,56 €" stays together. The default
# (3) splits tables into separate column blocks: on our invoices that raised the
# character error rate from under 1% to 25-30% (eval/ocr_eval.py).
OCR_CONFIG = "--psm 4"
MAX_SKEW_DEG = 5.0     # search range for deskew; real scans are rarely tilted more


def skew_angle(img: Image.Image, max_deg: float = MAX_SKEW_DEG) -> float:
    """Estimate how many degrees to rotate a page so its text lines are level.

    Idea (a "projection profile"): count the dark pixels in each row. When the
    lines are level, rows are either full of ink or empty, so the counts vary a
    lot; when tilted, ink smears across rows and the counts even out. We try
    angles and keep the one with the largest variance: first in 0.25 degree
    steps, then 0.05 around the best one. Runs on a small copy, ~0.2 s a page.
    """
    small = img.convert("L")
    small.thumbnail((1000, 1000))
    ink = Image.fromarray(((np.asarray(small) < 128) * 255).astype(np.uint8))

    def score(angle: float) -> float:
        rotated = np.asarray(ink.rotate(angle, resample=Image.NEAREST, fillcolor=0)) > 0
        return float(np.var(rotated.sum(axis=1)))

    coarse = max(np.arange(-max_deg, max_deg + 1e-9, 0.25), key=score)
    fine = max(np.arange(coarse - 0.25, coarse + 0.25 + 1e-9, 0.05), key=score)
    return round(float(fine), 2)


def deskew(img: Image.Image, min_deg: float = 0.4) -> Image.Image:
    """Rotate a page image so its text is level (no change if already level)."""
    angle = skew_angle(img)
    if abs(angle) < min_deg:
        return img
    return img.rotate(angle, resample=Image.BICUBIC, fillcolor=255)


@dataclass
class Page:
    number: int                 # 1-based, as people count pages
    text: str
    method: str                 # "text" (read directly) or "ocr"
    ocr_confidence: float | None = None


@dataclass
class LoadedDocument:
    name: str
    pages: list[Page] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)

    @property
    def used_ocr(self) -> bool:
        return any(p.method == "ocr" for p in self.pages)

    @property
    def ocr_confidence(self) -> float | None:
        scores = [p.ocr_confidence for p in self.pages if p.ocr_confidence is not None]
        return round(sum(scores) / len(scores), 1) if scores else None


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def ocr_image(img: Image.Image, lang: str = OCR_LANG) -> tuple[str, float]:
    """Run Tesseract on one page image. Returns (text, mean word confidence)."""
    import pytesseract  # imported here so the rest works without Tesseract installed

    data = pytesseract.image_to_data(img, lang=lang, config=OCR_CONFIG, output_type=pytesseract.Output.DICT)
    lines: dict[tuple, list[str]] = {}
    confidences = []
    for i, word in enumerate(data["text"]):
        if not word.strip():
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        conf = float(data["conf"][i])
        if conf >= 0:
            confidences.append(conf)
    # Rebuild the text line by line; a blank line between paragraphs.
    out, last_par = [], None
    for (block, par, _), words in lines.items():
        if last_par is not None and (block, par) != last_par:
            out.append("")
        out.append(" ".join(words))
        last_par = (block, par)
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    return "\n".join(out), round(mean_conf, 1)


def load_pdf(source: str | Path | bytes, name: str | None = None, ocr: str = "auto") -> LoadedDocument:
    """Read every page of a PDF.

    ocr: "auto"   -> OCR only pages without a usable text layer (default)
         "always" -> OCR every page (useful for testing OCR on digital PDFs)
         "never"  -> never OCR; scanned pages come back empty
    """
    if ocr not in {"auto", "always", "never"}:
        raise ValueError("ocr must be 'auto', 'always' or 'never'")
    if isinstance(source, (str, Path)):
        name = name or Path(source).name
        pdf = pymupdf.open(source)
    else:
        pdf = pymupdf.open(stream=source, filetype="pdf")
    doc = LoadedDocument(name=name or "document.pdf")
    with pdf:
        for index, page in enumerate(pdf):
            text = page.get_text("text", sort=True)
            needs_ocr = ocr == "always" or (ocr == "auto" and len(text.strip()) < MIN_TEXT_CHARS)
            if needs_ocr:
                if not tesseract_available():
                    raise RuntimeError(
                        "This page is a scan and needs OCR, but the Tesseract program is not installed. "
                        "Install it with: sudo apt install tesseract-ocr tesseract-ocr-deu "
                        "(macOS: brew install tesseract tesseract-lang).")
                pix = page.get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                raw, conf = ocr_image(deskew(img))
                doc.pages.append(Page(index + 1, fix_ocr_errors(clean_text(raw)), "ocr", conf))
            else:
                doc.pages.append(Page(index + 1, clean_text(text), "text"))
    return doc


if __name__ == "__main__":  # python -m dokument_assistent.loaders samples/bb_001_scan.pdf
    import sys

    for path in sys.argv[1:]:
        loaded = load_pdf(path)
        for p in loaded.pages:
            conf = f", OCR confidence {p.ocr_confidence}" if p.ocr_confidence is not None else ""
            print(f"===== {loaded.name} page {p.number} ({p.method}{conf}) =====\n{p.text}\n")
