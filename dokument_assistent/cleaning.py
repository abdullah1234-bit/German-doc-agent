"""Clean German text after PDF extraction or OCR.

Small fixes with a big effect on search and extraction:
  - Unicode NFC: "ü" can be one character or "u" + a combining dot pair.
    They look the same but don't match in search. NFC makes them one form.
  - Hyphenation: "Kündi-\\ngungsfrist" -> "Kündigungsfrist". But "Miet-\\nund
    Nebenkosten" must stay as is: a hyphen followed by "und"/"oder" is a
    German shortened compound ("Ergänzungsstrich"), not a broken word.
  - Page furniture: "Seite 1 von 3" lines carry no meaning.
  - Spacing: tabs and runs of spaces become one space.
"""
from __future__ import annotations

import re
import unicodedata

# Words that follow an "Ergänzungsstrich": "Miet- und Nebenkosten", "Ein- oder Ausgang".
_CONJUNCTIONS = r"(?:und|oder|bzw\.?|sowie|als auch|noch)\b"

# A lowercase letter, a hyphen at the end of a line, then a lowercase word that is not a conjunction.
_HYPHEN_BREAK = re.compile(rf"(?<=[a-zäöüß])-[ \t]*\n[ \t]*(?!{_CONJUNCTIONS})(?=[a-zäöüß])")
_PAGE_LINE = re.compile(r"^\s*(?:Seite|Page)\s+\d+\s*(?:von|/|of)\s*\d+[ \t]*(?:\n|$)", re.IGNORECASE | re.MULTILINE)
# OCR sometimes reads typographic characters oddly; map them to plain ones.
_CHAR_MAP = str.maketrans({"\u00ad": "", "\u2010": "-", "\u2011": "-", "\ufb01": "fi", "\ufb02": "fl", "\u00a0": " "})


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_CHAR_MAP)
    text = _HYPHEN_BREAK.sub("", text)
    text = _PAGE_LINE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Tesseract often misreads "§" as "$", "8" or "S" at the start of a section heading ("8 3 Entgelt").
_PARAGRAPH_SIGN = re.compile(r"^(?:\$|8|S|5)\s?(?=\d{1,2}\s+[A-ZÄÖÜ][a-zäöüß])", re.MULTILINE)


def fix_ocr_errors(text: str) -> str:
    """Repairs for typical OCR mistakes. Only applied to OCR pages."""
    return _PARAGRAPH_SIGN.sub("§ ", text)


def normalize_ws(text: str) -> str:
    """All whitespace to single spaces and all dashes to "-". Use for comparing or searching, not for display."""
    text = re.sub(r"[\u2012\u2013\u2014\u2015\u2212]", "-", unicodedata.normalize("NFC", text))
    return re.sub(r"\s+", " ", text).strip()
