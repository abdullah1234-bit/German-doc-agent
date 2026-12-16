"""Turn raw German strings into clean values, and check them. Plain Python, no AI.

Why this matters: a language model is good at *finding* "1.234,56 €" in a
letter, but it can misread, round or invent. So we ask the model only to copy
the raw text it found plus a quote as evidence, and this file does the rest:

  parse_*()        "1.234,56 €" -> 1234.56, "3. März 2026" -> "2026-03-03"
  normalize()      picks the right parser for a field's kind (schemas.Kind)
  check_*()        rules that catch mistakes: IBAN checksum, netto + USt =
                   brutto, due date after invoice date, deadline passed,
                   and "is the quote really on that page?" (grounding)

Every function here is deterministic and unit-tested, so CI can run it free.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from rapidfuzz import fuzz
from schwifty import IBAN
from schwifty.exceptions import SchwiftyException

from .cleaning import normalize_ws
from .schemas import DocType, Kind

MONATE = {"januar": 1, "jänner": 1, "februar": 2, "märz": 3, "maerz": 3, "april": 4, "mai": 5, "juni": 6,
          "juli": 7, "august": 8, "september": 9, "oktober": 10, "november": 11, "dezember": 12}
ZAHLWOERTER = {"ein": 1, "eine": 1, "einen": 1, "einem": 1, "einer": 1, "eins": 1, "zwei": 2, "drei": 3,
               "vier": 4, "fünf": 5, "sechs": 6, "sieben": 7, "acht": 8, "neun": 9, "zehn": 10,
               "elf": 11, "zwölf": 12, "achtzehn": 18, "vierundzwanzig": 24, "sechsunddreißig": 36}


# ------------------------------------------------------------------- parsers
def parse_amount(raw: str | None) -> float | None:
    """German money string to a number: '1.234,56 €' -> 1234.56. Returns None if there is no amount."""
    if raw is None:
        return None
    text = raw.replace("\u00a0", " ").replace("EUR", "").replace("€", "").replace("Euro", "").strip()
    m = re.search(r"-?\d[\d.\s']*(?:,\d{1,2})?", text)
    if not m:
        return None
    num = m.group(0).replace(" ", "").replace("'", "")
    if "," in num:                      # German: dot = thousands, comma = decimals
        num = num.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+", num):  # "1.234" with no decimals = 1234
        num = num.replace(".", "")
    try:
        return round(float(num), 2)
    except ValueError:
        return None


def parse_date(raw: str | None) -> str | None:
    """German date to ISO: '03.03.2026', '3.3.26', '3. März 2026', '2026-03-03' -> '2026-03-03'."""
    if raw is None:
        return None
    text = raw.strip().lower()
    candidates = []
    if m := re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", text):
        candidates.append((int(m[1]), int(m[2]), int(m[3])))
    if m := re.search(r"(\d{1,2})\.\s?(\d{1,2})\.\s?(\d{2,4})", text):
        y = int(m[3])
        candidates.append((y + 2000 if y < 100 else y, int(m[2]), int(m[1])))
    if m := re.search(r"(\d{1,2})\.?\s+([a-zäöü]+)\s+(\d{4})", text):
        if m[2] in MONATE:
            candidates.append((int(m[3]), MONATE[m[2]], int(m[1])))
    for y, mo, d in candidates:
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            continue
    return None


def parse_int(raw: str | None) -> int | None:
    """'24 Monate' -> 24, 'einem Monat' -> 1, 'drei Monaten' -> 3."""
    if raw is None:
        return None
    if m := re.search(r"\d+", raw):
        return int(m.group(0))
    for word in re.findall(r"[a-zäöüß]+", raw.lower()):
        if word in ZAHLWOERTER:
            return ZAHLWOERTER[word]
    return None


def parse_percent(raw: str | None) -> float | None:
    """'19 %' -> 19, '7%' -> 7, '19,0 %' -> 19."""
    if raw is None:
        return None
    m = re.search(r"\d+(?:[.,]\d+)?", raw)
    if not m:
        return None
    value = float(m.group(0).replace(",", "."))
    return int(value) if value.is_integer() else value


def parse_unit(raw: str | None) -> str | None:
    """'einem Monat' / 'Monaten' -> 'Monate', '4 Wochen' -> 'Wochen', '14 Tage' -> 'Tage'."""
    if raw is None:
        return None
    text = raw.lower()
    for unit, stem in (("Monate", "monat"), ("Wochen", "woche"), ("Tage", "tag"), ("Jahre", "jahr")):
        if stem in text:
            return unit
    return None


def normalize_iban(raw: str | None) -> str | None:
    if raw is None:
        return None
    compact = re.sub(r"[^A-Za-z0-9]", "", raw).upper()
    m = re.search(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", compact)
    return m.group(0) if m else None


def iban_is_valid(iban: str | None) -> bool:
    if not iban:
        return False
    try:
        IBAN(iban, validate_bban=False)
        return True
    except SchwiftyException:
        return False


def normalize_ust_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    m = re.search(r"DE\s?(\d{3})\s?(\d{3})\s?(\d{3})", raw.upper())
    return f"DE{m[1]}{m[2]}{m[3]}" if m else None


def normalize(kind: Kind, raw: str | None):
    """Pick the parser for a field kind. Returns the clean value or None."""
    if raw is None or not str(raw).strip():
        return None
    raw = str(raw)
    return {
        Kind.TEXT: lambda r: normalize_ws(r),
        Kind.DATE: parse_date,
        Kind.AMOUNT: parse_amount,
        Kind.PERCENT: parse_percent,
        Kind.INT: parse_int,
        Kind.IBAN: normalize_iban,
        Kind.UST_ID: normalize_ust_id,
        Kind.UNIT: parse_unit,
    }[kind](raw)


# -------------------------------------------------------------------- checks
@dataclass
class Issue:
    field: str | None
    level: str     # "error" (value is wrong or unusable), "warning" (needs a human look), "info"
    message: str   # short English sentence for the UI


def quote_on_page(quote: str | None, page_text: str, threshold: int = 90) -> bool:
    """Is the quote really in the page text? Exact after whitespace cleanup, or a
    close fuzzy match (OCR may have changed a character or two)."""
    if not quote:
        return False
    q, p = normalize_ws(quote).lower(), normalize_ws(page_text).lower()
    if q in p:
        return True
    return len(q) >= 8 and fuzz.partial_ratio(q, p) >= threshold


def check_document(doc_type: DocType, values: dict[str, object], today: date | None = None) -> list[Issue]:
    """Cross-field rules for one document. `values` = field name -> clean value."""
    today = today or date.today()
    issues: list[Issue] = []
    if "iban" in values and values["iban"] is not None and not iban_is_valid(values["iban"]):
        issues.append(Issue("iban", "error", "IBAN checksum is invalid: probably misread or mistyped."))
    if doc_type == DocType.RECHNUNG:
        netto, ust, brutto, satz = (values.get(k) for k in ("nettobetrag", "ust_betrag", "bruttobetrag", "ust_satz"))
        if None not in (netto, ust, brutto) and abs(netto + ust - brutto) > 0.02:
            issues.append(Issue("bruttobetrag", "error", f"Totals do not add up: {netto:.2f} + {ust:.2f} ≠ {brutto:.2f}."))
        if None not in (netto, ust, satz) and abs(netto * satz / 100 - ust) > 0.02:
            issues.append(Issue("ust_betrag", "warning", f"VAT {ust:.2f} is not {satz} % of {netto:.2f}."))
        if satz is not None and satz not in (0, 7, 19):
            issues.append(Issue("ust_satz", "warning", f"Unusual German VAT rate: {satz} %."))
        r, f = values.get("rechnungsdatum"), values.get("faelligkeitsdatum")
        if r and f and f < r:
            issues.append(Issue("faelligkeitsdatum", "warning", "Due date is before the invoice date."))
        if f and f < today.isoformat():
            issues.append(Issue("faelligkeitsdatum", "warning", f"Payment was due on {f}, which has passed."))
    if doc_type == DocType.BEHOERDENBRIEF:
        frist, datum = values.get("frist"), values.get("bescheiddatum")
        if frist and datum and frist < datum:
            issues.append(Issue("frist", "warning", "Deadline is before the date of the letter."))
        if frist and frist < today.isoformat():
            issues.append(Issue("frist", "warning", f"The deadline {frist} has passed."))
    if doc_type == DocType.VERTRAG:
        unit = values.get("kuendigungsfrist_einheit")
        if unit is not None and unit not in ("Tage", "Wochen", "Monate"):
            issues.append(Issue("kuendigungsfrist_einheit", "warning", f"Unexpected unit: {unit}."))
    return issues
