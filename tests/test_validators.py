from datetime import date

import pytest

from dokument_assistent.schemas import DocType, Kind
from dokument_assistent.validators import (check_document, iban_is_valid, normalize, parse_amount, parse_date,
                                           parse_int, parse_percent, parse_unit, quote_on_page)


@pytest.mark.parametrize("raw, expected", [
    ("1.234,56 €", 1234.56), ("1234,56", 1234.56), ("EUR 99,00", 99.0), ("0,99 €", 0.99),
    ("1.234.567,89 €", 1234567.89), ("120 €", 120.0), ("1.500", 1500.0), ("€ 7,5", 7.5), ("kein Betrag", None),
])
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("03.03.2026", "2026-03-03"), ("3.3.26", "2026-03-03"), ("3. März 2026", "2026-03-03"),
    ("spätestens am 15. Oktober 2026", "2026-10-15"), ("2026-12-01", "2026-12-01"),
    ("bis zum 31.02.2026", None), ("demnächst", None),
])
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


def test_numbers_units_percent():
    assert parse_int("24 Monate") == 24
    assert parse_int("einem Monat") == 1
    assert parse_int("drei Monaten") == 3
    assert parse_unit("einem Monat") == "Monate"
    assert parse_unit("vier Wochen") == "Wochen"
    assert parse_percent("19 %") == 19
    assert parse_percent("7,0%") == 7


def test_iban_and_ust_id():
    assert normalize(Kind.IBAN, "DE89 3704 0044 0532 0130 00") == "DE89370400440532013000"
    assert iban_is_valid("DE89370400440532013000")
    assert not iban_is_valid("DE88370400440532013000")   # one digit changed
    assert normalize(Kind.UST_ID, "USt-IdNr.: DE 123 456 789") == "DE123456789"


def test_quote_grounding_tolerates_small_ocr_errors():
    page = "Zahlbar bis: 26.03.2026\nBankverbindung: IBAN DE89 ..."
    assert quote_on_page("Zahlbar bis:\n26.03.2026", page)
    assert quote_on_page("Zahlbar bis: 26.O3.2026", page)        # OCR read 0 as O
    assert not quote_on_page("Zahlbar bis: 14.07.2026", page)    # a different date is not "close enough"
    assert not quote_on_page(None, page)


def test_invoice_rules():
    good = {"nettobetrag": 100.0, "ust_satz": 19, "ust_betrag": 19.0, "bruttobetrag": 119.0,
            "rechnungsdatum": "2026-03-01", "faelligkeitsdatum": "2026-03-15", "iban": "DE89370400440532013000"}
    assert check_document(DocType.RECHNUNG, good, today=date(2026, 3, 2)) == []
    bad = dict(good, bruttobetrag=129.0, iban="DE88370400440532013000")
    fields = {i.field for i in check_document(DocType.RECHNUNG, bad, today=date(2026, 3, 2))}
    assert fields == {"bruttobetrag", "iban"}
    late = check_document(DocType.RECHNUNG, good, today=date(2026, 4, 1))
    assert [i.field for i in late] == ["faelligkeitsdatum"]


def test_letter_deadline_passed():
    issues = check_document(DocType.BEHOERDENBRIEF, {"frist": "2026-01-10", "bescheiddatum": "2026-01-01"},
                            today=date(2026, 2, 1))
    assert issues[0].field == "frist" and "passed" in issues[0].message
