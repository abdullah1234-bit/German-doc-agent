"""Write numbers and dates the way German documents print them.

German uses a dot for thousands and a comma for decimals ("1.234,56 €"),
and dates as "03.03.2026" or "3. März 2026". The parsers that read these
back live in dokument_assistent/validators.py; tests check both directions.
"""
from datetime import date

MONATE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli",
          "August", "September", "Oktober", "November", "Dezember"]


def euro(amount: float) -> str:
    """1234.5 -> '1.234,50 €'"""
    text = f"{amount:,.2f}"                     # '1,234.50' (English style)
    text = text.replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{text} €"


def datum(d: date) -> str:
    """date(2026, 3, 3) -> '03.03.2026'"""
    return d.strftime("%d.%m.%Y")


def datum_lang(d: date) -> str:
    """date(2026, 3, 3) -> '3. März 2026'"""
    return f"{d.day}. {MONATE[d.month - 1]} {d.year}"


def iban_print(iban: str) -> str:
    """'DE89370400440532013000' -> 'DE89 3704 0044 0532 0130 00'"""
    return " ".join(iban[i:i + 4] for i in range(0, len(iban), 4))
