"""Which fields we extract from each type of document.

This file is the single source of truth: the synthetic document generator
writes its answer key (gold labels) with these field names, the extractor
asks the model for exactly these fields, and the evaluation compares them.

Every field has a *kind*. The kind decides how a raw string from the
document ("1.234,56 €", "3. März 2026") is turned into a clean value
(1234.56, 2026-03-03) and how it is checked. That parsing happens in plain,
tested Python code, never inside the language model.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DocType(str, Enum):
    RECHNUNG = "rechnung"            # invoice
    VERTRAG = "vertrag"              # contract
    BEHOERDENBRIEF = "behoerdenbrief"  # letter from a public authority
    SONSTIGES = "sonstiges"          # anything else


class Kind(str, Enum):
    TEXT = "text"        # free text, compared leniently (case and spacing ignored)
    DATE = "date"        # stored as ISO "2026-03-03"
    AMOUNT = "amount"    # euros, stored as a number with 2 decimals
    PERCENT = "percent"  # e.g. 19 for "19 %"
    INT = "int"          # whole number, e.g. 24 (months)
    IBAN = "iban"        # stored without spaces, checksum validated
    UST_ID = "ust_id"    # German VAT ID: "DE" + 9 digits
    UNIT = "unit"        # one of: Tage, Wochen, Monate


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: Kind
    label_de: str
    label_en: str
    required: bool = True


FIELDS: dict[DocType, list[FieldSpec]] = {
    DocType.RECHNUNG: [
        FieldSpec("rechnungsnummer", Kind.TEXT, "Rechnungsnummer", "invoice number"),
        FieldSpec("rechnungsdatum", Kind.DATE, "Rechnungsdatum", "invoice date"),
        FieldSpec("absender", Kind.TEXT, "Absender (Firma)", "sender (company)"),
        FieldSpec("empfaenger", Kind.TEXT, "Empfänger (Name)", "recipient (name)"),
        FieldSpec("nettobetrag", Kind.AMOUNT, "Nettobetrag", "net amount"),
        FieldSpec("ust_satz", Kind.PERCENT, "Umsatzsteuersatz", "VAT rate"),
        FieldSpec("ust_betrag", Kind.AMOUNT, "Umsatzsteuerbetrag", "VAT amount"),
        FieldSpec("bruttobetrag", Kind.AMOUNT, "Rechnungsbetrag brutto", "gross total"),
        FieldSpec("iban", Kind.IBAN, "IBAN des Zahlungsempfängers", "payee IBAN"),
        FieldSpec("faelligkeitsdatum", Kind.DATE, "Zahlbar bis", "payment due date"),
        FieldSpec("ust_idnr", Kind.UST_ID, "USt-IdNr. des Absenders", "sender VAT ID"),
    ],
    DocType.VERTRAG: [
        FieldSpec("vertragsart", Kind.TEXT, "Vertragsart", "type of contract"),
        FieldSpec("anbieter", Kind.TEXT, "Anbieter / Vermieter", "provider / landlord"),
        FieldSpec("kunde", Kind.TEXT, "Kunde / Mieter (Name)", "customer / tenant (name)"),
        FieldSpec("vertragsbeginn", Kind.DATE, "Vertragsbeginn", "start date"),
        FieldSpec("mindestlaufzeit_monate", Kind.INT, "Mindestlaufzeit in Monaten", "minimum term in months",
                  required=False),  # rentals usually run for an indefinite period
        FieldSpec("kuendigungsfrist_wert", Kind.INT, "Kündigungsfrist (Zahl)", "notice period (number)"),
        FieldSpec("kuendigungsfrist_einheit", Kind.UNIT, "Kündigungsfrist (Einheit)", "notice period (unit)"),
        FieldSpec("monatlicher_betrag", Kind.AMOUNT, "Monatlicher Betrag", "monthly amount"),
    ],
    DocType.BEHOERDENBRIEF: [
        FieldSpec("behoerde", Kind.TEXT, "Behörde", "authority"),
        FieldSpec("aktenzeichen", Kind.TEXT, "Aktenzeichen", "file reference"),
        FieldSpec("bescheiddatum", Kind.DATE, "Datum des Schreibens", "date of the letter"),
        FieldSpec("betreff", Kind.TEXT, "Betreff", "subject"),
        FieldSpec("frist", Kind.DATE, "Frist (zu handeln oder zu zahlen bis)", "deadline to act or pay"),
        FieldSpec("betrag", Kind.AMOUNT, "Geforderter Betrag", "amount demanded", required=False),
        FieldSpec("empfaenger", Kind.TEXT, "Empfänger (Name)", "recipient (name)"),
    ],
    DocType.SONSTIGES: [],
}


def field_names(doc_type: DocType) -> list[str]:
    return [f.name for f in FIELDS[doc_type]]


def spec(doc_type: DocType, name: str) -> FieldSpec:
    for f in FIELDS[doc_type]:
        if f.name == name:
            return f
    raise KeyError(f"{doc_type.value} has no field {name!r}")
