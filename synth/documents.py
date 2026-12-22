"""Builders for three kinds of fictional German documents.

Each builder invents one document with a seeded random generator and returns:
  - `story`: the page content as ReportLab "flowables" (paragraphs, tables)
  - `fields`: the answer key, field name -> (clean value, evidence quote)
  - `questions`: test questions in German and English with their answers

The evidence quote is a short piece of text exactly as it appears in the PDF
(for example "Zahlbar bis: 26.03.2026"). The generator later looks it up in
the finished PDF to record which page it landed on.

Everything is invented: people and companies come from Faker, towns from a
list of made-up names, and IBANs have a valid checksum but belong to nobody.
Documents also contain realistic distractors (several dates, several amounts)
so that extraction is a real test, not a lookup.

`hard=True` builds the "hard" test set: the same kinds of documents, but each
one picks its own wording and layout, the way real senders differ. Labels vary
("Beleg-Nr.", "Endbetrag", "Geschäftszeichen"), amounts and dates come in
several formats ("EUR 1.234,56", "3. März 2026", "03.03.26"), the sender's
VAT ID and IBAN move into a footer, and extra traps appear (Skonto offers,
warm vs. cold rent, tax assessed vs. tax still owed, "Ihr Zeichen" next to
"Unser Zeichen"). Hard-mode choices use their own random source, so the
standard set stays byte-for-byte the same.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from xml.sax.saxutils import escape

from faker import Faker
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, Spacer, Table, TableStyle

from dokument_assistent.schemas import DocType

from .german_format import datum, datum_lang, euro, iban_print

# Made-up places, so no real town hall or address is ever imitated.
ORTE = ["Musterstadt", "Beispielheim", "Exempelburg", "Fiktivhausen", "Probstadt",
        "Neu-Mustertal", "Testingen", "Platzhalterdorf"]

_styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=_styles["Normal"], fontName="Helvetica", fontSize=10, leading=14)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=10, textColor=colors.grey)
TITLE = ParagraphStyle("title", parent=BODY, fontName="Helvetica-Bold", fontSize=14, leading=18, spaceAfter=6)
BOLD = ParagraphStyle("bold", parent=BODY, fontName="Helvetica-Bold")


def P(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    """A paragraph of plain text (special characters like & are escaped)."""
    return Paragraph(escape(text), style)


def kv_table(rows: list[tuple[str, str]], col1: float = 45 * mm) -> Table:
    """Two-column table of 'Label:' / value pairs."""
    t = Table([[P(k), P(v)] for k, v in rows], colWidths=[col1, None], hAlign="LEFT")
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1), ("TOPPADDING", (0, 0), (-1, -1), 1)]))
    return t


@dataclass
class Question:
    q: str
    lang: str             # "de" or "en"
    field: str | None     # which gold field answers it; None = not in the document
    answer: object = None  # the clean value (None when not answerable)


@dataclass
class SynthDoc:
    doc_id: str
    doc_type: DocType
    title: str
    story: list
    fields: dict[str, tuple[object, str | None]] = field(default_factory=dict)
    questions: list[Question] = field(default_factory=list)


def _kurz(d: date) -> str:
    """date(2026, 3, 3) -> '03.03.26'"""
    return d.strftime("%d.%m.%y")


MONEY_STYLES = [
    euro,
    lambda a: euro(a).replace(" €", " EUR"),
    lambda a: "EUR " + euro(a)[:-2],
    lambda a: "€ " + euro(a)[:-2],
]
DATE_STYLES = [datum, datum_lang, _kurz]


class _Ctx:
    """Random sources for one document: a seeded `random` and a seeded Faker.

    In hard mode, `h` is a second random source for layout and wording choices,
    and `money`/`d` print amounts and dates in one style picked for this document.
    """

    def __init__(self, seed: int, hard: bool = False):
        self.r = random.Random(seed)
        self.fake = Faker("de_DE")
        self.fake.seed_instance(seed)
        self.hard = hard
        self.h = random.Random(seed * 7919 + 1)
        self.money = self.h.choice(MONEY_STYLES) if hard else euro
        self.d = self.h.choice(DATE_STYLES) if hard else datum

    def pick(self, standard, *hard_options):
        """The standard choice, or in hard mode one of standard + hard_options."""
        return self.h.choice((standard, *hard_options)) if self.hard else standard

    def ort(self) -> str:
        return self.r.choice(ORTE)

    def plz(self) -> str:
        return f"{self.r.randint(10, 99)}{self.r.randint(100, 999)}"

    def adresse(self) -> tuple[str, str]:
        return self.fake.street_address(), f"{self.plz()} {self.ort()}"

    def datum_in(self, start: date, days: int) -> date:
        return start + timedelta(days=self.r.randint(0, days))

    def iban(self) -> str:
        return self.fake.iban()

    def ust_id(self) -> str:
        return "DE" + "".join(str(self.r.randint(0, 9)) for _ in range(9))

    def firma(self) -> str:
        return self.fake.company()


FOOTER = "Fiktives Beispieldokument, erzeugt für Testzwecke. Alle Namen, Nummern und Adressen sind erfunden."


# --------------------------------------------------------------------------- invoice
LEISTUNGEN = [  # (description, unit price range, VAT rate)
    ("Wartung Heizungsanlage", (80, 240), 19), ("Webhosting Paket M (12 Monate)", (60, 180), 19),
    ("Fensterreinigung Büroräume", (45, 160), 19), ("Beratung Steuerunterlagen (Std.)", (70, 120), 19),
    ("Fachbuch Arbeitsrecht", (25, 70), 7), ("Druck Flyer A5 (500 Stk.)", (40, 140), 19),
    ("Reparatur Fahrrad inkl. Material", (35, 150), 19), ("Lebensmittel Catering Buffet", (90, 400), 7),
    ("Softwarelizenz Jahresabo", (120, 600), 19), ("Malerarbeiten Flur (pauschal)", (300, 900), 19),
]


def _cell(lines: list[str]) -> list[Paragraph]:
    return [P(t, SMALL) for t in lines]


def rechnung(doc_id: str, seed: int, hard: bool = False) -> SynthDoc:
    c = _Ctx(seed, hard)
    m = c.money
    firma, kunde = c.firma(), c.fake.name()
    f_str, f_ort = c.adresse()
    k_str, k_ort = c.adresse()
    ust_id = c.ust_id()
    iban = c.iban()
    rdatum = c.datum_in(date(2026, 1, 5), 330)
    leistung_von = rdatum - timedelta(days=c.r.randint(20, 45))
    leistung_bis = leistung_von + timedelta(days=c.r.randint(5, 20))
    ziel = c.r.choice([14, 14, 30, 10])
    faellig = rdatum + timedelta(days=ziel)
    nr_zahl = c.r.randint(1000, 99999)
    nr = f"RE-{rdatum.year}-{nr_zahl}"
    if hard:
        nr = c.h.choice([nr, f"{rdatum.year}-{nr_zahl:05d}", f"R{rdatum.year % 100}/{nr_zahl}", f"{nr_zahl:06d}"])
    kdnr = f"K{c.r.randint(10000, 99999)}"

    satz = c.r.choice([19, 19, 19, 7])
    pool = [l for l in LEISTUNGEN if l[2] == satz]
    items = []
    n_items = c.r.randint(1, 5) + (c.h.randint(0, 12) if hard else 0)  # long invoices push totals to page 2
    for _ in range(n_items):
        desc, (lo, hi), _ = c.r.choice(pool)
        menge = c.r.randint(1, 4)
        preis = round(c.r.uniform(lo, hi), 2)
        items.append((desc, menge, preis, round(menge * preis, 2)))
    netto = round(sum(i[3] for i in items), 2)
    ust = round(netto * satz / 100, 2)
    brutto = round(netto + ust, 2)

    nr_label = c.pick("Rechnungsnummer:", "Rechnungs-Nr.:", "Beleg-Nr.:", "Re.-Nr.:", "Rechnung Nr.")
    netto_label = c.pick("Nettobetrag:", "Summe netto:", "Zwischensumme:", "Warenwert netto:")
    ust_label = c.pick(f"zzgl. {satz} % USt:", f"MwSt. {satz} %:", f"zzgl. {satz}% MwSt.:", f"{satz} % Umsatzsteuer:")
    brutto_label = c.pick("Rechnungsbetrag:", "Gesamtbetrag:", "Endbetrag:", "Zu zahlen:", "Summe brutto:")
    ust_id_label = c.pick("USt-IdNr.:", "USt-ID:", "Umsatzsteuer-ID:", "UStIdNr.")
    footer_layout = hard and c.h.random() < 0.7  # sender VAT ID and bank details in a 3-column footer
    date_line = hard and c.h.random() < 0.5      # "Musterstadt, den 3. März 2026" instead of a label

    head = [P(firma, BOLD), P(f"{f_str} · {f_ort}")]
    if not footer_layout:
        head.append(P(f"{ust_id_label} {ust_id}"))
    story = head + [Spacer(1, 8 * mm), P(kunde), P(k_str), P(k_ort), Spacer(1, 10 * mm)]
    meta = [(nr_label, nr)]
    if date_line:
        rdatum_quote = f"{c.ort()}, den {c.d(rdatum)}"
        story.append(P(rdatum_quote))
    else:
        r_label = c.pick("Rechnungsdatum:", "Datum:", "Belegdatum:")
        rdatum_quote = f"{r_label} {c.d(rdatum)}"
        meta.append((r_label, c.d(rdatum)))
    meta.append(("Kundennummer:", kdnr))
    if hard and c.h.random() < 0.6:
        meta.append(("Lieferdatum:", c.d(leistung_bis)))
    if hard and c.h.random() < 0.4:
        meta.append(("Ihre Bestellung vom:", c.d(leistung_von - timedelta(days=c.h.randint(2, 10)))))
    meta.append(("Leistungszeitraum:", f"{c.d(leistung_von)} bis {c.d(leistung_bis)}"))
    story += [
        P("Rechnung", TITLE),
        kv_table(meta),
        Spacer(1, 6 * mm),
        P(f"Sehr geehrte Damen und Herren, für unsere Leistungen erlauben wir uns, Ihnen folgende Positionen in Rechnung zu stellen:"),
        Spacer(1, 4 * mm),
    ]
    rows = [["Pos.", "Beschreibung", "Menge", "Einzelpreis", "Gesamt"]]
    rows += [[str(i + 1), P(d), str(n), m(p), m(g)] for i, (d, n, p, g) in enumerate(items)]
    t = Table(rows, colWidths=[12 * mm, 80 * mm, 15 * mm, 28 * mm, 28 * mm], hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black), ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t, Spacer(1, 4 * mm)]
    story += [kv_table([(netto_label, m(netto)), (ust_label, m(ust)),
                        (brutto_label, m(brutto))], col1=60 * mm), Spacer(1, 6 * mm)]

    if hard:
        due_quote = c.h.choice([f"Zahlbar bis: {c.d(faellig)}", f"Fällig am: {c.d(faellig)}",
                                f"Zahlungsziel: {c.d(faellig)}",
                                f"Bitte überweisen Sie den Betrag bis spätestens {c.d(faellig)}"])
        pay = [P(f"{due_quote}." if due_quote.startswith("Bitte") else due_quote)]
        if c.h.random() < 0.6:  # a second, earlier date and a second, smaller amount
            skonto_bis = rdatum + timedelta(days=7)
            pay.append(P(f"Bei Zahlung bis {c.d(skonto_bis)} gewähren wir 2 % Skonto "
                         f"(Zahlbetrag {m(round(brutto * 0.98, 2))})."))
        pay.append(P("Bei Zahlungsverzug berechnen wir Verzugszinsen in gesetzlicher Höhe."))
    else:
        due_quote = f"Zahlbar bis: {datum(faellig)}"
        pay = [P(f"Bitte überweisen Sie den Rechnungsbetrag ohne Abzug innerhalb von {ziel} Tagen."), P(due_quote)]
    iban_quote = f"IBAN {iban_print(iban)}"
    swift = c.fake.swift(length=11)
    gf, ag, hrb = c.fake.name(), c.ort(), c.r.randint(1000, 99999)
    if footer_layout:
        steuernr = f"{c.h.randint(10, 99)}/{c.h.randint(100, 999)}/{c.h.randint(10000, 99999)}"
        foot = Table([[_cell([firma, f_str, f_ort, f"Geschäftsführung: {gf}"]),
                       _cell([f"Bank: Sparkasse {ag}", iban_quote, f"BIC {swift}"]),
                       _cell([f"Amtsgericht {ag} HRB {hrb}", f"{ust_id_label} {ust_id}", f"Steuernr.: {steuernr}"])]],
                     colWidths=[55 * mm, 60 * mm, 55 * mm], hAlign="LEFT")
        foot.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                  ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.grey)]))
        story += pay + [P(f"Verwendungszweck: {nr}"), Spacer(1, 10 * mm), foot, P(FOOTER, SMALL)]
    else:
        story += pay + [P(f"Bankverbindung: {iban_quote} · BIC {swift}"),
                        P(f"Verwendungszweck: {nr}"), Spacer(1, 10 * mm),
                        P(f"Geschäftsführung: {gf} · Amtsgericht {ag} HRB {hrb}", SMALL),
                        P(FOOTER, SMALL)]

    fields = {
        "rechnungsnummer": (nr, f"{nr_label} {nr}"),
        "rechnungsdatum": (rdatum.isoformat(), rdatum_quote),
        "absender": (firma, firma),
        "empfaenger": (kunde, kunde),
        "nettobetrag": (netto, f"{netto_label} {m(netto)}"),
        "ust_satz": (satz, ust_label),
        "ust_betrag": (ust, f"{ust_label} {m(ust)}"),
        "bruttobetrag": (brutto, f"{brutto_label} {m(brutto)}"),
        "iban": (iban, iban_quote),
        "faelligkeitsdatum": (faellig.isoformat(), due_quote),
        "ust_idnr": (ust_id, f"{ust_id_label} {ust_id}"),
    }
    questions = [
        Question(c.pick("Wie hoch ist der Rechnungsbetrag?", "Was muss ich insgesamt bezahlen?",
                        "Wie viel kostet das inklusive Mehrwertsteuer?"), "de", "bruttobetrag", brutto),
        Question(c.pick("By when do I have to pay this invoice?", "When is this bill due?",
                        "What is the payment deadline?"), "en", "faelligkeitsdatum", faellig.isoformat()),
        Question(c.pick("Auf welches Konto (IBAN) soll ich überweisen?", "Wohin soll ich das Geld überweisen?"),
                 "de", "iban", iban),
    ]
    trap = c.pick("What is the order number of my purchase?", "Wie hoch ist die Mahngebühr?")
    questions.append(Question(trap, "de" if trap.startswith("Wie") else "en", None))
    if hard:
        vat_q = c.h.choice(["How much VAT is on this invoice?", "Wie viel Umsatzsteuer ist enthalten?"])
        questions.insert(3, Question(vat_q, "en" if vat_q.startswith("How") else "de", "ust_betrag", ust))
    return SynthDoc(doc_id, DocType.RECHNUNG, f"Rechnung {nr}", story, fields, questions)


# -------------------------------------------------------------------------- contract
VERTRAGSARTEN = [
    # (kind, name of the parties, monthly price range, min. term options, notice options)
    ("Mobilfunkvertrag", ("Anbieter", "Kunde"), (9.99, 49.99), [24, 12, 24], [(1, "Monate"), (3, "Monate")]),
    ("Mitgliedschaftsvertrag Fitnessstudio", ("Studio", "Mitglied"), (19.9, 69.9), [12, 24, 6], [(4, "Wochen"), (1, "Monate")]),
    ("Stromliefervertrag", ("Lieferant", "Kunde"), (45, 140), [12, 12, 24], [(4, "Wochen"), (6, "Wochen")]),
    ("Mietvertrag über Wohnraum", ("Vermieter", "Mieter"), (480, 1450), [None], [(3, "Monate")]),
]


def _frist(wert: int, einheit: str, style: str = "words") -> str:
    """Notice period as German contracts write it: 'drei Monaten', '3 Monaten', 'drei (3) Monaten'."""
    wort = {1: "einem" if einheit == "Monate" else "einer", 3: "drei", 4: "vier", 6: "sechs"}.get(wert, str(wert))
    zahl = {"words": wort, "digits": str(wert), "both": f"{wort} ({wert})"}[style]
    if einheit == "Monate":
        return f"{zahl} {'Monat' if wert == 1 else 'Monaten'}"
    return f"{zahl} {'Woche' if wert == 1 else einheit}"


def _nominativ(text: str) -> str:
    """'zwei Jahren' -> 'zwei Jahre', 'einem Jahr' -> 'ein Jahr', '24 Monaten' -> '24 Monate'."""
    text = text.replace("einem Jahr", "ein Jahr")
    return text[:-1] if text.endswith(("Jahren", "Monaten")) else text


def _laufzeit(monate: int, style: str) -> str:
    """'24 Monaten', or in years when it divides: 'zwei Jahren', 'einem Jahr'."""
    if style == "years" and monate % 12 == 0:
        jahre = monate // 12
        if jahre == 1:
            return "einem Jahr"
        return f"{ {2: 'zwei', 3: 'drei'}.get(jahre, str(jahre))} Jahren"
    return f"{monate} Monaten"


def vertrag(doc_id: str, seed: int, hard: bool = False) -> SynthDoc:
    c = _Ctx(seed, hard)
    m = c.money
    art, (rolle_a, rolle_k), (lo, hi), laufzeiten, fristen = c.r.choice(VERTRAGSARTEN)
    miete = art.startswith("Mietvertrag")
    anbieter = c.fake.name() if miete else c.firma()
    kunde = c.fake.name()
    a_str, a_ort = c.adresse()
    k_str, k_ort = c.adresse()
    beginn = date(2026, c.r.randint(1, 12), 1)
    unterschrift = beginn - timedelta(days=c.r.randint(7, 40))
    laufzeit = c.r.choice(laufzeiten)
    f_wert, f_einheit = c.r.choice(fristen)
    betrag = round(c.r.uniform(lo, hi), 2)
    vnr = f"V-{c.r.randint(100000, 999999)}"

    story = [P(art, TITLE), P(f"Vertragsnummer: {vnr}"), Spacer(1, 6 * mm), P("zwischen", BOLD),
             P(f"{anbieter}, {a_str}, {a_ort}"), P(f"– nachfolgend „{rolle_a}“ genannt –"), Spacer(1, 3 * mm),
             P("und", BOLD), P(f"{kunde}, {k_str}, {k_ort}"), P(f"– nachfolgend „{rolle_k}“ genannt –"),
             Spacer(1, 6 * mm)]

    gegenstand = {
        "Mobilfunkvertrag": "Der Anbieter stellt dem Kunden einen Mobilfunkanschluss mit Telefon-, SMS- und Datenflatrate im Tarif „Smart XL“ zur Verfügung.",
        "Mitgliedschaftsvertrag Fitnessstudio": "Das Mitglied ist berechtigt, die Trainingsflächen und Kurse des Studios während der Öffnungszeiten zu nutzen.",
        "Stromliefervertrag": "Der Lieferant beliefert den Kunden an der oben genannten Lieferadresse mit elektrischer Energie aus 100 % erneuerbaren Quellen.",
        "Mietvertrag über Wohnraum": f"Der Vermieter vermietet dem Mieter die Wohnung im {c.r.randint(1, 4)}. Obergeschoss, bestehend aus {c.r.randint(2, 4)} Zimmern, Küche und Bad, zu Wohnzwecken.",
    }[art]
    story += [P("§ 1 Vertragsgegenstand", BOLD), P(gegenstand), Spacer(1, 3 * mm)]

    frist_text = _frist(f_wert, f_einheit, c.pick("words", "digits", "both"))
    lz_text = _laufzeit(laufzeit, c.pick("months", "years", "years")) if laufzeit else None
    beginn_text = c.d(beginn)
    if laufzeit:
        if c.pick(True, False):
            lauf_satz = f"Der Vertrag beginnt am {beginn_text} und hat eine Mindestlaufzeit von {lz_text}."
            beginn_quote = f"Der Vertrag beginnt am {beginn_text}"
            lz_quote = f"Mindestlaufzeit von {lz_text}"
        else:
            lauf_satz = f"Vertragsbeginn ist der {beginn_text}. Die Mindestvertragslaufzeit beträgt {_nominativ(lz_text)}."
            beginn_quote = f"Vertragsbeginn ist der {beginn_text}"
            lz_quote = lauf_satz.split(". ")[1].rstrip(".")
        verl = "Wird der Vertrag nicht fristgerecht gekündigt, verlängert er sich auf unbestimmte Zeit und ist danach jederzeit mit einer Frist von einem Monat kündbar."
        kuend_satz = f"Der Vertrag kann mit einer Frist von {frist_text} zum Ende der Mindestlaufzeit gekündigt werden."
    else:
        lauf_satz = f"Das Mietverhältnis beginnt am {beginn_text} und läuft auf unbestimmte Zeit."
        beginn_quote = f"Das Mietverhältnis beginnt am {beginn_text}"
        lz_quote = None
        verl = "Das Recht zur außerordentlichen fristlosen Kündigung aus wichtigem Grund bleibt unberührt."
        kuend_satz = f"Der Mieter kann das Mietverhältnis mit einer Frist von {frist_text} zum Monatsende kündigen."
    kuend_in_2 = hard and c.h.random() < 0.4  # "§ 2 Laufzeit und Kündigung" instead of a separate § 7
    if kuend_in_2:
        story += [P("§ 2 Laufzeit und Kündigung", BOLD), P(lauf_satz), P(kuend_satz), P(verl), Spacer(1, 3 * mm)]
    else:
        story += [P("§ 2 Beginn und Laufzeit", BOLD), P(lauf_satz), Spacer(1, 3 * mm)]

    if miete:
        kaution = round(betrag * 3, -1)
        nk = round(c.r.uniform(120, 260), 2)
        geld_satz = c.pick(f"Die monatliche Miete beträgt {m(betrag)} zuzüglich einer Vorauszahlung auf die Betriebskosten von {m(nk)}.",
                           f"Die Nettokaltmiete beträgt monatlich {m(betrag)} zuzüglich einer Vorauszahlung auf die Betriebskosten von {m(nk)}.")
        betrag_quote = geld_satz.split(" zuzüglich")[0]
        extra = f"Der Mieter leistet eine Mietsicherheit (Kaution) in Höhe von {m(kaution)}."
        if hard:  # the warm rent is printed too, and is the wrong answer for "Kaltmiete"
            extra = f"Die monatliche Gesamtmiete beträgt somit {m(round(betrag + nk, 2))}. " + extra
        frage_betrag = c.pick("Wie hoch ist die monatliche Kaltmiete?", "Wie viel Kaltmiete zahle ich im Monat?")
    else:
        geld_satz = c.pick(f"Das monatliche Entgelt beträgt {m(betrag)} und wird jeweils zum Monatsanfang per Lastschrift eingezogen.",
                           f"Die Grundgebühr beträgt {m(betrag)} pro Monat und wird jeweils zum Monatsanfang per Lastschrift eingezogen.")
        betrag_quote = geld_satz.split(" und ")[0]
        extra = f"Für die Einrichtung wird einmalig eine Gebühr von {m(round(c.r.uniform(19, 59), 2))} berechnet."
        frage_betrag = c.pick("Wie viel muss ich jeden Monat bezahlen?", "Was kostet der Vertrag monatlich?")
    story += [P("§ 3 Entgelt", BOLD), P(geld_satz), P(extra), Spacer(1, 3 * mm)]
    pflichten = [
        "Beide Vertragsparteien verpflichten sich, Änderungen ihrer Anschrift oder Bankverbindung unverzüglich mitzuteilen.",
        "Der Kunde ist verpflichtet, die überlassenen Leistungen sachgemäß und nur im Rahmen dieses Vertrages zu nutzen.",
        "Störungen und Mängel sind dem Vertragspartner unverzüglich in Textform anzuzeigen.",
        "Eine Überlassung an Dritte ist nur mit vorheriger Zustimmung in Textform zulässig.",
        "Rücklastschriften, die der Kunde zu vertreten hat, werden mit den tatsächlich entstandenen Bankgebühren berechnet.",
        "Der Anbieter ist berechtigt, sich zur Erfüllung seiner Pflichten Dritter zu bedienen.",
        "Wartungsarbeiten werden nach Möglichkeit mit einer Vorankündigung von sieben Tagen durchgeführt.",
        "Mündliche Nebenabreden bestehen nicht.",
        "Der Kunde stellt sicher, dass die von ihm angegebenen Kontaktdaten aktuell und erreichbar sind.",
        "Zahlungen gelten erst mit Gutschrift auf dem Konto des Empfängers als geleistet.",
    ]
    if c.r.random() < 0.6:  # many contracts start the general terms on a new page
        story.append(PageBreak())
    story += [P("§ 4 Pflichten der Vertragsparteien", BOLD)]
    story += [P(f"({i + 1}) {t}") for i, t in enumerate(c.r.sample(pflichten, c.r.randint(3, 10)))]
    story += [Spacer(1, 3 * mm)]

    filler = [
        ("§ 5 Haftung", "Die Haftung für leicht fahrlässig verursachte Schäden ist ausgeschlossen, soweit keine wesentlichen Vertragspflichten verletzt werden. Die Haftung für Schäden aus der Verletzung des Lebens, des Körpers oder der Gesundheit bleibt unberührt."),
        ("§ 6 Datenschutz", "Personenbezogene Daten werden ausschließlich zur Durchführung dieses Vertrages verarbeitet. Rechtsgrundlage ist Art. 6 Abs. 1 lit. b DSGVO. Weitere Informationen enthält die beigefügte Datenschutzerklärung."),
        ("§ 8 Änderungen", "Änderungen und Ergänzungen dieses Vertrages bedürfen der Textform. Preisänderungen werden mindestens sechs Wochen vor ihrem Wirksamwerden mitgeteilt; in diesem Fall besteht ein Sonderkündigungsrecht."),
        ("§ 9 Schlussbestimmungen", "Sollte eine Bestimmung dieses Vertrages unwirksam sein, bleibt die Wirksamkeit der übrigen Bestimmungen unberührt. Es gilt das Recht der Bundesrepublik Deutschland."),
    ]
    kuendigung = [P("§ 7 Kündigung", BOLD), P(kuend_satz), P(verl), P("Die Kündigung bedarf der Textform."), Spacer(1, 3 * mm)]
    for i, (head, text) in enumerate(filler):
        if i == 2 and not kuend_in_2:  # the notice clause sits after Haftung and Datenschutz, often on page 2
            story += kuendigung
        story += [P(head, BOLD), P(text), Spacer(1, 3 * mm)]
    story += [Spacer(1, 8 * mm), P(f"{c.ort()}, den {c.d(unterschrift)}"), Spacer(1, 10 * mm),
              P(f"________________________          ________________________"),
              P(f"{rolle_a}                                             {rolle_k}"), Spacer(1, 6 * mm), P(FOOTER, SMALL)]

    fields = {
        "vertragsart": (art, art),
        "anbieter": (anbieter, f"{anbieter}, {a_str}"),
        "kunde": (kunde, f"{kunde}, {k_str}"),
        "vertragsbeginn": (beginn.isoformat(), beginn_quote),
        "mindestlaufzeit_monate": (laufzeit, lz_quote),
        "kuendigungsfrist_wert": (f_wert, kuend_satz),
        "kuendigungsfrist_einheit": (f_einheit, kuend_satz),
        "monatlicher_betrag": (betrag, betrag_quote),
    }
    questions = [
        Question(c.pick("Wann beginnt der Vertrag?", "Ab wann gilt der Vertrag?"), "de", "vertragsbeginn", beginn.isoformat()),
        Question(c.pick("What is the notice period for cancelling?", "How much notice do I have to give to cancel?"),
                 "en", "kuendigungsfrist_wert", f_wert),
        Question(frage_betrag, "de", "monatlicher_betrag", betrag),
        Question(c.pick("Is there a penalty fee for late payment in this contract?", "Does the contract include a free trial period?"),
                 "en", None),
    ]
    if hard and laufzeit:
        questions.insert(3, Question("How many months is the minimum term?", "en", "mindestlaufzeit_monate", laufzeit))
    return SynthDoc(doc_id, DocType.VERTRAG, f"{art} {vnr}", story, fields, questions)


# ------------------------------------------------------------------ authority letter
def behoerdenbrief(doc_id: str, seed: int, hard: bool = False) -> SynthDoc:
    c = _Ctx(seed, hard)
    m = c.money
    ort = c.ort()
    empf = c.fake.name()
    e_str, _ = c.adresse()
    e_ort = f"{c.plz()} {ort}"
    datum_brief = c.datum_in(date(2026, 1, 10), 320)
    frist = datum_brief + timedelta(days=c.r.choice([14, 21, 28, 30]))
    sachb = c.fake.last_name()
    kind = c.r.choice(["hundesteuer", "bussgeld", "auslaender", "einkommensteuer"])
    betrag = None
    rechtsbehelf = True
    fd = c.d(frist)
    bis = c.pick("bis zum", "bis spätestens", "spätestens bis zum")

    if kind == "hundesteuer":
        behoerde = f"Stadt {ort} – Steueramt"
        az = f"HSt-{c.r.randint(100, 999)}/{datum_brief.year}"
        betreff = f"Bescheid über die Festsetzung der Hundesteuer für das Jahr {datum_brief.year + 1}"
        betrag = c.r.choice([96.0, 108.0, 120.0, 150.0, 180.0])
        inhalt = [f"für das Halten Ihres Hundes wird die Hundesteuer für das Jahr {datum_brief.year + 1} auf {m(betrag)} festgesetzt.",
                  f"Der Betrag ist {bis} {fd} auf das unten genannte Konto der Stadtkasse zu überweisen.",
                  "Bitte geben Sie bei der Zahlung unbedingt das Aktenzeichen an."]
        if hard:
            inhalt.insert(1, f"Für einen Zweithund würde der Steuersatz {m(betrag * 1.5)} jährlich betragen.")
        frist_quote = f"{bis} {fd}"
        handlung = "zahlen"
    elif kind == "bussgeld":
        behoerde = f"Landkreis {ort} – Bußgeldstelle"
        az = f"{c.r.randint(100, 999)}.{c.r.randint(100000, 999999)}.{c.r.randint(1, 9)}"
        tatdatum = datum_brief - timedelta(days=c.r.randint(10, 40))
        kmh = c.r.randint(11, 15)
        betrag = c.r.choice([30.0, 40.0, 50.0])  # invented amounts, not the real fine catalogue
        betreff = "Anhörung im Bußgeldverfahren wegen Überschreitung der zulässigen Höchstgeschwindigkeit"
        inhalt = [f"Ihnen wird vorgeworfen, am {c.d(tatdatum)} um {c.r.randint(7, 21)}:{c.r.randint(10, 59)} Uhr innerhalb geschlossener Ortschaft die zulässige Höchstgeschwindigkeit um {kmh} km/h überschritten zu haben.",
                  f"Für diese Ordnungswidrigkeit ist ein Verwarnungsgeld von {m(betrag)} vorgesehen.",
                  f"Sie haben Gelegenheit, sich {bis} {fd} zu dem Vorwurf zu äußern. Äußern Sie sich nicht, wird nach Aktenlage entschieden."]
        if hard:
            inhalt.insert(2, f"Hinzu kommen im Fall eines Bußgeldbescheids Gebühren und Auslagen von mindestens {m(28.5)}.")
        frist_quote = f"{bis} {fd}"
        handlung = "mich äußern"
        rechtsbehelf = False
    elif kind == "auslaender":
        behoerde = f"Stadt {ort} – Ausländerbehörde"
        az = f"ABH-{c.r.randint(10000, 99999)}"
        ablauf = frist + timedelta(days=c.r.randint(30, 90))
        betreff = "Verlängerung Ihrer Aufenthaltserlaubnis – Anforderung von Unterlagen"
        fd = c.d(frist) if hard else datum_lang(frist)
        inhalt = [f"Ihre Aufenthaltserlaubnis ist gültig bis {c.d(ablauf)}. Für die Bearbeitung Ihres Antrags auf Verlängerung benötigen wir noch folgende Unterlagen:",
                  "– aktueller Arbeitsvertrag und die letzten drei Gehaltsabrechnungen",
                  "– Nachweis über ausreichenden Krankenversicherungsschutz",
                  "– aktueller Mietvertrag oder Wohnungsgeberbestätigung",
                  f"Bitte reichen Sie die Unterlagen spätestens am {fd} ein. Andernfalls kann über Ihren Antrag nur nach Aktenlage entschieden werden."]
        frist_quote = f"spätestens am {fd}"
        handlung = "Unterlagen einreichen"
        rechtsbehelf = False
    else:
        behoerde = f"Finanzamt {ort}"
        az = f"{c.r.randint(10, 99)}/{c.r.randint(100, 999)}/{c.r.randint(10000, 99999)}"
        jahr = datum_brief.year - 1
        betrag = round(c.r.uniform(80, 2400), 2)
        erstattung_vj = round(c.r.uniform(100, 900), 2)
        betreff = f"Bescheid für {jahr} über Einkommensteuer"
        inhalt = [f"die Einkommensteuer für das Kalenderjahr {jahr} wird festgesetzt. Nach Anrechnung der einbehaltenen Lohnsteuer ergibt sich eine Nachzahlung.",
                  f"Im Vorjahr ergab sich eine Erstattung von {m(erstattung_vj)}; diese ist bereits verrechnet.",
                  f"Bitte zahlen Sie den Betrag von {m(betrag)} spätestens am {fd}.",
                  "Steuernummer bitte bei jeder Zahlung angeben."]
        if hard:  # the assessed tax and the withheld tax are printed too; only the difference is owed
            lohnsteuer = round(c.h.uniform(3000, 12000), 2)
            inhalt.insert(1, f"Festgesetzte Einkommensteuer: {m(round(lohnsteuer + betrag, 2))} · "
                             f"anzurechnende Lohnsteuer: {m(lohnsteuer)}")
        frist_quote = f"spätestens am {fd}"
        handlung = "zahlen"

    az_label = "Steuernummer:" if kind == "einkommensteuer" else c.pick(
        "Aktenzeichen:", "Az.:", "Geschäftszeichen:", "Unser Zeichen:")
    absender = [P(behoerde, BOLD), P(f"{c.fake.street_address()} · {c.plz()} {ort}")]
    meta = [(az_label, az)]
    if hard and c.h.random() < 0.5:  # the citizen's own reference, which is not the authority's file number
        meta.insert(0, ("Ihr Zeichen:", f"{c.fake.last_name()[:3].upper()}/{c.h.randint(1, 99)}"))
    if hard and c.h.random() < 0.4:
        meta.insert(0, ("Ihr Schreiben vom:", c.d(datum_brief - timedelta(days=c.h.randint(5, 30)))))
    meta += [("Sachbearbeitung:", f"Frau/Herr {sachb}"), ("Telefon:", f"0{c.r.randint(100, 999)} {c.r.randint(10000, 99999)}")]
    date_line = hard and c.h.random() < 0.5  # "Musterstadt, 3. März 2026" above the subject
    if date_line:
        datum_quote = c.h.choice([f"{ort}, den {c.d(datum_brief)}", f"{ort}, {c.d(datum_brief)}"])
    else:
        datum_quote = f"Datum: {c.d(datum_brief)}"
        meta.append(("Datum:", c.d(datum_brief)))
    story = absender + [Spacer(1, 8 * mm), P(empf), P(e_str), P(e_ort), Spacer(1, 8 * mm), kv_table(meta), Spacer(1, 6 * mm)]
    if date_line:
        story += [P(datum_quote), Spacer(1, 3 * mm)]
    story += [P(betreff, BOLD), Spacer(1, 3 * mm), P(f"Sehr geehrte/r {empf},")]
    story += [P(t) for t in inhalt]
    if betrag is not None:
        story += [Spacer(1, 3 * mm), P(f"Bankverbindung der Kasse: IBAN {iban_print(c.iban())}")]
        if hard and c.h.random() < 0.6:
            story.append(P(f"Kassenzeichen: {c.h.randint(1, 9)}.{c.h.randint(1000, 9999)}.{c.h.randint(100000, 999999)}.{c.h.randint(1, 9)}"))
    if rechtsbehelf:
        story += [Spacer(1, 4 * mm), P("Rechtsbehelfsbelehrung", BOLD),
                  P(("Gegen diesen Bescheid kann innerhalb eines Monats nach Bekanntgabe Einspruch beim Finanzamt eingelegt werden."
                     if kind == "einkommensteuer" else
                     f"Gegen diesen Bescheid kann innerhalb eines Monats nach Bekanntgabe Widerspruch erhoben werden. Der Widerspruch ist schriftlich oder zur Niederschrift bei der Stadt {ort} einzulegen.")),
                  P("Die Einlegung eines Rechtsbehelfs hat keine aufschiebende Wirkung; der festgesetzte Betrag ist trotzdem fristgerecht zu zahlen.")]
    story += [Spacer(1, 4 * mm), P("Mit freundlichen Grüßen"), P("Im Auftrag"), P(sachb), Spacer(1, 8 * mm),
              P("Öffnungszeiten: Mo–Fr 8:00–12:00 Uhr, Do zusätzlich 14:00–18:00 Uhr", SMALL), P(FOOTER, SMALL)]

    fields = {
        "behoerde": (behoerde, behoerde),
        "aktenzeichen": (az, f"{az_label} {az}"),
        "bescheiddatum": (datum_brief.isoformat(), datum_quote),
        "betreff": (betreff, betreff),
        "frist": (frist.isoformat(), frist_quote),
        "betrag": (betrag, m(betrag) if betrag is not None else None),
        "empfaenger": (empf, empf),
    }
    questions = [
        Question(c.pick(f"Bis wann muss ich {handlung}?", "Welche Frist habe ich?"), "de", "frist", frist.isoformat()),
        Question(c.pick("What is the file reference number of this letter?", "Which reference number should I quote when I reply?"),
                 "en", "aktenzeichen", az),
        Question(c.pick("Which authority sent this letter?", "Who sent me this letter?"), "en", "behoerde", behoerde),
    ]
    trap = c.pick("Wie lautet meine Steuer-Identifikationsnummer?", "Can I pay this in instalments?")
    questions.append(Question(trap, "en" if trap.startswith("Can") else "de", None))
    if betrag is not None:
        questions.insert(1, Question(c.pick("Wie viel muss ich bezahlen?", "Welchen Betrag soll ich überweisen?"),
                                     "de", "betrag", betrag))
    return SynthDoc(doc_id, DocType.BEHOERDENBRIEF, betreff, story, fields, questions)


BUILDERS = {DocType.RECHNUNG: rechnung, DocType.VERTRAG: vertrag, DocType.BEHOERDENBRIEF: behoerdenbrief}
