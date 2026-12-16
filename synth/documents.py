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


class _Ctx:
    """Random sources for one document: a seeded `random` and a seeded Faker."""

    def __init__(self, seed: int):
        self.r = random.Random(seed)
        self.fake = Faker("de_DE")
        self.fake.seed_instance(seed)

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


def rechnung(doc_id: str, seed: int) -> SynthDoc:
    c = _Ctx(seed)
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
    nr = f"RE-{rdatum.year}-{c.r.randint(1000, 99999)}"
    kdnr = f"K{c.r.randint(10000, 99999)}"

    satz = c.r.choice([19, 19, 19, 7])
    pool = [l for l in LEISTUNGEN if l[2] == satz]
    items = []
    for _ in range(c.r.randint(1, 5)):
        desc, (lo, hi), _ = c.r.choice(pool)
        menge = c.r.randint(1, 4)
        preis = round(c.r.uniform(lo, hi), 2)
        items.append((desc, menge, preis, round(menge * preis, 2)))
    netto = round(sum(i[3] for i in items), 2)
    ust = round(netto * satz / 100, 2)
    brutto = round(netto + ust, 2)

    story = [
        P(firma, BOLD), P(f"{f_str} · {f_ort}"), P(f"USt-IdNr.: {ust_id}"), Spacer(1, 8 * mm),
        P(kunde), P(k_str), P(k_ort), Spacer(1, 10 * mm),
        P("Rechnung", TITLE),
        kv_table([("Rechnungsnummer:", nr), ("Rechnungsdatum:", datum(rdatum)), ("Kundennummer:", kdnr),
                  ("Leistungszeitraum:", f"{datum(leistung_von)} bis {datum(leistung_bis)}")]),
        Spacer(1, 6 * mm),
        P(f"Sehr geehrte Damen und Herren, für unsere Leistungen erlauben wir uns, Ihnen folgende Positionen in Rechnung zu stellen:"),
        Spacer(1, 4 * mm),
    ]
    rows = [["Pos.", "Beschreibung", "Menge", "Einzelpreis", "Gesamt"]]
    rows += [[str(i + 1), P(d), str(m), euro(p), euro(g)] for i, (d, m, p, g) in enumerate(items)]
    t = Table(rows, colWidths=[12 * mm, 80 * mm, 15 * mm, 28 * mm, 28 * mm], hAlign="LEFT")
    t.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black), ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t, Spacer(1, 4 * mm)]
    story += [kv_table([("Nettobetrag:", euro(netto)), (f"zzgl. {satz} % USt:", euro(ust)),
                        ("Rechnungsbetrag:", euro(brutto))], col1=60 * mm), Spacer(1, 6 * mm)]
    story += [P(f"Bitte überweisen Sie den Rechnungsbetrag ohne Abzug innerhalb von {ziel} Tagen."),
              P(f"Zahlbar bis: {datum(faellig)}"),
              P(f"Bankverbindung: IBAN {iban_print(iban)} · BIC {c.fake.swift(length=11)}"),
              P(f"Verwendungszweck: {nr}"), Spacer(1, 10 * mm),
              P(f"Geschäftsführung: {c.fake.name()} · Amtsgericht {c.ort()} HRB {c.r.randint(1000, 99999)}", SMALL),
              P(FOOTER, SMALL)]

    fields = {
        "rechnungsnummer": (nr, f"Rechnungsnummer: {nr}"),
        "rechnungsdatum": (rdatum.isoformat(), f"Rechnungsdatum: {datum(rdatum)}"),
        "absender": (firma, firma),
        "empfaenger": (kunde, kunde),
        "nettobetrag": (netto, f"Nettobetrag: {euro(netto)}"),
        "ust_satz": (satz, f"zzgl. {satz} % USt:"),
        "ust_betrag": (ust, f"zzgl. {satz} % USt: {euro(ust)}"),
        "bruttobetrag": (brutto, f"Rechnungsbetrag: {euro(brutto)}"),
        "iban": (iban, f"IBAN {iban_print(iban)}"),
        "faelligkeitsdatum": (faellig.isoformat(), f"Zahlbar bis: {datum(faellig)}"),
        "ust_idnr": (ust_id, f"USt-IdNr.: {ust_id}"),
    }
    questions = [
        Question("Wie hoch ist der Rechnungsbetrag?", "de", "bruttobetrag", brutto),
        Question("By when do I have to pay this invoice?", "en", "faelligkeitsdatum", faellig.isoformat()),
        Question("Auf welches Konto (IBAN) soll ich überweisen?", "de", "iban", iban),
        Question("What is the order number of my purchase?", "en", None),
    ]
    return SynthDoc(doc_id, DocType.RECHNUNG, f"Rechnung {nr}", story, fields, questions)


# -------------------------------------------------------------------------- contract
VERTRAGSARTEN = [
    # (kind, name of the parties, monthly price range, min. term options, notice options)
    ("Mobilfunkvertrag", ("Anbieter", "Kunde"), (9.99, 49.99), [24, 12, 24], [(1, "Monate"), (3, "Monate")]),
    ("Mitgliedschaftsvertrag Fitnessstudio", ("Studio", "Mitglied"), (19.9, 69.9), [12, 24, 6], [(4, "Wochen"), (1, "Monate")]),
    ("Stromliefervertrag", ("Lieferant", "Kunde"), (45, 140), [12, 12, 24], [(4, "Wochen"), (6, "Wochen")]),
    ("Mietvertrag über Wohnraum", ("Vermieter", "Mieter"), (480, 1450), [None], [(3, "Monate")]),
]


def _frist(wert: int, einheit: str) -> str:
    if einheit == "Monate" and wert == 1:
        return "einem Monat"
    zahl = {1: "einer", 3: "drei", 4: "vier", 6: "sechs"}.get(wert, str(wert))
    return f"{zahl} {einheit}" if einheit != "Monate" else f"{zahl} Monaten"


def vertrag(doc_id: str, seed: int) -> SynthDoc:
    c = _Ctx(seed)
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

    if laufzeit:
        lauf_satz = f"Der Vertrag beginnt am {datum(beginn)} und hat eine Mindestlaufzeit von {laufzeit} Monaten."
        verl = "Wird der Vertrag nicht fristgerecht gekündigt, verlängert er sich auf unbestimmte Zeit und ist danach jederzeit mit einer Frist von einem Monat kündbar."
        kuend_satz = f"Der Vertrag kann mit einer Frist von {_frist(f_wert, f_einheit)} zum Ende der Mindestlaufzeit gekündigt werden."
    else:
        lauf_satz = f"Das Mietverhältnis beginnt am {datum(beginn)} und läuft auf unbestimmte Zeit."
        verl = "Das Recht zur außerordentlichen fristlosen Kündigung aus wichtigem Grund bleibt unberührt."
        kuend_satz = f"Der Mieter kann das Mietverhältnis mit einer Frist von {_frist(f_wert, f_einheit)} zum Monatsende kündigen."
    story += [P("§ 2 Beginn und Laufzeit", BOLD), P(lauf_satz), Spacer(1, 3 * mm)]

    if miete:
        kaution = round(betrag * 3, -1)
        nk = round(c.r.uniform(120, 260), 2)
        geld_satz = f"Die monatliche Miete beträgt {euro(betrag)} zuzüglich einer Vorauszahlung auf die Betriebskosten von {euro(nk)}."
        extra = f"Der Mieter leistet eine Mietsicherheit (Kaution) in Höhe von {euro(kaution)}."
        frage_betrag = "Wie hoch ist die monatliche Kaltmiete?"
    else:
        geld_satz = f"Das monatliche Entgelt beträgt {euro(betrag)} und wird jeweils zum Monatsanfang per Lastschrift eingezogen."
        extra = f"Für die Einrichtung wird einmalig eine Gebühr von {euro(round(c.r.uniform(19, 59), 2))} berechnet."
        frage_betrag = "Wie viel muss ich jeden Monat bezahlen?"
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
        if i == 2:  # the notice clause sits after Haftung and Datenschutz, often on page 2
            story += kuendigung
        story += [P(head, BOLD), P(text), Spacer(1, 3 * mm)]
    story += [Spacer(1, 8 * mm), P(f"{c.ort()}, den {datum(unterschrift)}"), Spacer(1, 10 * mm),
              P(f"________________________          ________________________"),
              P(f"{rolle_a}                                             {rolle_k}"), Spacer(1, 6 * mm), P(FOOTER, SMALL)]

    fields = {
        "vertragsart": (art, art),
        "anbieter": (anbieter, f"{anbieter}, {a_str}"),
        "kunde": (kunde, f"{kunde}, {k_str}"),
        "vertragsbeginn": (beginn.isoformat(), lauf_satz.split(" und ")[0]),
        "mindestlaufzeit_monate": (laufzeit, f"Mindestlaufzeit von {laufzeit} Monaten" if laufzeit else None),
        "kuendigungsfrist_wert": (f_wert, kuend_satz),
        "kuendigungsfrist_einheit": (f_einheit, kuend_satz),
        "monatlicher_betrag": (betrag, geld_satz.split(" und ")[0].split(" zuzüglich")[0]),
    }
    questions = [
        Question("Wann beginnt der Vertrag?", "de", "vertragsbeginn", beginn.isoformat()),
        Question("What is the notice period for cancelling?", "en", "kuendigungsfrist_wert", f_wert),
        Question(frage_betrag, "de", "monatlicher_betrag", betrag),
        Question("Is there a penalty fee for late payment in this contract?", "en", None),
    ]
    return SynthDoc(doc_id, DocType.VERTRAG, f"{art} {vnr}", story, fields, questions)


# ------------------------------------------------------------------ authority letter
def behoerdenbrief(doc_id: str, seed: int) -> SynthDoc:
    c = _Ctx(seed)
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

    if kind == "hundesteuer":
        behoerde = f"Stadt {ort} – Steueramt"
        az = f"HSt-{c.r.randint(100, 999)}/{datum_brief.year}"
        betreff = f"Bescheid über die Festsetzung der Hundesteuer für das Jahr {datum_brief.year + 1}"
        betrag = c.r.choice([96.0, 108.0, 120.0, 150.0, 180.0])
        inhalt = [f"für das Halten Ihres Hundes wird die Hundesteuer für das Jahr {datum_brief.year + 1} auf {euro(betrag)} festgesetzt.",
                  f"Der Betrag ist bis zum {datum(frist)} auf das unten genannte Konto der Stadtkasse zu überweisen.",
                  "Bitte geben Sie bei der Zahlung unbedingt das Aktenzeichen an."]
        frist_quote = f"bis zum {datum(frist)}"
        handlung = "zahlen"
    elif kind == "bussgeld":
        behoerde = f"Landkreis {ort} – Bußgeldstelle"
        az = f"{c.r.randint(100, 999)}.{c.r.randint(100000, 999999)}.{c.r.randint(1, 9)}"
        tatdatum = datum_brief - timedelta(days=c.r.randint(10, 40))
        kmh = c.r.randint(11, 15)
        betrag = c.r.choice([30.0, 40.0, 50.0])  # invented amounts, not the real fine catalogue
        betreff = "Anhörung im Bußgeldverfahren wegen Überschreitung der zulässigen Höchstgeschwindigkeit"
        inhalt = [f"Ihnen wird vorgeworfen, am {datum(tatdatum)} um {c.r.randint(7, 21)}:{c.r.randint(10, 59)} Uhr innerhalb geschlossener Ortschaft die zulässige Höchstgeschwindigkeit um {kmh} km/h überschritten zu haben.",
                  f"Für diese Ordnungswidrigkeit ist ein Verwarnungsgeld von {euro(betrag)} vorgesehen.",
                  f"Sie haben Gelegenheit, sich bis zum {datum(frist)} zu dem Vorwurf zu äußern. Äußern Sie sich nicht, wird nach Aktenlage entschieden."]
        frist_quote = f"bis zum {datum(frist)}"
        handlung = "mich äußern"
        rechtsbehelf = False
    elif kind == "auslaender":
        behoerde = f"Stadt {ort} – Ausländerbehörde"
        az = f"ABH-{c.r.randint(10000, 99999)}"
        ablauf = frist + timedelta(days=c.r.randint(30, 90))
        betreff = "Verlängerung Ihrer Aufenthaltserlaubnis – Anforderung von Unterlagen"
        inhalt = [f"Ihre Aufenthaltserlaubnis ist gültig bis {datum(ablauf)}. Für die Bearbeitung Ihres Antrags auf Verlängerung benötigen wir noch folgende Unterlagen:",
                  "– aktueller Arbeitsvertrag und die letzten drei Gehaltsabrechnungen",
                  "– Nachweis über ausreichenden Krankenversicherungsschutz",
                  "– aktueller Mietvertrag oder Wohnungsgeberbestätigung",
                  f"Bitte reichen Sie die Unterlagen spätestens am {datum_lang(frist)} ein. Andernfalls kann über Ihren Antrag nur nach Aktenlage entschieden werden."]
        frist_quote = f"spätestens am {datum_lang(frist)}"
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
                  f"Im Vorjahr ergab sich eine Erstattung von {euro(erstattung_vj)}; diese ist bereits verrechnet.",
                  f"Bitte zahlen Sie den Betrag von {euro(betrag)} spätestens am {datum(frist)}.",
                  "Steuernummer bitte bei jeder Zahlung angeben."]
        frist_quote = f"spätestens am {datum(frist)}"
        handlung = "zahlen"

    story = [P(behoerde, BOLD), P(f"{c.fake.street_address()} · {c.plz()} {ort}"), Spacer(1, 8 * mm),
             P(empf), P(e_str), P(e_ort), Spacer(1, 8 * mm),
             kv_table([("Aktenzeichen:" if kind != "einkommensteuer" else "Steuernummer:", az),
                       ("Sachbearbeitung:", f"Frau/Herr {sachb}"), ("Telefon:", f"0{c.r.randint(100, 999)} {c.r.randint(10000, 99999)}"),
                       ("Datum:", datum(datum_brief))]),
             Spacer(1, 6 * mm), P(betreff, BOLD), Spacer(1, 3 * mm), P(f"Sehr geehrte/r {empf},")]
    story += [P(t) for t in inhalt]
    if betrag is not None:
        story += [Spacer(1, 3 * mm), P(f"Bankverbindung der Kasse: IBAN {iban_print(c.iban())}")]
    if rechtsbehelf:
        story += [Spacer(1, 4 * mm), P("Rechtsbehelfsbelehrung", BOLD),
                  P(("Gegen diesen Bescheid kann innerhalb eines Monats nach Bekanntgabe Einspruch beim Finanzamt eingelegt werden."
                     if kind == "einkommensteuer" else
                     f"Gegen diesen Bescheid kann innerhalb eines Monats nach Bekanntgabe Widerspruch erhoben werden. Der Widerspruch ist schriftlich oder zur Niederschrift bei der Stadt {ort} einzulegen.")),
                  P("Die Einlegung eines Rechtsbehelfs hat keine aufschiebende Wirkung; der festgesetzte Betrag ist trotzdem fristgerecht zu zahlen.")]
    story += [Spacer(1, 4 * mm), P("Mit freundlichen Grüßen"), P("Im Auftrag"), P(sachb), Spacer(1, 8 * mm),
              P("Öffnungszeiten: Mo–Fr 8:00–12:00 Uhr, Do zusätzlich 14:00–18:00 Uhr", SMALL), P(FOOTER, SMALL)]

    az_label = "Steuernummer:" if kind == "einkommensteuer" else "Aktenzeichen:"
    fields = {
        "behoerde": (behoerde, behoerde),
        "aktenzeichen": (az, f"{az_label} {az}"),
        "bescheiddatum": (datum_brief.isoformat(), f"Datum: {datum(datum_brief)}"),
        "betreff": (betreff, betreff),
        "frist": (frist.isoformat(), frist_quote),
        "betrag": (betrag, euro(betrag) if betrag is not None else None),
        "empfaenger": (empf, empf),
    }
    questions = [
        Question(f"Bis wann muss ich {handlung}?", "de", "frist", frist.isoformat()),
        Question("What is the file reference number of this letter?", "en", "aktenzeichen", az),
        Question("Which authority sent this letter?", "en", "behoerde", behoerde),
        Question("Wie lautet meine Steuer-Identifikationsnummer?", "de", None),
    ]
    if betrag is not None:
        questions.insert(1, Question("Wie viel muss ich bezahlen?", "de", "betrag", betrag))
    return SynthDoc(doc_id, DocType.BEHOERDENBRIEF, betreff, story, fields, questions)


BUILDERS = {DocType.RECHNUNG: rechnung, DocType.VERTRAG: vertrag, DocType.BEHOERDENBRIEF: behoerdenbrief}
