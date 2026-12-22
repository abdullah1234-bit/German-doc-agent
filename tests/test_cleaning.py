from dokument_assistent.cleaning import clean_text, fix_ocr_errors, normalize_ws


def test_joins_words_broken_by_hyphenation():
    assert clean_text("Die Kündi-\ngungsfrist beträgt") == "Die Kündigungsfrist beträgt"
    assert clean_text("Haus-\n  verwaltung") == "Hausverwaltung"


def test_keeps_german_shortened_compounds():
    # "Miet- und Nebenkosten" is correct German, not a broken word.
    assert clean_text("Miet-\nund Nebenkosten") == "Miet-\nund Nebenkosten"
    assert clean_text("Ein-\noder Ausgang") == "Ein-\noder Ausgang"


def test_keeps_hyphen_before_capital_letter():
    assert clean_text("Rechnungs-\nNummer") == "Rechnungs-\nNummer"


def test_unicode_is_normalized():
    decomposed = "Gebu\u0308hr"   # u + combining diaeresis
    assert clean_text(decomposed) == "Gebühr"


def test_removes_page_numbers_and_extra_spaces():
    assert clean_text("Text\nSeite 1 von 3\nmehr   Text") == "Text\nmehr Text"


def test_paragraph_sign_repair():
    assert fix_ocr_errors("8 3 Entgelt\n$ 4 Haftung") == "§ 3 Entgelt\n§ 4 Haftung"
    assert fix_ocr_errors("8 Stück zu 3 Euro") == "8 Stück zu 3 Euro"


def test_normalize_ws_for_matching():
    assert normalize_ws("Stadt X –\n Steueramt") == "Stadt X - Steueramt"
