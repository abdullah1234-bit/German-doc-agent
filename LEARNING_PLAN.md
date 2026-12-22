# Learning plan

One milestone at a time. Each one ends with something that runs, a pull request, and a few notes here on what you learned.

## Milestone 1: skeleton
- `dokument_assistent/config.py`: settings from environment variables and a local `.env`. Your key never goes into code.
- `.github/workflows/ci.yml`: tests on every push, with no API key and no cost.
- Try it: `pip install -r requirements.txt && pytest -q`

## Milestone 2: synthetic documents
Why fake documents? Real invoices and letters contain personal data (DSGVO), and you cannot share them. Generating them also gives you the **correct answers for free**: the code that writes "Zahlbar bis: 26.03.2026" knows the due date is 2026-03-26. That is your labelled test set.

What to look at:
- `dokument_assistent/schemas.py`: the fields per document type, and their *kind* (date, amount, IBAN...). One file shared by the generator, the extractor and the eval.
- `synth/documents.py`: three builders. Notice the **distractors**: an invoice has a Leistungszeitraum and a Rechnungsdatum besides the due date; a contract has a signing date besides the start date; a tax letter mentions last year's refund. A model that grabs "the first date" fails.
- `synth/generate.py`: renders the PDF, then finds each evidence quote in the finished PDF to record its **page**. Page numbers are what citations point to.
- `synth/scan.py`: turns pages into tilted, blurry, noisy images. Those PDFs have no text, so milestone 3 needs OCR.
- Try it: `python -m synth.generate --per-type 2 --out /tmp/demo` and open the PDFs.
- Exercise: add a fourth letter type to `behoerdenbrief()` (for example a Kita-Gebührenbescheid) and its questions.

## Milestone 3: reading and OCR
- `dokument_assistent/loaders.py`: PyMuPDF reads the text layer. A page with almost no text is a scan, so we render it at 300 dpi and run Tesseract (`deu`). Every page keeps its number and how it was read.
- `dokument_assistent/cleaning.py`: Unicode NFC, joining hyphenated words, but not "Miet- und Nebenkosten", and repairing "§" that OCR reads as "$" or "8".
- `eval/ocr_eval.py`: compares OCR of the fake scans with the true text. **Character error rate** (CER) and **quote recall** (how many answer-key sentences OCR reads exactly).
- Lesson from the numbers: Tesseract's default layout mode split invoice tables into columns ("Nettobetrag:" far away from "2.194,21 €"). CER on invoices was about 25-30%. Switching to `--psm 4` (read each line straight across) brought it under 1%, and overall quote recall rose from 92.6% to 99.6%. Always measure before and after a change.
- Try it: `python -m dokument_assistent.loaders samples/bb_001_scan.pdf` and `python -m eval.ocr_eval`.
- Exercise: make the scans worse in `synth/scan.py` (more blur, lower DPI) and watch the numbers drop.
## Milestone 4: extraction and validation
The key idea: **the model finds, the code checks.**
- `dokument_assistent/extract.py`
    - `classify()`: keyword scores first ("Rechnungsnummer", "Aktenzeichen", "§"...). On the 60 eval files (digital + scans) the rules alone are 100% right, so no model call is spent on classification. The model is only asked when the rules are unsure.
    - `extract_fields()`: one call with a JSON schema (Gemini "structured output", Claude "forced tool use"). For each field the model returns the **raw text as printed**, the **page**, and a **verbatim quote**. Field descriptions tell it which of several dates or amounts we mean.
- `dokument_assistent/validators.py`: parse "1.234,56 €" and "3. März 2026" in code; IBAN checksum; netto + USt = brutto; due date after invoice date; deadline passed. **Grounding**: the quote must really be on the cited page (fuzzy match allows small OCR errors). A wrong page is corrected; a quote that is nowhere in the document gets a warning.
- `dokument_assistent/llm.py`: one interface for Gemini and Claude, plus a disk cache so reruns cost no quota, plus `FakeLLM` for tests.
- `tests/test_extract.py`: runs the whole pipeline with a fake "perfect" model built from the answer key. If this passes, any error in the real eval comes from the model, not from our code.
- `eval/extraction_eval.py`: accuracy per field, digital vs scan, page accuracy, and how many wrong values the validators flagged.
- Try it: `python -m dokument_assistent.extract samples/re_001_scan.pdf`, then `python -m eval.extraction_eval --limit 6`.
- Exercise: add a check that `ust_idnr` starts with "DE" and has 9 digits, and see it flag a broken value.
## Milestone 5: multilingual search and the agent
- `dokument_assistent/embeddings.py`: `paraphrase-multilingual-MiniLM-L12-v2` puts German and English in one vector space, so an English question can find a German sentence.
- `dokument_assistent/bm25.py`: keyword search with a German tokenizer (umlauts, codes like "HSt-950/2026" stay whole) and a tiny stemmer. Known gap: compound words. "Kündigungsfrist" does not match "Frist ... Kündigung"; the embeddings and the agent's own query rewriting cover most of it.
- `dokument_assistent/index.py`: one in-memory index per session (no database on disk: data minimisation). Hybrid = BM25 + vectors merged with Reciprocal Rank Fusion; a multilingual re-ranker is optional.
- `dokument_assistent/agent.py`: four tools. `get_fields` hands the model the **validated** fact sheet, so key facts come from checked data instead of free text. `add_to_date` does date maths in code. Every passage and field gets an [S#] label for citations.
- `eval/retrieval_eval.py` (CI, free): Hit@1/Hit@3 for German vs English questions per search mode. Keyword search alone finds **0%** of the answers to English questions; that number is why we need multilingual embeddings.
- `eval/qa_eval.py` (needs the key): correct answer in any usual format, citation on the right page, and "not in the document" for the trick question.
- Try it: `python -m dokument_assistent.chat samples/re_001.pdf`
## Milestone 6: app and deploy
- `app.py`: sidebar to open samples or upload, a fact sheet with a check column (✓ verified, ⚠ warning, – not found), "show where a value comes from" with the highlighted page, and a chat with citations you can expand.
- Limits per session (documents, pages, questions) protect the free quota of a public demo.
- `packages.txt` installs Tesseract on Streamlit Cloud; `DEPLOY.md` has the steps.
- Try it: `streamlit run app.py`
## After the first real model eval
- Gemini scored 100% on extraction (520/520 fields) and Q&A (26/26) on the standard set. That says the test set is too easy, not that the agent is perfect.
- Reading the answers still found bugs the score missed: English questions answered in German, and broken citation tags. Fixed, and the Q&A eval now scores answer language.
- Hard set (`synth.generate --hard`): varied labels, formats, layouts, traps, and worse scans. Its first OCR run showed 14% character errors, mostly from tilt; deskew in `loaders.py` brought it to 3.5%.
- Lesson: look at outputs, not just the score, and make the test set hard enough that the score can go down.
## Milestone 7: portfolio polish
