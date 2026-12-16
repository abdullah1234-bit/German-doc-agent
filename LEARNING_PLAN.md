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

## Milestone 3: reading and OCR (next)
## Milestone 4: extraction and validation
## Milestone 5: multilingual search and the agent
## Milestone 6: app and deploy
## Milestone 7: portfolio polish
