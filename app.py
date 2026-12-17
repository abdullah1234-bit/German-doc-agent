"""Streamlit app: open German PDFs, see the checked fact sheet, ask questions.

    streamlit run app.py

Needs GEMINI_API_KEY in .env (local) or in the app's Secrets (Streamlit Cloud).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pymupdf
import streamlit as st

st.set_page_config(page_title="Dokument-Assistent", page_icon="📄", layout="wide")

# Streamlit Cloud keeps secrets in st.secrets; copy the key into the environment for the SDKs.
try:
    for key in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "DOKU_PROVIDER", "DOKU_GEMINI_MODEL"):
        if key in st.secrets and key not in os.environ:
            os.environ[key] = str(st.secrets[key])
except Exception:  # no secrets file locally
    pass

from dokument_assistent import config  # noqa: E402  (after the environment is set)
from dokument_assistent.agent import make_agent  # noqa: E402
from dokument_assistent.embeddings import default_embedder  # noqa: E402
from dokument_assistent.llm import make_llm  # noqa: E402
from dokument_assistent.workspace import DocEntry, Workspace  # noqa: E402

MAX_DOCS = 4               # per session: protects the free API quota of a public demo
MAX_PAGES = 6
MAX_MB = 5
MAX_QUESTIONS = 20
TYPE_NAMES = {"rechnung": "Rechnung (invoice)", "vertrag": "Vertrag (contract)",
              "behoerdenbrief": "Behördenbrief (letter from an authority)", "sonstiges": "Sonstiges (other)"}


@st.cache_resource(show_spinner="Loading the multilingual search model (first start only)...")
def embedder():
    return default_embedder()


@st.cache_data
def sample_titles() -> dict[str, str]:
    gold = config.SAMPLES_DIR / "gold.jsonl"
    titles = {}
    for line in gold.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        for variant, fname in rec["files"].items():
            label = "scanned" if variant == "scan" else "digital"
            titles[fname] = f"{rec['title'][:60]} ({label})"
    return titles


def has_key() -> bool:
    provider = os.getenv("DOKU_PROVIDER", "gemini")
    return bool(os.getenv("ANTHROPIC_API_KEY" if provider == "claude" else "GEMINI_API_KEY"))


def state():
    if "ws" not in st.session_state:
        st.session_state.ws = Workspace(llm=make_llm(), embedder=embedder())
        st.session_state.agent = make_agent(st.session_state.ws)
        st.session_state.chat = []
        st.session_state.questions = 0
    return st.session_state


def open_pdf(data: bytes, name: str) -> None:
    s = state()
    if len(s.ws.docs) >= MAX_DOCS:
        st.warning(f"This demo allows {MAX_DOCS} documents per session.")
        return
    if any(e.doc.name == name for e in s.ws.docs.values()):
        return
    if len(data) > MAX_MB * 1024 * 1024:
        st.error(f"{name} is larger than {MAX_MB} MB.")
        return
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        if pdf.page_count > MAX_PAGES:
            st.error(f"{name} has {pdf.page_count} pages; this demo reads up to {MAX_PAGES}.")
            return
    with st.spinner(f"Reading {name}: text or OCR, then extracting and checking fields..."):
        try:
            s.ws.add_pdf(data, name=name)
        except Exception as e:
            st.error(f"Could not process {name}: {type(e).__name__}: {e}")


def page_image(entry: DocEntry, page: int, quote: str | None) -> bytes:
    """Render a page; on digital PDFs, highlight the evidence quote."""
    with pymupdf.open(stream=entry.pdf_bytes, filetype="pdf") as pdf:
        p = pdf[page - 1]
        if quote:
            for rect in p.search_for(quote[:80]):
                p.add_highlight_annot(rect)
        return p.get_pixmap(dpi=110).tobytes("png")


def fact_sheet(entry: DocEntry) -> None:
    ex = entry.extraction
    doc = entry.doc
    meta = [TYPE_NAMES[entry.classification.doc_type.value], f"{len(doc.pages)} page(s)"]
    meta.append(f"OCR, confidence {doc.ocr_confidence}" if doc.used_ocr else "digital text")
    meta.append(f"type from {entry.classification.method}")
    st.caption(" · ".join(meta))
    if ex is None or not ex.fields:
        st.info("No fields to extract for this document type. You can still ask questions about it.")
        return
    rows = []
    for f in ex.fields.values():
        problems = [i for i in f.issues if i.level in ("error", "warning")]
        if f.value is None:
            status = "– not found"
        elif problems:
            status = "⚠ " + problems[0].message
        elif f.grounded:
            status = "✓ verified"
        else:
            status = "?"
        rows.append({"Field": f.label, "Value": "" if f.value is None else str(f.value),
                     "Page": f.page or "", "Check": status, "As written": f.raw or ""})
    st.dataframe(rows, hide_index=True, use_container_width=True)
    for issue in ex.issues:
        if issue.field is None:
            st.caption(issue.message)
    with_source = [f for f in ex.fields.values() if f.page and f.quote]
    if with_source:
        names = {f.label: f for f in with_source}
        choice = st.selectbox("Show where a value comes from", list(names), key=f"src_{entry.doc_id}")
        f = names[choice]
        st.markdown(f"> {f.quote}  \n— page {f.page}")
        if st.toggle("Show the page", key=f"img_{entry.doc_id}"):
            st.image(page_image(entry, f.page, None if doc.used_ocr else f.quote))


# ----------------------------------------------------------------------- layout
st.title("Dokument-Assistent")
st.write("Reads German invoices, contracts and letters from authorities, including scans. "
         "Extracts the key fields, checks them, and answers questions in German or English with page citations.")
st.warning("**Demo with fictional documents.** Please do not upload real documents with personal data: "
           "this demo uses the free Gemini API, and Google may use free-tier inputs to improve its products.", icon="🔒")

if not has_key():
    st.error("No API key configured. Add GEMINI_API_KEY to `.env` (local) or to the app's Secrets (Streamlit Cloud).")
    st.stop()

s = state()
with st.sidebar:
    st.header("Documents")
    titles = sample_titles()
    picked = st.selectbox("Open a fictional sample", ["–"] + list(titles), format_func=lambda f: titles.get(f, f))
    if picked != "–" and st.button("Open sample", use_container_width=True):
        open_pdf((config.SAMPLES_DIR / picked).read_bytes(), picked)
    upload = st.file_uploader("Or upload a PDF (fictional only)", type=["pdf"])
    if upload is not None and st.button("Open upload", use_container_width=True):
        open_pdf(upload.getvalue(), upload.name)
    if s.ws.docs:
        st.divider()
        for doc_id, e in list(s.ws.docs.items()):
            st.write(f"📄 {e.doc.name}")
        if st.button("Close all documents", use_container_width=True):
            for key in ("ws", "agent", "chat", "questions"):
                st.session_state.pop(key, None)
            st.rerun()
    st.divider()
    st.caption(f"Model: {s.ws.llm.model} · Search: {'hybrid (BM25 + multilingual embeddings)' if s.ws.index.embedder else 'keywords only'}")
    st.caption("Nothing is stored: documents live in this browser session's memory only.")
    st.caption("[Source code](https://github.com/abdullah1234-bit/German-doc-agent)")

if not s.ws.docs:
    st.info("Open a sample from the sidebar to start. Try a **scanned** one to see OCR at work.")
    st.stop()

left, right = st.columns([1.1, 1])
with left:
    st.subheader("Fact sheet")
    tabs = st.tabs([e.doc.name for e in s.ws.docs.values()])
    for tab, entry in zip(tabs, s.ws.docs.values()):
        with tab:
            fact_sheet(entry)

with right:
    st.subheader("Ask")
    st.caption("Examples: *Bis wann muss ich zahlen?* · *What is the notice period?* · *Welches Aktenzeichen hat der Brief?*")
    for msg in s.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            for c in msg.get("citations", []):
                with st.expander(f"[{c['number']}] {c['title']}"):
                    for q in c["quotes"]:
                        st.markdown(f"> {q}")
    question = st.chat_input("Frage stellen / ask a question")
    if question:
        if s.questions >= MAX_QUESTIONS:
            st.warning(f"This demo answers {MAX_QUESTIONS} questions per session.")
        else:
            s.questions += 1
            s.chat.append({"role": "user", "text": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                steps = st.status("Thinking...", expanded=False)
                try:
                    ans = s.agent.ask(question, on_event=lambda e: steps.write(f"`{e['name']}` {e['input']}"))
                    steps.update(label=f"Used {len(ans.trace)} tool call(s)", state="complete")
                    st.markdown(ans.text)
                    cits = [{"number": c.number, "title": c.title, "quotes": c.quotes} for c in ans.citations]
                    for c in cits:
                        with st.expander(f"[{c['number']}] {c['title']}"):
                            for q in c["quotes"]:
                                st.markdown(f"> {q}")
                    s.chat.append({"role": "assistant", "text": ans.text, "citations": cits})
                except Exception as e:
                    steps.update(label="Error", state="error")
                    msg = str(e)
                    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                        st.error("The free API quota is used up for now. Please try again later.")
                    else:
                        st.error(f"{type(e).__name__}: {msg[:300]}")
