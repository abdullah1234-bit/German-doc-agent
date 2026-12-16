"""Keyword search with BM25, tuned a little for German.

Vector search matches meaning; keyword search matches exact tokens such as
an Aktenzeichen ("HSt-950/2026"), an IBAN or a date. Hybrid search uses both.

German needs two small changes compared with the English version in the first project:
  - letters ä, ö, ü, ß are part of words, and codes like "RE-2026-4411" or
    "03.03.2026" stay whole (and are also indexed in parts)
  - a very light stemmer, so "Kündigungsfrist" and "Kündigungsfristen" or
    "Monat" and "Monaten" match. Real German stemming (or splitting compound
    words) would do better; this is the simplest thing that helps.

    score = sum over query words of idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
"""
from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-zäöüß0-9]+(?:[-./][a-zäöüß0-9]+)*")
STOPWORDS = frozenset("""
der die das den dem des ein eine einer eines einem einen und oder aber in im ins an am auf aus bei bis
für mit nach von vom vor zu zum zur über unter ist sind war wird werden wurde hat haben kann können
muss müssen ich du er sie es wir ihr mein meine ihre ihr ihnen sich nicht kein keine wie was wann wo
welche welcher welches wer ob dass als auch noch nur so sehr diese dieser dieses
a an and are as at be by can do does for from has have how i if in is it its my of on or so that the
their there this to was what when where which who why will with you your
""".split())
SUFFIXES = ("ungen", "en", "er", "es", "e", "n", "s")


def _stem(tok: str) -> str:
    if len(tok) > 5 and not any(c.isdigit() for c in tok):
        for suf in SUFFIXES:
            if tok.endswith(suf) and len(tok) - len(suf) >= 4:
                return tok[: -len(suf)]
    return tok


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN.findall(text.lower()):
        tok = tok.strip(".-/")
        if not tok or tok in STOPWORDS:
            continue
        tokens.append(_stem(tok))
        if re.search(r"[-./]", tok):  # "RE-2026-4411" also matches "4411"
            tokens.extend(_stem(p) for p in re.split(r"[-./]", tok) if p and p not in STOPWORDS)
    return tokens


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, length in zip(self.tfs, self.lens):
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
                    s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out
