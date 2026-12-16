"""Lexical retrieval with Okapi BM25 (standard library only)."""
from __future__ import annotations

import math
import re
from collections import Counter

from ..contracts import Evidence

STOPWORDS = frozenset("""
a an and are as at be been being but by can could do does for from had has have if in into is it its
may might more most no nor not of on or other our should so such than that the their them then there
these they this those to under up was we were what when where which while who will with would also any
each both very same per via patient patients
""".split())

_TOKEN = re.compile(r"[a-z0-9]+")


def stem(token: str) -> str:
    """Very light normalisation so that 'nodules'/'nodule' and 'therapies'/'therapy' match."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    """Implements ``mosaic.contracts.Retriever``."""

    name = "bm25"

    def __init__(self, passages: list[Evidence], k1: float = 1.5, b: float = 0.75):
        if not passages:
            raise ValueError("empty corpus")
        self.passages = passages
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(f"{p.title} {p.text}")) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(term for d in self.docs for term in d)
        n = len(passages)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (
                        tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(s)
        return out

    def retrieve(self, query: str, k: int = 5) -> list[Evidence]:
        scored = sorted(enumerate(self.scores(query)), key=lambda x: -x[1])
        return [_with_score(self.passages[i], s) for i, s in scored[:k] if s > 0]


def _with_score(p: Evidence, score: float) -> Evidence:
    return Evidence(id=p.id, source=p.source, title=p.title, text=p.text, score=round(score, 4), url=p.url)
