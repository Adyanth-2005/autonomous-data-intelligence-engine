"""Okapi BM25 (sparse, lexical retrieval). Small and dependency-free; exact column names,
dates and codes ("2024-03-15", "SITE-07") match here even when embeddings blur them."""
from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
STOPWORDS = frozenset("""a an the of in on at for by to from with and or is are was were be been it its this that
these those as into what which who how why when where do does did there their than then so such can could
would should will shall may might must have has had i we you they he she them our your""".split())


def _stem(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for tok in TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        out.append(_stem(tok))
        if "_" in tok or "-" in tok:  # "unit_price" also matches "unit" and "price"
            out += [_stem(p) for p in re.split(r"[-_]", tok) if p and p not in STOPWORDS]
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in docs]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for c in self.docs:
            df.update(c.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for c, dl in zip(self.docs, self.lengths):
            s = 0.0
            for t in q:
                tf = c.get(t)
                if not tf:
                    continue
                s += self.idf.get(t, 0.0) * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out.append(s)
        return out

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        s = self.scores(query)
        ranked = sorted(((i, v) for i, v in enumerate(s) if v > 0), key=lambda t: -t[1])
        return ranked[:k]
