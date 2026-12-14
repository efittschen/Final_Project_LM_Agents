"""Keyword (BM25) part of the S2 score.

K = sum_t w_t * f (k1+1) / (f + k1 (1-b) + k1 b len/avgdl) if weakAnd accepts the passage, else 0.
Since Dec 2026 S2 uses avgdl 33.75 for ~79% of passages and 30.9 for the rest (random per passage), before
that 30. Word weights are fitted on S2 lists (K = S2 score - embedding part), unknown words get C * idf.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import paths

K1, B = 1.0, 0.5
AVGDL, AVGDL_LOW, P_LOW = 33.75, 30.9, 0.209  # October 2026 lists: AVGDL = 30.0
C_FALLBACK = 0.006305463034958709  # fallback weight = C * idf


def tfsat(f, L, avgdl=None):
    a = AVGDL if avgdl is None else avgdl
    return f * (K1 + 1) / (f + K1 * (1 - B) + K1 * B * L / a)


@dataclass
class QueryTerms:
    query: str
    lang: str  # 'en' or 'un'
    english: bool  # else the keyword part is approximate
    free: Counter = field(default_factory=Counter)
    groups: list[list[str]] = field(default_factory=list)
    phrases: list[list[str]] = field(default_factory=list)

    @property
    def n_children(self) -> int:
        return sum(self.free.values()) + len(self.groups) + len(self.phrases)


def query_terms(query: str, tree: dict, english: bool, tokenize) -> QueryTerms:
    lg = "en" if tree["language"] == "en" else "un"
    words = sorted({w for it in tree["items"] for w in it["words"]} |
                   {w for g in re.findall(r"\(AND ([^()]*)\)", tree["tree"]) for w in g.split()})
    vt = dict(zip(words, tokenize(words, [lg] * len(words))))
    phrases = [[x for w in it["words"] for x in vt[w]] for it in tree["items"] if it["type"] == "PhraseItem"]
    groups = [[x for w in g.split() for x in vt[w]] for g in re.findall(r"\(AND ([^()]*)\)", tree["tree"])]
    inside = Counter(x for g in phrases + groups for x in g)
    allw = Counter(x for it in tree["items"] for w in it["words"] for x in vt[w])
    return QueryTerms(query, lg, english, allw - inside, [g for g in groups if g], [p for p in phrases if p])


def phrase_occ(toks, p):
    n = len(p)
    return sum(toks[i:i + n] == p for i in range(len(toks) - n + 1))


def contributions(toks: list[str], qt: QueryTerms, avgdl=None):
    """[(term, tfsat)] and the weakAnd children matched."""
    tf, L = Counter(toks), len(toks)
    vals, children = [], []
    for w, c in qt.free.items():
        if tf.get(w, 0):
            vals.append((w, c * tfsat(tf[w], L, avgdl)))
            children += [[w]] * c
    for g in qt.groups:
        if all(tf.get(w, 0) for w in g):
            vals += [(w, tfsat(tf[w], L, avgdl)) for w in g]
            children.append(list(g))
    for p in qt.phrases:
        o = phrase_occ(toks, p)
        if o:
            vals.append(('"' + " ".join(p) + '"', tfsat(o, L, avgdl)))
            children.append(list(p))
    return vals, children


_DF = None


def idf(t: str) -> float:
    global _DF
    if _DF is None:
        _DF = json.loads(paths.DF.read_text())
    d = _DF["df"].get(t, 0)
    return math.log(1 + (_DF["N"] - d + 0.5) / (d + 0.5))


@dataclass
class WordWeights:
    """Weight per index term, unknown terms fall back to C * idf."""
    w: dict[str, float] = field(default_factory=dict)
    n: dict[str, int] = field(default_factory=dict)
    C: float = C_FALLBACK
    meta: dict = field(default_factory=dict)

    def __call__(self, t: str) -> float:
        if t in self.w:
            return self.w[t]
        if t.startswith('"'):
            return max(self(x) for x in t.strip('"').split())
        return self.C * idf(t)

    def __contains__(self, t: str) -> bool:
        return t in self.w

    def __len__(self) -> int:
        return len(self.w)

    def save(self, path) -> None:
        from pathlib import Path
        Path(path).write_text(json.dumps({"meta": self.meta, "C": self.C, "w": self.w, "n": self.n}, indent=0))

    @classmethod
    def load(cls, path) -> "WordWeights":
        from pathlib import Path
        j = json.loads(Path(path).read_text())
        return cls(j["w"], j.get("n", {}), j.get("C", C_FALLBACK), j.get("meta", {}))

    @classmethod
    def default(cls) -> "WordWeights":
        """data/word_weights.json if it exists, else an empty table."""
        return cls.load(paths.WEIGHTS) if paths.WEIGHTS.exists() else cls()


def solve_weights(cons, y, credited, prior: WordWeights | None = None, strength: float = 20.0) -> WordWeights:
    """Least squares y = sum_t w_t * tfsat_t, with a prior: ridge towards it."""
    rows = [i for i, ok in enumerate(credited) if ok]
    vocab = sorted({t for i in rows for t, _ in cons[i][0]})
    vi = {t: j for j, t in enumerate(vocab)}
    A, b, n = np.zeros((len(vocab), len(vocab))), np.zeros(len(vocab)), np.zeros(len(vocab), int)
    for i in rows:
        idx = np.array([vi[t] for t, _ in cons[i][0]])
        val = np.array([v for _, v in cons[i][0]])
        np.add.at(A, (idx[:, None], idx[None, :]), np.outer(val, val))
        np.add.at(b, idx, val * y[i])
        np.add.at(n, idx, 1)
    lam = np.full(len(vocab), 1e-10)
    w0 = np.zeros(len(vocab))
    if prior is not None:
        for t, j in vi.items():
            if t in prior:
                lam[j] = strength * A[j, j] / max(n[j], 1)
                w0[j] = prior.w[t]
    w = np.linalg.solve(A + np.diag(lam), b + lam * w0) if vocab else np.zeros(0)
    out = WordWeights(dict(prior.w) if prior else {}, dict(prior.n) if prior else {}, prior.C if prior else C_FALLBACK)
    for t, j in vi.items():
        out.w[t] = float(w[j])
        out.n[t] = int(n[j]) + (out.n.get(t, 0) if prior else 0)
    return out


def wand_score(children, W: WordWeights) -> float:
    return sum(max(W(x) for x in ch) for ch in children)


def fit_gate(wand, credited, zero) -> float:
    """weakAnd threshold with the fewest errors."""
    wand, credited, zero = map(np.asarray, (wand, credited, zero))
    if not zero.any():
        return 0.0
    cand = np.unique(np.r_[0.0, wand, wand.max() + 1])
    e = [int(((wand >= c) & zero).sum() + ((wand < c) & credited).sum()) for c in cand]
    j = int(np.argmin(e))
    return float((cand[j - 1] + cand[j]) / 2) if j > 0 else float(cand[j])
