"""Score and rank any passage text for a query, given S2's list for that query.

    q = Query(query, fit_weights([s2list])).attach(s2list)
    q.score(texts, corpus_id="268032887")

score = E(d) + K if weakAnd accepts the passage, else E(d). rank = 1 + passages of other papers in the list
that score higher. score_low / rank_low use the low avgdl band.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import embed, vespa
from . import keyword as kw
from .keyword import QueryTerms, WordWeights, contributions, fit_gate, query_terms, solve_weights, wand_score
from .s2api import S2List

EPS = 1e-4  # keyword part below this counts as zero


def parse_queries(queries: list[str]) -> list[QueryTerms]:
    queries = list(queries)
    trees, decs = vespa.parse(queries), vespa.detect(queries)
    eng = [vespa.english_path(x, q) for x, q in zip(decs, queries)]
    asked = []
    for q, t, e in zip(queries, trees, eng):
        query_terms(q, t, e, lambda w, lg: (asked.extend(zip(w, lg)), [[] for _ in w])[1])
    if asked:
        vespa.tokenize([w for w, _ in asked], [lg for _, lg in asked])
    return [query_terms(q, t, e, vespa.tokenize) for q, t, e in zip(queries, trees, eng)]


def parse_query(query: str) -> QueryTerms:
    return parse_queries([query])[0]


def prepare(lists: list[S2List], device: str | None = None) -> None:
    """Fill the embedding and Vespa caches for many lists in one batch."""
    qs = list(dict.fromkeys(l.query for l in lists))
    texts = list(dict.fromkeys(t for l in lists for t in l.rows.text.fillna("") if t))
    parse_queries(qs)
    embed.model(device).bits(texts + [embed.PROMPT + q for q in qs])
    dec = vespa.detect(texts)
    vespa.tokenize(texts, ["en" if x == "eng" else "un" for x in dec])


def _features(texts, terms, qbits, device):
    dec = vespa.detect(texts)
    eng = np.array([vespa.english_path(x, t) for x, t in zip(dec, texts)], bool)
    d = embed.hamming(embed.model(device).bits(texts), qbits) if texts else np.zeros(0, int)
    toks = vespa.tokenize(texts, ["en" if x == "eng" else "un" for x in dec])
    return eng, d, toks, [contributions(tk, terms) for tk in toks]


@dataclass
class ListFeatures:
    s2list: S2List
    terms: QueryTerms
    rows: pd.DataFrame
    E: np.ndarray  # embedding part
    y: np.ndarray  # S2 score - E
    cons: list
    eng: np.ndarray
    has: np.ndarray
    credited: np.ndarray  # keyword credit
    zero: np.ndarray  # matched but no credit (weakAnd)
    cons_low: list = None
    low: np.ndarray = None  # True = low band

    def subset(self, mask) -> "ListFeatures":
        m = np.asarray(mask, bool)
        return ListFeatures(self.s2list, self.terms, self.rows[m].reset_index(drop=True), self.E[m], self.y[m],
                            [c for c, k in zip(self.cons, m) if k], self.eng[m], self.has[m], self.credited[m],
                            self.zero[m], [c for c, k in zip(self.cons_low, m) if k],
                            None if self.low is None else self.low[m])


def list_features(s2list: S2List, device: str | None = None) -> ListFeatures:
    L = s2list.rows.sort_values("rank").reset_index(drop=True)
    L["corpusId"] = L.corpusId.astype(str)
    terms = parse_query(s2list.query)
    qbits = embed.model(device).query_bits(s2list.query)
    run = int((L.score[::-1].sub(L.score.min()).abs() <= EPS).cumprod().sum()) if len(L) else 0
    F = L[L.text.fillna("").str.len() > 0]
    if run >= 10:  # trailing equal scores are filler, not real hits
        F = F[F.index < len(L) - run]
    F = F.reset_index(drop=True)
    eng, d, toks, cons = _features(list(F.text), terms, qbits, device)
    E = embed.E(d)
    y = F.score.to_numpy(float) - E
    has = np.array([len(c[0]) > 0 for c in cons], bool)
    return ListFeatures(s2list, terms, F, E, y, cons, eng, has, eng & has & (y > EPS), eng & has & (np.abs(y) <= EPS),
                        [contributions(tk, terms, kw.AVGDL_LOW) for tk in toks], np.zeros(len(F), bool))


def _pred(cons, W):
    return np.array([sum(W(t) * v for t, v in c[0]) for c in cons])


def fit_weights(lists: list[S2List | ListFeatures], prior: WordWeights | None = None, strength: float = 20.0,
                device: str | None = None) -> WordWeights:
    """Word weights fitted jointly on all lists (one weight per word)."""
    prepare([f for f in lists if isinstance(f, S2List)], device)
    feats = [f if isinstance(f, ListFeatures) else list_features(f, device) for f in lists]
    y = np.concatenate([f.y for f in feats]) if feats else np.zeros(0)
    cred = np.concatenate([f.credited for f in feats]) if feats else np.zeros(0, bool)
    low = [np.zeros(len(f.y), bool) for f in feats]  # all in the standard band to start
    for it in range(1, 21):  # alternate least squares and band assignment
        cons = [cl if lo else c for f, lw in zip(feats, low) for c, cl, lo in zip(f.cons, f.cons_low, lw)]
        W = solve_weights(cons, y, cred, prior, strength)
        new = [f.credited & (np.abs(f.y - _pred(f.cons_low, W)) < np.abs(f.y - _pred(f.cons, W))) for f in feats]
        if all((a == b).all() for a, b in zip(new, low)):
            break
        low = new
    for f, lw in zip(feats, low):
        f.low = lw
    dates = sorted(f.s2list.fetched_at for f in feats if f.s2list.fetched_at)
    n_low = int(sum(lw.sum() for lw in low))
    W.meta = {"n_lists": len(feats), "n_credited": int(cred.sum()), "n_terms": len(W),
              "fetched": [dates[0], dates[-1]] if dates else None, "prior": prior.meta if prior else None,
              "strength": strength if prior else None, "band_iterations": it, "n_low_band": n_low,
              "low_share": n_low / max(int(cred.sum()), 1), "avgdl": [kw.AVGDL, kw.AVGDL_LOW]}
    return W


class Query:

    def __init__(self, query: str, weights: WordWeights | None = None, device: str | None = None):
        self.query, self.device = query, device
        self.weights = weights if weights is not None else WordWeights.default()
        self.terms = parse_query(query)
        self.qbits = embed.model(device).query_bits(query)
        self.s2list: S2List | None = None
        self.tau: float | None = None
        q_terms = set(self.terms.free) | {x for g in self.terms.groups for x in g} | \
            {'"' + " ".join(p) + '"' for p in self.terms.phrases}
        self.report = {"query_english_path": self.terms.english,
                       "unknown_terms": sorted(t for t in q_terms if t not in self.weights)}

    def attach(self, s2list: S2List) -> "Query":
        """Fit the gate threshold and keep the list for ranks."""
        if s2list.query != self.query:
            raise ValueError(f"list is for {s2list.query!r}, not {self.query!r}")
        f = list_features(s2list, self.device)
        wand = np.array([wand_score(c[1], self.weights) for c in f.cons])
        self.tau = 0.0 if self.terms.n_children <= 1 else fit_gate(wand[f.eng], f.credited[f.eng], f.zero[f.eng])
        e_hi, e_lo = np.abs(f.y - _pred(f.cons, self.weights)), np.abs(f.y - _pred(f.cons_low, self.weights))
        pred_err = np.minimum(e_hi, e_lo)
        ok = (wand >= self.tau - 1e-12) == f.credited
        self.s2list = s2list
        self.report.update({
            "n_list": len(s2list.rows), "n_credited": int(f.credited.sum()), "n_zero_credit": int(f.zero.sum()),
            "no_word_abs_residual": float(np.abs(f.y[f.eng & ~f.has]).mean()) if (f.eng & ~f.has).any() else None,
            "K_mae_credited": float(pred_err[f.credited].mean()) if f.credited.any() else None,
            "low_share": float((e_lo < e_hi)[f.credited].mean()) if f.credited.any() else None,
            "gate_accuracy": float(ok[f.eng & f.has].mean()) if (f.eng & f.has).any() else None})
        return self

    def competitors(self, corpus_id: str | None = None) -> np.ndarray:
        if self.s2list is None:
            raise ValueError("no S2 list attached")
        L = self.s2list.rows
        if corpus_id is not None:
            L = L[L.corpusId.astype(str) != str(corpus_id)]
        return np.sort(L.score.to_numpy(float))[::-1]

    def score(self, texts: list[str], corpus_id: str | None = None) -> pd.DataFrame:
        texts = list(texts)
        eng, d, toks, cons = _features(texts, self.terms, self.qbits, self.device)
        cons_low = [contributions(tk, self.terms, kw.AVGDL_LOW) for tk in toks]
        comp = self.competitors(corpus_id) if self.s2list is not None else None
        full = comp is not None and self.s2list.limit is not None and len(self.s2list.rows) >= self.s2list.limit
        rows = []
        for i, (c, tk) in enumerate(zip(cons, toks)):
            K = sum(self.weights(t) * v for t, v in c[0])
            K_low = sum(self.weights(t) * v for t, v in cons_low[i][0])
            wand = wand_score(c[1], self.weights)
            # no list: gate open
            gate = bool(c[0]) and (self.tau is None or wand >= self.tau - 1e-12)
            e = float(embed.E(d[i]))
            s = e + (K if gate else 0.0)
            s_low = e + (K_low if gate else 0.0)
            rows.append(dict(i=i, d=int(d[i]), E=e, K=float(K), wand=float(wand), gate=gate,
                             gate_fitted=self.tau is not None, score=float(s),
                             rank=int(1 + (comp > s + 1e-9).sum()) if comp is not None else None,
                             K_low=float(K_low), score_low=float(s_low),
                             rank_low=int(1 + (comp > s_low + 1e-9).sum()) if comp is not None else None,
                             score_expected=float((1 - kw.P_LOW) * s + kw.P_LOW * s_low),
                             beyond_list=bool(full and len(comp) and s < comp[-1]),
                             english_path=bool(eng[i]), n_terms=len(tk),
                             unknown=sorted({t for t, _ in c[0] if t not in self.weights})))
        return pd.DataFrame(rows)
