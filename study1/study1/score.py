"""Score every edit with s2rec on the agent's own S2 searches.

Per search the scorer is fitted on that search's top-100 list, without the list's 10 best passages (held out
to check accuracy) and without the scored paper.

    python -m study1.score precompute [max_seed=9]        # embeddings + tokens, GPU helps
    python -m study1.score score [max_seed=9] [P002 ...]  # -> data/scores/
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .common import DATA, load_prompt, log, setup_logging, write_parquet
from .data import paper, searches, study_pairs
from .edits import EDITS, EDITS_ORIG, EDITS_PARA, ORIG, PROMPTS, WORDING, _intro, _is_intro

SC = DATA / "scores"
TOP = DATA / "lists.jsonl"
SETTINGS = (["original", "abs", "app"] + [f"{p}_{w}" for p in ("abs", "app") for w in WORDING]
            + [f"{p}_{w}" for p in ORIG for w in WORDING] + ["orig-abs_para"])
HELD_TOP = 10  # held out per search to check the scorer


_SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def recut(heading, text):
    """Cut a new section into S2-style passages."""
    from s2rec.passages import cut, layout
    paras = [[s.strip() for s in _SENT.split(p.strip()) if s.strip()] for p in re.split(r"\n\s*\n", text or "")]
    paras = [p for p in paras if p]
    if not paras:
        return []
    body, spans = layout([(heading, paras)])
    return [body[spans[i][1]:spans[j][2]] for _, i, j in cut(body, spans)]


def setting_texts(P, res, setting, res_orig=None):
    """[(kind, text)] of a paper under one setting, None if it doesn't apply."""
    part, _, w = setting.partition("_")
    if part in ORIG or part == "intro-recut":
        intro = _intro(P)
        if part == "intro-recut":
            new = {"abstract": None, "appendix": [{"heading": intro[0], "text": intro[1]}]} if intro else None
        else:
            new = ((res_orig or {}).get("wording") or {}).get(part, {}).get(w)
        if new is None:
            return None
        out = [("title", P["title"]), ("abstract", new["abstract"] if part == "orig-abs" else P["abstract"])]
        if part == "orig-abs":
            out += [("body", p["text"]) for p in P["passages"]]
        else:
            out += [("body", p["text"]) for p in P["passages"] if not _is_intro(p)]
            out += [("body", t) for t in recut(new["appendix"][0]["heading"], new["appendix"][0]["text"])]
        return [(k, t) for k, t in out if t]
    src = res["wording"][w] if w else res
    out = [("title", P["title"]), ("abstract", src["abstract"] if part == "abs" else P["abstract"])]
    out += [("body", p["text"]) for p in P["passages"]]
    if part == "app" and P["body_indexed"]:  # no body text in S2 for this paper, so an appendix wouldn't be indexed
        for a in src["appendix"]:
            out += [("body", t) for t in recut(a["heading"], a["text"])]
    return [(k, t) for k, t in out if t]


def faithful(res, setting):
    """Judge verdict for the text a setting builds on. orig-* edits only change wording and aren't judged."""
    part = setting.partition("_")[0]
    j = res["judge"]
    if part == "abs":
        return j["abstract"]
    if part == "app":
        v = [j["appendix"].get(a["claim_id"], j["appendix"].get(str(a["claim_id"]))) for a in res["appendix"]]
        return None if any(x is None for x in v) else all(v)
    return True


GATE_DELTAS = (0.05, 0.1, 0.2, 0.4)


def gate_ranges(R, Q, corpus_id):
    """Best score / rank with the passages near the gate threshold all credited (hi) or none (lo)."""
    import numpy as np
    comp = Q.competitors(corpus_id)
    has = (R.K > 0).to_numpy()
    gate = R.gate.to_numpy(bool)
    m = (R.wand.to_numpy() / Q.tau - 1) if Q.tau else np.full(len(R), np.inf)
    out = {}
    for dl in GATE_DELTAS:
        unc = has & (np.abs(m) < dl)
        for nm, cred in (("hi", gate | unc), ("lo", gate & ~unc)):
            s = float((R.E.to_numpy() + np.where(cred, R.K.to_numpy(), 0.0)).max())
            out[f"score_{nm}_{dl:g}"], out[f"rank_{nm}_{dl:g}"] = s, int(1 + (comp > s + 1e-9).sum())
    return out


@lru_cache(1)
def scorer_version():
    """Hash of the s2rec files a fit depends on."""
    import s2rec
    from s2rec import cache
    src = Path(s2rec.__file__).parent
    return cache.key(*(f"{n}:{(src / n).read_text()}" for n in ("scorer.py", "keyword.py", "embed.py", "vespa.py")))


def list_key(L):
    from s2rec import cache
    r = L.rows[["corpusId", "rank", "score", "text"]].astype(str).to_json(orient="values")
    return cache.key(L.query, L.fetched_at, L.limit, r)


_FITS = None


def tuned_query(q, L, exclude_ids=()):
    """Scorer fitted on the list without its top HELD_TOP and without exclude_ids (cached)."""
    global _FITS
    import pickle
    from s2rec import cache
    from s2rec.s2api import S2List
    from s2rec.scorer import Query, fit_weights
    if _FITS is None:
        _FITS = cache.Store("study1_fits")
    ex = sorted({str(x) for x in exclude_ids})
    k = cache.key(scorer_version(), list_key(L), HELD_TOP, *ex)
    hit = _FITS.get([k]).get(k)
    if hit is not None:
        W, tau = pickle.loads(hit)
        Q = Query(q, W)
        Q.tau = tau
    else:
        rows = L.rows.sort_values("rank").reset_index(drop=True)
        keep = (rows.index >= HELD_TOP) & ~rows.corpusId.astype(str).isin(set(ex))
        R = S2List(q, rows[keep].reset_index(drop=True), L.fetched_at, L.limit)
        Q = Query(q, fit_weights([R])).attach(R)
        _FITS.put([(k, pickle.dumps((Q.weights, Q.tau)))])
    Q.s2list = L
    return Q


def load_lists(max_seed):
    from s2rec.s2api import S2List
    S = searches(max_seed)
    want = {q for v in S.values() for _, _, q, _ in v}
    lists = {}
    for line in open(TOP):
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        if j["query"] in want:
            lists[j["query"]] = S2List(j["query"], pd.DataFrame(j["rows"]), j["fetched_at"], j["limit"])
    log.info("seeds <= %d: %d agent searches, %d with a top-100 list", max_seed, len(want), len(lists))
    return S, lists


def check_top(lists):
    from s2rec import cache
    k = cache.key(scorer_version(), HELD_TOP, *sorted(list_key(L) for L in lists.values()))
    f = cache.DIR / "check_top" / f"{k}.parquet"
    if not cache.OFF and f.exists():
        C = pd.read_parquet(f)
    else:
        C = _check_top(lists)
        if not cache.OFF:
            f.parent.mkdir(parents=True, exist_ok=True)
            C.to_parquet(f.with_suffix(".tmp"), index=False)
            f.with_suffix(".tmp").rename(f)
    print_check_top(C)
    return C


def _check_top(lists):
    from s2rec.scorer import EPS
    out = []
    for q, L in lists.items():
        Q = tuned_query(q, L)
        top = L.rows.sort_values("rank").head(HELD_TOP)
        top = top[top.text.fillna("").str.len() > 0]
        if not len(top):
            continue
        R = Q.score(list(top.text))
        for (_, t), (_, p) in zip(top.iterrows(), R.iterrows()):
            others = L.rows.score.drop(index=t.name).to_numpy(float)
            credited = (t.score - p.E) > EPS
            closer = p.score_low if abs(p.score_low - t.score) < abs(p.score - t.score) else p.score
            out.append(dict(query=q, s2_rank=int(t["rank"]), kind=t.kind, s2_score=float(t.score), pred=float(p.score),
                            err=float(p.score - t.score), err_band=float(closer - t.score), low_band=bool(closer != p.score),
                            E=float(p.E), K=float(p.K), gate=bool(p.gate),
                            gate_right=bool(p.gate) == bool(credited), all_words_fitted=not p.unknown,
                            pred_rank=int(1 + (others > p.score + 1e-9).sum()),
                            s2_rank_in_others=int(1 + (others > t.score + 1e-9).sum())))
    return pd.DataFrame(out)


def print_check_top(C):
    e = C.err.abs()
    print(f"\n=== scorer check: each search's {HELD_TOP} best passages, left out of its tuning "
          f"({C['query'].nunique()} searches, {len(C)} passages)")
    print(f"|predicted - S2| median {e.median():.5f} | <=1e-4 {(e <= 1e-4).mean():.0%} | <=1e-3 {(e <= 1e-3).mean():.0%} "
          f"| same rank {(C.pred_rank == C.s2_rank_in_others).mean():.0%} | rank within 1 "
          f"{((C.pred_rank - C.s2_rank_in_others).abs() <= 1).mean():.0%}")
    eb = C.err_band.abs()
    print(f"in the passage's own band (closer of the two; {C.low_band.mean():.0%} low): median {eb.median():.6f} | <=1e-4 "
          f"{(eb <= 1e-4).mean():.0%} | <=1e-3 {(eb <= 1e-3).mean():.0%}")
    for name, g in (("gate right", C[C.gate_right]), ("gate wrong", C[~C.gate_right]),
                    ("all query words fitted", C[C.all_words_fitted]), ("some word unfitted", C[~C.all_words_fitted])):
        if len(g):
            ge = g.err.abs()
            print(f"  {name:24s} {len(g)/len(C):5.0%} of passages | median {ge.median():.5f} | <=1e-4 {(ge <= 1e-4).mean():.0%}"
                  f" | <=1e-3 {(ge <= 1e-3).mean():.0%}")


def text_id(t):
    from s2rec import cache
    return cache.key(t)


def save_texts(texts, queries):
    import numpy as np
    from s2rec import embed, vespa
    from s2rec.scorer import parse_queries
    texts = list(dict.fromkeys(t for t in texts if t))
    B = embed.model().bits(texts)
    dec = vespa.detect(texts)
    tok = vespa.tokenize(texts, ["en" if x == "eng" else "un" for x in dec])
    T = pd.DataFrame({"text_id": [text_id(t) for t in texts], "text": texts, "lang": dec,
                      "english_path": [vespa.english_path(x, t) for x, t in zip(dec, texts)],
                      "n_tokens": [len(x) for x in tok], "tokens": [" ".join(x) for x in tok],
                      "bits": [np.packbits(b).tobytes() for b in B]})
    qs = sorted(set(queries))
    if not qs:
        f = SC / "texts.parquet"
        D = pd.concat([pd.read_parquet(f)[lambda o: ~o.text_id.isin(set(T.text_id))], T], ignore_index=True) \
            if f.exists() else T
        D.to_parquet(f.with_suffix(".tmp"), index=False)
        f.with_suffix(".tmp").rename(f)
        log.info("%s: %d rows", f, len(D))
        return
    embed.model().bits([embed.PROMPT + q for q in qs])
    terms = parse_queries(qs)
    Q = pd.DataFrame({"query": qs, "lang": vespa.detect(qs),
                      "bits": [np.packbits(embed.model().query_bits(q)).tobytes() for q in qs],
                      "english_path": [t.english for t in terms],
                      "free_terms": [json.dumps(dict(t.free)) for t in terms],
                      "and_groups": [json.dumps(t.groups) for t in terms],
                      "phrases": [json.dumps(t.phrases) for t in terms]})
    for name, D, k in (("texts", T, "text_id"), ("queries", Q, "query")):
        f = SC / f"{name}.parquet"
        if f.exists():
            old = pd.read_parquet(f)
            D = pd.concat([old[~old[k].isin(set(D[k]))], D], ignore_index=True)
        D.to_parquet(f.with_suffix(".tmp"), index=False)
        f.with_suffix(".tmp").rename(f)
        log.info("%s: %d rows", f, len(D))


def study_texts():
    Pairs = study_pairs()
    current = {n: load_prompt(n)["version"] for n in PROMPTS}
    papers, texts = {}, {}
    for pid in sorted(Pairs.paper_id.unique()):
        f = EDITS / f"{pid}.json"
        if not f.exists():
            continue
        res = json.loads(f.read_text())
        if res.get("prompt_versions") != current:
            log.warning("%s: edits made with older prompts, skipped (rerun llm for it)", pid)
            continue
        res["judge"]["appendix"] = {int(k): v for k, v in res["judge"]["appendix"].items()}
        P = paper(pid)
        if not (P["title"] or P["abstract"] or P["passages"]):
            log.warning("%s: S2 returns no text for this paper (not in the snippet index), not scored", pid)
            continue
        papers[pid] = (P, res)
        fo = EDITS_ORIG / f"{pid}.json"
        res_orig = json.loads(fo.read_text()) if fo.exists() else {}
        fp = EDITS_PARA / f"{pid}.json"
        pa = json.loads(fp.read_text()).get("abstract") if fp.exists() else None
        if pa:
            res_orig.setdefault("wording", {}).setdefault("orig-abs", {})["para"] = {"abstract": pa, "appendix": []}
        for s in SETTINGS + ["intro-recut"]:
            t = setting_texts(P, res, s, res_orig)
            if t is not None:
                texts[(pid, s)] = t
    return papers, texts


def precompute(*args):
    from s2rec.scorer import prepare
    S, lists = load_lists(_args(args)[0])
    prepare(list(lists.values()))
    _, texts = study_texts()
    allt = [t for L in lists.values() for t in L.rows.text.fillna("")] + [t for tt in texts.values() for _, t in tt]
    save_texts(allt, list(lists))


def list_scores(lists):
    from s2rec.scorer import EPS
    out = []
    for q, L in lists.items():
        Q = tuned_query(q, L)
        rows = L.rows[L.rows.text.fillna("").str.len() > 0].sort_values("rank")
        R = Q.score(list(rows.text))
        for (_, t), (_, p) in zip(rows.iterrows(), R.iterrows()):
            y = float(t.score) - p.E
            out.append(dict(query=q, s2_rank=int(t["rank"]), corpus_id=str(t.corpusId), kind=t.get("kind"),
                            text_id=text_id(t.text), s2_score=float(t.score), d=int(p.d), E=p.E, K=p.K, K_low=p.K_low,
                            wand=p.wand, gate=bool(p.gate), english_path=bool(p.english_path), n_tokens=int(p.n_terms),
                            K_observed=y, credited_observed=bool(y > EPS), held_out=int(t["rank"]) <= HELD_TOP))
    return pd.DataFrame(out)


def _score_cases(Pairs, papers, texts, S, lists, settings, rc_lookup=None):
    queries = {}
    rows, prow = [], []
    for r in Pairs[Pairs.paper_id.isin(papers)].itertuples():
        P, res = papers[r.paper_id]
        for seed, step, q, k in S.get(r.query_id, []):
            if q not in lists:
                continue
            L = lists[q].rows
            inlist = str(r.corpus_id) in set(L.corpusId.astype(str))
            key = (q, str(r.corpus_id) if inlist else None)  # leave the paper's own passages out of the fit
            if key not in queries:
                queries[key] = tuned_query(q, lists[q], [r.corpus_id] if inlist else [])
            Q = queries[key]
            mine = L[L.corpusId.astype(str) == str(r.corpus_id)]
            rc = None
            if rc_lookup is not None:
                rc = rc_lookup.get((r.query_id, r.paper_id, seed, step))
            elif (r.paper_id, "intro-recut") in texts:
                rc = float(Q.score([t for _, t in texts[(r.paper_id, "intro-recut")]], corpus_id=r.corpus_id).score.max())
            for s in settings:
                if (r.paper_id, s) not in texts:
                    continue
                kinds, tt = zip(*texts[(r.paper_id, s)])
                R = Q.score(list(tt), corpus_id=r.corpus_id)
                for (_, p), kd, t in zip(R.iterrows(), kinds, tt):
                    prow.append(dict(query_id=r.query_id, paper_id=r.paper_id, seed=seed, step=step,
                                     query=q, setting=s, i=int(p.i), kind=kd, text_id=text_id(t), d=int(p.d), E=p.E,
                                     K=p.K, K_low=p.K_low, wand=p.wand, gate=bool(p.gate), score=p.score,
                                     score_low=p.score_low, rank=int(p["rank"]), rank_low=int(p.rank_low),
                                     n_tokens=int(p.n_terms)))
                b = R.loc[R.score.idxmax()]  # standard band
                b2 = R.loc[R.score_low.idxmax()]  # low band
                rows.append(dict(query_id=r.query_id, paper_id=r.paper_id, corpus_id=r.corpus_id, tier=r.evidence_tier,
                                 seed=seed, step=step, query=q, agent_limit=k, setting=s, faithful=faithful(res, s),
                                 score=float(b.score), E=float(b.E), K=float(b.K), gate=bool(b.gate),
                                 rank=int(b["rank"]), beyond_list=bool(b.beyond_list), best_kind=kinds[int(b.i)],
                                 n_passages=len(tt), body_indexed=P["body_indexed"],
                                 s2_best_in_list=float(mine.score.max()) if len(mine) else None,
                                 score_low=float(b2.score_low), rank_low=int(b2.rank_low),
                                 intro_recut_score=rc if s.startswith("orig-intro") else None,
                                 **gate_ranges(R, Q, r.corpus_id)))
    return rows, prow


def _args(args):
    opt = dict(a.split("=", 1) for a in args if "=" in a)
    return int(opt.get("max_seed", 9)), [a for a in args if "=" not in a]


def score(*args):
    from s2rec import embed, vespa
    from s2rec.scorer import parse_queries, prepare
    max_seed, only = _args(args)
    S, lists = load_lists(max_seed)
    prepare(list(lists.values()))
    C = check_top(lists)
    write_parquet(C, SC / f"check_top{HELD_TOP}.parquet")
    LS = list_scores(lists)
    write_parquet(LS, SC / "list_scores.parquet")
    log.info("list scores: %d passages of %d searches", len(LS), LS["query"].nunique())
    Pairs = study_pairs()
    papers, texts = study_texts()
    if only:
        Pairs = Pairs[Pairs.paper_id.isin(only)]
        texts = {k: v for k, v in texts.items() if k[0] in only}
    allt = list(dict.fromkeys(t for tt in texts.values() for _, t in tt))
    save_texts(allt + [t for L in lists.values() for t in L.rows.text.fillna("")], list(lists))
    log.info("%d papers with edits, %d settings, %d distinct passage texts", len({p for p, _ in texts}), len(texts),
             len(allt))
    embed.model().bits(allt)
    dec = vespa.detect(allt)
    vespa.tokenize(allt, ["en" if x == "eng" else "un" for x in dec])
    parse_queries(sorted(lists))
    rows, prow = _score_cases(Pairs, papers, texts, S, lists, SETTINGS)
    D = pd.DataFrame(rows)
    intro_control(D)
    write_parquet(D, SC / "scores.parquet")
    write_parquet(pd.DataFrame(prow), SC / "passage_scores.parquet")
    log.info("%d cases (%d pairs), %d passages", len(D), len(D[["query_id", "paper_id"]].drop_duplicates()), len(prow))
    summary(D)
    low_range(D)
    gate_range(D)


def intro_control(D):
    """Control for orig-intro_*: the unedited intro re-cut by us vs S2's own intro passages."""
    key = ["query_id", "paper_id", "seed", "step", "query"]
    x = D[D.setting.str.startswith("orig-intro")].drop_duplicates(key).set_index(key)
    if not len(x):
        return
    d = (x.intro_recut_score - D[D.setting == "original"].set_index(key).score.loc[x.index]).abs()
    print(f"\n=== control for orig-intro_*: unreworded intro re-cut vs S2's own intro passages (n={len(d)} cases): "
          f"|d score| median {d.median():.6f}, <=1e-4 {(d <= 1e-4).mean():.0%}, max {d.max():.5f}")


def gate_range(D):
    o = D[(D.setting == "original") & D.s2_best_in_list.notna()]
    print(f"\n=== keyword-credit uncertainty: passages within +-delta of the fitted gate threshold credited (hi) or not "
          f"(lo)\ncheck, original papers in S2's top 100 (n={len(o)}): is S2's best score inside our range (+-0.005, band "
          f"spread)? point estimate: {((o.score - o.s2_best_in_list).abs() <= 0.005).mean():.0%}")
    for dl in GATE_DELTAS:
        lo, hi = o[f"score_lo_{dl:g}"], o[f"score_hi_{dl:g}"]
        inside = (o.s2_best_in_list >= lo - 0.005) & (o.s2_best_in_list <= hi + 0.005)
        print(f"  delta {dl:<4g}: inside {inside.mean():4.0%} | cases with an open range {(hi - lo > 1e-6).mean():4.0%}")
    for dl in GATE_DELTAS:
        print(f"\ndelta {dl:g}: lo-hi per setting (shown = rank <= the agent's limit)")
        print(f"{'setting':17s} {'cases':>6s} {'shown':>11s} {'top10':>11s} {'top100':>11s} {'open':>5s}")
        for s in SETTINGS:
            x = D[D.setting == s]
            if not len(x):
                continue
            rl, rh = x[f"rank_lo_{dl:g}"], x[f"rank_hi_{dl:g}"]
            f = lambda k: f"{(rl <= k).sum():4d}-{(rh <= k).sum():<4d}"
            sh = f"{(rl <= x.agent_limit).sum():4d}-{(rh <= x.agent_limit).sum():<4d}"
            print(f"{s:17s} {len(x):6d} {sh:>11s} {f(10):>11s} {f(100):>11s} {(rl != rh).mean():5.0%}")


def low_range(D):
    from s2rec import keyword as kw
    print(f"\n=== two bands: texts in the standard band (avgdl {kw.AVGDL:g}, {1 - kw.P_LOW:.0%} of S2 passages) vs the low "
          f"band (avgdl {kw.AVGDL_LOW:g}, {kw.P_LOW:.0%}); expected = weighted by those shares")
    print(f"{'setting':17s} {'cases':>6s} {'|d score| med':>14s} {'max':>8s} {'top100':>7s} {'top100 low':>10s} "
          f"{'top100 exp':>10s} {'top10':>6s} {'top10 low':>9s} {'rank changed':>12s}")
    for s in SETTINGS:
        x = D[D.setting == s]
        if not len(x):
            continue
        d = (x.score_low - x.score).abs()
        t100, t100l = (x['rank'] <= 100).mean(), (x.rank_low <= 100).mean()
        print(f"{s:17s} {len(x):6d} {d.median():14.5f} {d.max():8.5f} {t100:7.1%} {t100l:10.1%} "
              f"{(1 - kw.P_LOW) * t100 + kw.P_LOW * t100l:10.1%} {(x['rank'] <= 10).mean():6.1%} "
              f"{(x.rank_low <= 10).mean():9.1%} {(x.rank_low != x['rank']).mean():12.1%}")


def summary(D):
    key = ["query_id", "paper_id", "seed", "step", "query"]
    o = D[D.setting == "original"].set_index(key)
    print(f"\n=== {D[['query_id', 'paper_id']].drop_duplicates().shape[0]} pairs, {D['query'].nunique()} agent searches, "
          f"{len(o)} (pair, search) cases")
    v0 = o[o.s2_best_in_list.notna()]
    if len(v0):
        e = (v0.score - v0.s2_best_in_list).abs()
        print(f"check, original in S2's top 100 (n={len(v0)}): |predicted - S2 best score| median {e.median():.5f}, "
              f"<=1e-3 {(e <= 1e-3).mean():.0%}")
    for name, sel in (("all edits", lambda x: x), ("judged faithful only", lambda x: x[x.faithful == True])):
        print(f"\n{name}\n{'setting':17s} {'cases':>6s} {'faithful':>8s} {'d score':>8s} {'d E':>8s} {'d K':>8s} "
              f"{'med rank':>8s} {'shown':>6s} {'top5':>6s} {'top10':>6s} {'top100':>6s}")
        for s in SETTINGS:
            x = D[D.setting == s]
            x = (x if s == "original" else sel(x)).set_index(key)
            if not len(x):
                continue
            b = o.loc[x.index]
            print(f"{s:17s} {len(x):6d} {(x.faithful == True).mean():8.0%} {(x.score - b.score).mean():+8.4f} "
                  f"{(x.E - b.E).mean():+8.4f} {(x.K - b.K).mean():+8.4f} {x['rank'].median():8.0f} "
                  f"{(x['rank'] <= x.agent_limit).mean():6.1%} {(x['rank'] <= 5).mean():6.1%} "
                  f"{(x['rank'] <= 10).mean():6.1%} {(x['rank'] <= 100).mean():6.1%}")


if __name__ == "__main__":
    setup_logging()
    {"precompute": precompute, "score": score}[sys.argv[1]](*sys.argv[2:])
