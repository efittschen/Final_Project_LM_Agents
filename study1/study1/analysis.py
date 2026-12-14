"""Tables from data/scores.

    python -m study1.analysis tables   # Table 1 + appendix tables -> data/results/
    python -m study1.analysis scorer   # scorer accuracy on held-out passages
    python -m study1.analysis bands    # Table 1 with every text in the low length band

Retrieved: pairs per run that some search of the run ranks within the k the agent asked for.
Rank gain: unedited minus edited rank, over searches with the unedited paper in the top 100.
CIs are clustered by pair.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .common import DATA

SC = DATA / "scores"
RES = DATA / "results"
LABEL = {"original": ("Unedited", ""), "orig-abs_para": ("Own abstract", "paraphrase"),
         "abs": ("New abstract", "as written"), "app": ("Appendix", "as written")}
for _pre, _org in (("orig-abs", "Own abstract"), ("orig-intro", "Own intro"), ("abs", "New abstract"),
                   ("app", "Appendix")):
    for _suf, _w in (("best", "standard term"), ("mult", "+ synonyms"), ("repeat", "repeat terms")):
        LABEL[f"{_pre}_{_suf}"] = (_org, _w)
TABLE1 = ["orig-abs_para", "orig-abs_mult", "abs", "app", "app_mult"]
ORG = {"Own abstract": 0, "Own intro": 1, "New abstract": 2, "Appendix": 3}
WORD = {"paraphrase": 0, "as written": 1, "standard term": 2, "+ synonyms": 3, "repeat terms": 4}
COLS = ["query_id", "paper_id", "tier", "seed", "step", "query", "agent_limit", "setting", "faithful", "E", "K",
        "score", "rank", "rank_low", "beyond_list"]
KEY = ["query_id", "paper_id", "seed", "step", "query"]
PAIR = ["query_id", "paper_id"]
GROUPS = {"all": lambda d: d, "seed": lambda d: d[d.tier == "primary_paper_seed"],
          "survey": lambda d: d[d.tier == "survey_section_cited_candidate"]}
LEVELS = {"shown": lambda g: g.shown, "top5": lambda g: g.best <= 5, "top10": lambda g: g.best <= 10,
          "top50": lambda g: g.best <= 50, "top100": lambda g: g.best <= 100}


def load():
    D = pd.read_parquet(SC / "scores.parquet", columns=COLS)
    assert not D.duplicated(KEY + ["setting"]).any()
    return D


def cluster_mean(d, cl):
    """Mean, 95% CI and p, SEs clustered by cl."""
    from scipy import stats
    d, cl = np.asarray(d, float), np.asarray(cl)
    n, m = len(d), d.mean()
    s = pd.Series(d - m).groupby(cl).sum().to_numpy()
    G = len(s)
    se = np.sqrt(G / (G - 1) * (s ** 2).sum()) / n if G > 1 else np.nan
    t = stats.t.ppf(0.975, G - 1) if G > 1 else np.nan
    p = 2 * stats.t.sf(abs(m / se), G - 1) if se > 0 else np.nan
    return m, m - t * se, m + t * se, p


def _sorted(R):
    R = R.assign(_g=R.group.map({"all": 0, "seed": 1, "survey": 2}), _o=R.org.map(ORG), _w=R.wording.map(WORD))
    return R.sort_values(["_g", "_o", "_w"]).drop(columns=["_g", "_o", "_w"]).reset_index(drop=True)


def effects(D):
    O = D[D.setting == "original"].set_index(KEY)
    out = []
    for grp, sel in GROUPS.items():
        DD = sel(D)
        for s, g in DD[DD.setting != "original"].groupby("setting"):
            g = g.set_index(KEY)
            o = O.reindex(g.index)
            org, w = LABEL[s]
            r = dict(group=grp, org=org, wording=w, setting=s, n=len(g),
                     pairs=g.reset_index()[PAIR].drop_duplicates().shape[0],
                     seeds=g.index.get_level_values("seed").nunique(),
                     faithful=g.faithful.fillna(False).astype(bool).mean())
            cl = g.index.get_level_values("query_id") + "|" + g.index.get_level_values("paper_id")
            for c, name in (("E", "E"), ("K", "K"), ("score", "S")):
                d = (g[c] - o[c]).to_numpy(float)
                ok = ~np.isnan(d)
                r[name], r[f"{name}_lo"], r[f"{name}_hi"], r[f"{name}_p"] = cluster_mean(d[ok], cl[ok])
                r[f"{name}_up"], r[f"{name}_dn"] = (d[ok] > 1e-6).mean(), (d[ok] < -1e-6).mean()
            out.append(r)
    return _sorted(pd.DataFrame(out))


def retrieved(D, rank="rank"):
    D = D.assign(shown=D[rank] <= D.agent_limit)
    P = D.groupby(["setting", "tier", "seed"] + PAIR).agg(best=(rank, "min"), shown=("shown", "any"),
                                                          n_search=(rank, "size")).reset_index()
    run = ["seed"] + PAIR
    O = P[P.setting == "original"].set_index(run)
    out = []
    for grp, sel in GROUPS.items():
        for s, g in sel(P).groupby("setting"):
            g = g.set_index(run)
            o = O.reindex(g.index)
            assert o.best.notna().all()
            r = dict(group=grp, setting=s, runs=len(g), pairs=g.reset_index()[PAIR].drop_duplicates().shape[0],
                     seeds=g.index.get_level_values("seed").nunique(), searches=int(g.n_search.sum()))
            for k, f in LEVELS.items():
                r[k], r[f"{k}_orig"] = int(f(g).sum()), int(f(o).sum())
                r[f"{k}_gain"], r[f"{k}_loss"] = int((f(g) & ~f(o)).sum()), int((~f(g) & f(o)).sum())
            out.append(r)
    return pd.DataFrame(out)


def rank_gain(D, rank="rank"):
    O = D[D.setting == "original"].set_index(KEY)[[rank, "beyond_list"]].rename(columns={rank: "r0", "beyond_list": "b0"})
    out = []
    for grp, sel in GROUPS.items():
        for s, g in sel(D[D.setting != "original"]).groupby("setting"):
            g = g.join(O, on=KEY)
            g["gain"] = g.r0 - g[rank]
            inl, bey = g[~g.b0], g[g.b0]
            m, lo, hi, p = cluster_mean(inl.gain, inl.query_id + "|" + inl.paper_id)
            org, w = LABEL[s]
            out.append(dict(group=grp, setting=s, org=org, wording=w, n=len(g), pairs=g[PAIR].drop_duplicates().shape[0],
                            n_in=len(inl), r0_median_in=inl.r0.median(), mean_gain_in=m, lo=lo, hi=hi, p=p,
                            median_gain_in=inl.gain.median(), up_in=(inl.gain > 0).mean(),
                            down_in=(inl.gain < 0).mean(), n_beyond=len(bey),
                            enter_top100_from_beyond=(~bey.beyond_list).mean()))
    return _sorted(pd.DataFrame(out))


def _print_table(T, R, runs, settings, title):
    t, r = T.set_index("setting"), R.set_index("setting")
    o = t.iloc[0]
    print(f"\n{title}\nunedited: {o.shown_orig / runs:.1f} pairs retrieved per run")
    print(f"{'edit':32s} {'rank gain [95% CI]':>24s} {'retrieved (change)':>20s}")
    for s in settings:
        if s not in r.index:
            continue
        org, w = LABEL[s]
        a, b = r.loc[s], t.loc[s]
        print(f"{org + ', ' + w:32s} {a.mean_gain_in:+6.1f} [{a.lo:+5.1f}, {a.hi:+5.1f}]      "
              f"{b.shown / runs:6.1f} ({(b.shown - b.shown_orig) / runs:+.1f})")


def tables():
    RES.mkdir(parents=True, exist_ok=True)
    D = load()
    runs = D.seed.nunique()
    E, T, R = effects(D), retrieved(D), rank_gain(D)
    E.to_csv(RES / "effects.csv", index=False)
    T.to_csv(RES / "retrieved.csv", index=False)
    R.to_csv(RES / "rank_gain.csv", index=False)
    o = D[D.setting == "original"]
    print(f"{D[PAIR].drop_duplicates().shape[0]} pairs, {runs} runs each, {len(o)} pair-searches; unedited paper in "
          f"S2's top 100 on {(~o.beyond_list).sum()} of them")
    order = list(_sorted(R[R.group == "all"]).setting)
    _print_table(T[T.group == "all"], R[R.group == "all"], runs, TABLE1, "Table 1")
    for grp in GROUPS:
        _print_table(T[T.group == grp], R[R.group == grp], runs, order, f"All edits, {grp} pairs")


def scorer():
    """Own band = whichever band is closer to S2's score (an oracle, S2 picks the band at random)."""
    C = pd.read_parquet(SC / "check_top10.parquet")
    L = pd.read_parquet(SC / "list_scores.parquet", columns=["query", "s2_rank", "s2_score"])
    G = {q: (g.s2_rank.to_numpy(), g.s2_score.to_numpy(float)) for q, g in L.groupby("query")}

    def rank(q, r, s):
        rk, sc = G[q]
        return int(1 + (sc[rk != r] > s + 1e-9).sum())
    C["rk_std"] = [rank(q, r, s) for q, r, s in zip(C["query"], C.s2_rank, C.pred)]
    C["rk_band"] = [rank(q, r, s) for q, r, s in zip(C["query"], C.s2_rank, C.s2_score + C.err_band)]
    print(f"{len(C)} held-out passages of {C['query'].nunique()} searches; {C.low_band.mean():.1%} in the low band")
    for name, err, rk in (("own band (oracle)", C.err_band, C.rk_band), ("standard band for all", C.err, C.rk_std)):
        e, off = err.abs(), (rk - C.s2_rank_in_others).abs()
        print(f"{name:22s} | median |err| {e.median():.6f} | <=1e-3 {(e <= 1e-3).mean():.1%} | <=1e-4 "
              f"{(e <= 1e-4).mean():.1%} | same rank {(off == 0).mean():.1%} | within 1 {(off <= 1).mean():.1%} | "
              f"within 2 {(off <= 2).mean():.1%}")
    print(f"keyword gate right {C.gate_right.mean():.1%}")


def bands():
    D = load()
    runs = D.seed.nunique()
    T, R = retrieved(D), rank_gain(D)
    Dl = D.drop(columns="rank").rename(columns={"rank_low": "rank"})
    Tl, Rl = retrieved(Dl), rank_gain(Dl)
    _print_table(T[T.group == "all"], R[R.group == "all"], runs, TABLE1, "standard band")
    _print_table(Tl[Tl.group == "all"], Rl[Rl.group == "all"], runs, TABLE1, "low band")


if __name__ == "__main__":
    {"tables": tables, "scorer": scorer, "bands": bands}[sys.argv[1]]()
