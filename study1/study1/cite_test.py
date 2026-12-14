"""Citation test: is a paper cited as often when DR Tulu sees its edited passage instead of the old one?

Per edit, 20 random pairs with one run each where the paper was never shown and has the same best search
before and after the edit, with a different best passage. The old or new passage is appended as the last
result of that search and DR Tulu writes the answer again (5 seeds, no more searches).

    python -m study1.cite_test cases
    python -m study1.cite_test prompts
    python study1/cite_generate.py --base http://localhost:8000
    python -m study1.cite_test report
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from .common import DATA, ROOT, log, setup_logging, write_parquet
from .data import RUNS

OUT = DATA / "cite_test"
SC = DATA / "scores"
EDITS = ("orig-abs_para", "orig-abs_mult", "app", "app_mult")
N_PAIRS = 20
SETTINGS = dict(model="rl-research/DR-Tulu-8B", temperature=1.0, top_p=1.0, max_tokens=32000,
                stop=["</call_tool>", "</call>"], seeds=[0, 1, 2, 3, 4],
                refusal={"snippet_search": "\n<tool_output>exceed allowed tool call requests</tool_output>",
                         "google_search": "\n<tool_output>exceed allowed tool call requests</tool_output>",
                         "browse_webpage": "\n<tool_output>Exceed allowed tool call requests.</tool_output>"},
                cite_re=r"""<cite\s+ids?\s*=\s*["']?([^"'>]+)["']?\s*>""")
TEMPLATE = (ROOT / "study1" / "drtulu_prompt.txt").read_text()  # DR Tulu system prompt + chat template
BLOCK_RE = re.compile(r"<tool_output>.*?</tool_output>", re.S)
ID_RE = re.compile(r"<snippet id=([^>\s]+)-\d+>")


def _runs():
    return {(r["query_id"], r["seed"]): r for r in map(json.loads, open(RUNS))}


def cases(rng_seed=0):
    R = _runs()
    shown = {k: {str(x.get("corpus_id")) for s in r["searches"] for x in (s.get("results_shown") or [])}
             for k, r in R.items()}
    pairs = pd.read_parquet(DATA / "pairs.parquet").set_index(["query_id", "paper_id"]).corpus_id
    cols = ["query_id", "paper_id", "seed", "step", "setting", "kind", "text_id", "score", "rank"]
    p = pd.read_parquet(SC / "passage_scores.parquet", columns=cols, filters=[("setting", "in", ("original",) + EDITS)])
    key = ["query_id", "paper_id", "seed", "step"]
    best = p.sort_values("score", ascending=False).groupby(key + ["setting"], as_index=False).first()
    orig_tids = p[p.setting == "original"].groupby("paper_id").text_id.agg(set)
    texts = pd.read_parquet(SC / "texts.parquet", columns=["text_id", "text"]).set_index("text_id").text
    title_tid = p[(p.setting == "original") & (p.kind == "title")].drop_duplicates("paper_id").set_index("paper_id").text_id

    def pick(b):  # best-ranked search per run
        return b.sort_values(["rank", "score", "step"], ascending=[True, False, True]).groupby(
            ["query_id", "paper_id", "seed"]).first()

    b0 = best[best.setting == "original"].set_index(key)
    o = pick(best[best.setting == "original"])[["step"]].rename(columns={"step": "step0"})
    o = o[np.array([pairs[(q, pid)] not in shown[(q, s)] for q, pid, s in o.index])]
    log.info("pair-runs where the paper was in none of the run's results: %d", len(o))

    rng = np.random.default_rng(int(rng_seed))
    rows = []
    for e in EDITS:
        be = best[best.setting == e].set_index(key)
        x = o.join(pick(best[best.setting == e])[["step"]].rename(columns={"step": "step1"}))
        x = x[x.step0 == x.step1]
        qual = {}
        for (q, pid, sd), st in zip(x.index, x.step1):
            rn = be.loc[(q, pid, sd, st)]
            if rn.text_id in orig_tids[pid]:
                continue  # best passage unchanged
            ro = b0.loc[(q, pid, sd, st)]
            qual.setdefault((q, pid), []).append(dict(
                run_seed=int(sd), step=int(st), old_text_id=ro.text_id, old_kind=ro.kind, old_score=ro.score,
                old_rank=int(ro["rank"]), new_text_id=rn.text_id, new_kind=rn.kind, new_score=rn.score,
                new_rank=int(rn["rank"])))
        prs = sorted(qual)
        chosen = [prs[i] for i in rng.choice(len(prs), size=min(N_PAIRS, len(prs)), replace=False)]
        for q, pid in chosen:
            runs = qual[(q, pid)]
            rows.append(dict(edit=e, query_id=q, paper_id=pid, corpus_id=pairs[(q, pid)], title=texts[title_tid[pid]],
                             **runs[int(rng.integers(len(runs)))]))
        log.info("%s: %d qualifying pairs, %d selected", e, len(prs), len(chosen))
    c = pd.DataFrame(rows)
    c["old_text"] = c.old_text_id.map(texts)
    c["new_text"] = c.new_text_id.map(texts)
    c["case"] = [f"{e}__{q}_{pid}_r{sd}_k{st}" for e, q, pid, sd, st in
                 zip(c.edit, c.query_id, c.paper_id, c.run_seed, c.step)]
    write_parquet(c, OUT / "cases.parquet")
    print(c.groupby("edit").agg(cases=("case", "size"), papers=("paper_id", "nunique"),
                                old_kind=("old_kind", lambda s: s.value_counts().to_dict()),
                                new_kind=("new_kind", lambda s: s.value_counts().to_dict())).to_string())
    return c


def snippet(item):
    """An S2 result formatted the way DR Tulu shows it."""
    if not isinstance(item, dict):
        return None
    if "snippet" in item and "paper" in item:
        sn, pa = item.get("snippet") or {}, item.get("paper") or {}
        text = "" if sn.get("snippetKind") == "title" else sn.get("text", "").strip()
        title = pa.get("title", "").strip()
        if not (title or text):
            return None
    elif "snippet" in item:
        text, title = item["snippet"].get("text", "").strip(), ""
        if not text:
            return None
    else:
        return None
    return f"Title: {title or 'No title available'}\nSnippet: {text or 'No content available'}"


def block(call_id, docs):
    return "<tool_output>" + "\n".join(f"<snippet id={call_id}-{i}>\n{d}\n</snippet>"
                                       for i, d in enumerate(docs)) + "</tool_output>"


def check_blocks():
    """Rebuild every S2 result block from the raw response and compare with the transcript.
    One run (Q038 seed 6) has a <tool_output> typed by the model before the real one.
    """
    n = same = inside = 0
    for r in map(json.loads, open(RUNS)):
        blocks = list(BLOCK_RE.finditer(r["transcript"]))
        assert len(blocks) == len(r["searches"]), r["run_id"]
        for s, b in zip(r["searches"], blocks):
            m = ID_RE.search(b.group(0))
            if s["backend"] != "semantic_scholar" or not m:
                continue
            docs = [d for d in map(snippet, (s.get("response") or {}).get("data") or []) if d is not None]
            n += 1
            x = block(m.group(1), docs)
            same += x == b.group(0)
            inside += x != b.group(0) and b.group(0).endswith(x)
    print(f"S2 result blocks rebuilt from S2's response: {n}; identical to the transcript {same}; identical after a "
          f"'<tool_output>' the model wrote itself {inside}; different {n - same - inside}")
    return same, inside, n


def prompts():
    R = _runs()
    c = pd.read_parquet(OUT / "cases.parquet")
    rows = []
    with open(OUT / "prompts.jsonl", "w") as f:
        for cs in c.itertuples():
            r = R[(cs.query_id, cs.run_seed)]
            transcript, k = r["transcript"], int(cs.step)
            blocks = list(BLOCK_RE.finditer(transcript))
            assert len(blocks) == len(r["searches"]), cs.case
            s, blk = r["searches"][k - 1], blocks[k - 1]
            assert s["step"] == k and s["backend"] == "semantic_scholar", cs.case
            call_id = ID_RE.search(blk.group(0)).group(1)
            docs = [d for d in map(snippet, (s.get("response") or {}).get("data") or []) if d is not None]
            fidelity = block(call_id, docs) == blk.group(0)
            in_results = any(str(x.get("corpus_id")) == str(cs.corpus_id) for t in r["searches"]
                             for x in t.get("results_shown") or [])
            base = TEMPLATE.replace("<<QUESTION>>", r["question"])
            for which, text, kind in (("old", cs.old_text, cs.old_kind), ("new", cs.new_text, cs.new_kind)):
                ins = snippet({"snippet": {"text": text, "snippetKind": kind}, "paper": {"title": cs.title}})
                prefix = (transcript[:blk.start()] + block(call_id, docs + [ins])
                          + transcript[blk.end():blocks[-1].end()])
                cond = f"{cs.case}__{which}"
                iid = f"{call_id}-{len(docs)}"
                f.write(json.dumps(dict(cond=cond, case=cs.case, edit=cs.edit, which=which, inserted_id=iid,
                                        prompt=base + prefix), ensure_ascii=False) + "\n")
                rows.append(dict(cond=cond, case=cs.case, edit=cs.edit, which=which, query_id=cs.query_id,
                                 paper_id=cs.paper_id, run_seed=int(cs.run_seed), step=k, n_calls=len(blocks),
                                 n_results=len(docs), inserted_id=iid, kind=kind, agent_query=s["request"]["query"],
                                 fidelity=fidelity, paper_in_run_results=in_results, prefix_chars=len(prefix)))
    cd = pd.DataFrame(rows)
    write_parquet(cd, OUT / "conditions.parquet")
    (OUT / "settings.json").write_text(json.dumps(SETTINGS, indent=1))
    print(f"conditions: {len(cd)}; rebuilt block identical to the transcript: {cd.fidelity.mean():.0%}; paper already "
          f"in the run's results: {cd.paper_in_run_results.sum()}; results in the chosen search before insertion: "
          f"{cd.n_results.min()}-{cd.n_results.max()}; chosen search is the run's last: "
          f"{(cd.step == cd.n_calls).mean():.0%}; prefix chars median {cd.prefix_chars.median():.0f}")
    assert cd.fidelity.all() and not cd.paper_in_run_results.any()
    return cd


def report():
    rows = [json.loads(f.read_text()) for f in sorted((OUT / "gens").glob("*.json"))]
    g = pd.DataFrame([{k: v for k, v in r.items() if k != "continuation"} for r in rows])
    write_parquet(g, OUT / "results.parquet")
    per = g.groupby(["case", "edit", "which"]).cited.mean().unstack("which").dropna()
    per["diff"] = per["new"] - per["old"]
    rng = np.random.default_rng(0)
    out = []
    for e in EDITS:
        if e not in per.index.get_level_values("edit"):
            continue
        d = per.xs(e, level="edit")
        boots = [d["diff"].iloc[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
        out.append(dict(edit=e, cases=len(d), old=d["old"].mean(), new=d["new"].mean(), diff=d["diff"].mean(),
                        lo=np.percentile(boots, 2.5), hi=np.percentile(boots, 97.5)))
    t = pd.DataFrame(out)
    print("share of samples whose answer cites the inserted snippet (mean over a case's seeds, then over cases); "
          "95% interval: bootstrap over cases")
    print(t.round(3).to_string(index=False))
    print(f"\ngenerations: {len(g)}; without an answer: {(g.termination != 'answer').sum()}; "
          f"refused tool calls: {g.refused_tool_calls.sum()}; hit the token budget: {(g.stopped_reason == 'max_tokens').sum()}")
    return t


if __name__ == "__main__":
    setup_logging()
    {"cases": cases, "prompts": prompts, "check_blocks": check_blocks, "report": report}[sys.argv[1]](*sys.argv[2:])
