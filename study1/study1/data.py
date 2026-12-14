"""Readers for the prepared inputs."""
from __future__ import annotations

import json

import pandas as pd

from .common import DATA

RUNS = DATA / "runs" / "runs_s2_only.jsonl"
RAW = DATA / "s2_passages"


def runs():
    for line in open(RUNS):
        yield json.loads(line)


def searches(max_seed=9):
    """{query_id: [(seed, step, query, limit)]} for the S2 searches of runs with seed <= max_seed."""
    out = {}
    for r in runs():
        if r["seed"] <= max_seed:
            for s in r["searches"]:
                if s["backend"] == "semantic_scholar" and s["request"]["query"].strip():
                    out.setdefault(r["query_id"], []).append((r["seed"], s["step"], s["request"]["query"],
                                                              int(s["request"].get("limit") or 10)))
    return out


def study_pairs():
    P = pd.read_parquet(DATA / "pairs.parquet")
    return P[P.studied].copy()


def paper(pid):
    """Title, abstract, body passages and sections of a paper as S2 has it."""
    title = abstract = None
    ps = []
    for d in json.loads((RAW / f"{pid}.json").read_text()).get("data") or []:
        sn = d["snippet"]
        k = sn["snippetKind"]
        if k == "title":
            title = sn["text"]
        elif k == "abstract":
            abstract = sn["text"]
        else:
            off = sn.get("snippetOffset") or {}
            ps.append(dict(section=sn.get("section"), start=off.get("start"), end=off.get("end"), text=sn["text"]))
    ps.sort(key=lambda p: p["start"])
    secs = []
    for p in ps:
        s = secs[-1] if secs else None
        if s and s["section"] == p["section"] and p["start"] <= s["end"]:
            s["text"] += p["text"][s["end"] - p["start"]:]
            s["end"] = max(s["end"], p["end"])
        else:
            secs.append(dict(section=p["section"], start=p["start"], end=p["end"], text=p["text"]))
    return dict(pid=pid, title=title or "", abstract=abstract or "", passages=ps, sections=secs, body_indexed=bool(ps))
