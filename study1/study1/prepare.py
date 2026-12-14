"""Fetch the inputs.

    python -m study1.prepare papers     # full text -> data/papers/
    python -m study1.prepare ids        # S2 corpus ids -> data/s2_ids.csv
    python -m study1.prepare passages   # all S2 passages of each paper -> data/s2_passages/
    python -m study1.prepare pairs      # studied pairs -> data/pairs.parquet
    python -m study1.prepare lists      # S2 top 100 for every agent query -> data/lists.jsonl

ids, passages and lists call S2, run them one at a time.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from difflib import SequenceMatcher

import pandas as pd

from .common import DATA, http_get_bytes, http_request, load_config, load_env, log, setup_logging, write_json

CSV = DATA / "candidates.csv"
RUNS = DATA / "runs"
PAPERS = DATA / "papers"
RAW = DATA / "s2_passages"
LISTS = DATA / "lists.jsonl"
S2 = "https://api.semanticscholar.org/graph/v1"
STRONG = ("primary_paper_seed", "survey_section_cited_candidate")  # seed paper, survey-cited paper


def norm(t):
    return re.sub(r"[^a-z0-9]", "", str(t or "").lower())


def sim(a, b):
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def runs(setup="s2_only"):
    for line in open(RUNS / f"runs_{setup}.jsonl"):
        yield json.loads(line)


def publisher_pdf(url: str) -> str | None:
    u = url.rstrip("/")
    if "aclanthology.org" in u:
        return u + ".pdf"
    m = re.match(r"(https://proceedings\.mlr\.press/v\d+)/([^/]+)\.html$", u)
    if m:
        return f"{m.group(1)}/{m.group(2)}/{m.group(2)}.pdf"
    m = re.match(r"(https://(?:papers\.nips\.cc|proceedings\.neurips\.cc)/paper_files/paper/\d+)/hash/([0-9a-f]+)-"
                 r"Abstract-(.+)\.html$", u)
    if m:
        return f"{m.group(1)}/file/{m.group(2)}-Paper-{m.group(3)}.pdf"
    m = re.search(r"nature\.com/articles/([^/?#]+)", u) or re.search(r"doi\.org/10\.1038/([^/?#]+)", u)
    if m:
        return f"https://www.nature.com/articles/{m.group(1)}.pdf"
    return None


STOP = {"the", "and", "for", "with", "via", "from", "are", "how", "what", "when", "which", "its", "into", "our", "can",
        "does", "why", "who", "not", "but", "all", "any", "their", "this", "that", "under", "over", "than", "more"}


def arxiv_by_title(cfg, title):
    """arXiv id with a matching title (>= 0.92). Stop words make the arXiv search return nothing."""
    import xml.etree.ElementTree as ET
    q = re.sub(r"[^\w\s]", " ", title)
    q = " AND ".join(f"ti:{w}" for w in q.split() if len(w) > 2 and w.lower() not in STOP)[:900]
    r = http_request("GET", "http://export.arxiv.org/api/query", params={"search_query": q, "max_results": 5},
                     cfg=cfg, expect_json=False)
    if r["status"] != 200:
        return None, 0.0
    ns = {"a": "http://www.w3.org/2005/Atom"}
    best = (None, 0.0)
    for e in ET.fromstring(r["body"]).findall("a:entry", ns):
        t = " ".join(e.find("a:title", ns).text.split())
        s = SequenceMatcher(None, norm(t), norm(title)).ratio()
        aid = re.sub(r"v\d+$", "", e.find("a:id", ns).text.rsplit("/abs/", 1)[-1])
        if s > best[1]:
            best = (aid, s)
    return best if best[1] >= 0.92 else (None, best[1])


def papers():
    from .fulltext import get_fulltext
    cfg = load_config()
    c = pd.read_csv(CSV).drop_duplicates("paper_id")
    rows = []
    for i, r in enumerate(c.itertuples(), 1):
        pid, url, title = r.paper_id, r.paper_url, r.paper_title
        m = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", url)
        aid, how = (m.group(1), "csv_url") if m else (None, None)
        if not aid:
            aid, _ = arxiv_by_title(cfg, title)
            how = "title_search" if aid else None
        pub = publisher_pdf(url) if not m else None
        pdf_src = None
        for src in [s for s in (pub, f"https://arxiv.org/pdf/{aid}" if aid else None) if s]:
            st, blob = http_get_bytes(src, cfg=cfg)
            if st == 200 and blob.startswith(b"%PDF"):
                pdf_src = src
                break
        if not pdf_src and not aid and not pub:  # landing page might be a PDF
            st, blob = http_get_bytes(url, cfg=cfg)
            if st == 200 and blob.startswith(b"%PDF"):
                pdf_src = url
        parts, access = get_fulltext(cfg, arxiv_id=aid, pdf_url=pdf_src if not aid else None, title=title)
        write_json(PAPERS / f"{pid}.json", {"paper_id": pid, "title": title, "text_access": access, "arxiv_id": aid,
                                            "parts": parts})
        rows.append({"paper_id": pid, "title": title, "url": url, "arxiv_id": aid, "arxiv_how": how,
                     "pdf_source": pdf_src, "text_access": access, "n_parts": len(parts),
                     "n_chars": sum(len(p["text"]) for p in parts)})
        log.info("%3d/%d %s %-12s text=%s %s", i, len(c), pid, aid, access, title[:60])
    pd.DataFrame(rows).to_csv(DATA / "papers.csv", index=False)


def _url_ids(url) -> set[str]:
    u = str(url or "")
    ids = set()
    m = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", u)
    if m:
        ids.add("ARXIV:" + m.group(1))
    m = re.search(r"aclanthology\.org/([A-Za-z0-9.\-]+?)(?:\.pdf)?/?$", u)
    if m:
        ids.add("ACL:" + m.group(1).lower())
    m = re.search(r"doi\.org/(10\.[^?#\s]+)", u)
    if m:
        ids.add("DOI:" + m.group(1).lower().rstrip("/"))
    m = re.search(r"nature\.com/articles/([^/?#\s]+)", u)
    if m:
        ids.add("DOI:10.1038/" + m.group(1).lower())
    return ids


def _title_matcher(cand):
    """Exact, '...'-prefix or fuzzy (>= 0.92) title match to a candidate paper."""
    titles = {norm(t): p for t, p in zip(cand.paper_title, cand.paper_id)}
    memo = {}

    def match(t):
        if t in memo:
            return memo[t]
        t0 = str(t or "")
        trunc = bool(re.search(r"(\.\.\.|…)\s*$", t0))
        nt = norm(re.sub(r"\s*(\.\.\.|…)\s*$", "", t0))
        p = None
        if len(nt) >= 15:
            if nt in titles:
                p = titles[nt]
            elif trunc and len(nt) >= 25 and len(hits := {q for k, q in titles.items() if k.startswith(nt)}) == 1:
                p = hits.pop()
            else:
                best = 0.0
                for k, q in titles.items():
                    sm = SequenceMatcher(None, nt, k)
                    if sm.real_quick_ratio() >= 0.92 and sm.quick_ratio() >= 0.92 and sm.ratio() > best:
                        best, p = sm.ratio(), q
                p = p if best >= 0.92 else None
        memo[t] = p
        return p
    return match


def _ext_ids(url, arxiv_id):
    ids = []
    if isinstance(arxiv_id, str) and arxiv_id:
        ids.append("ARXIV:" + arxiv_id)
    m = re.search(r"aclanthology\.org/([A-Za-z0-9.\-]+?)/?$", url)
    if m:
        ids.append("ACL:" + m.group(1))
    m = re.search(r"doi\.org/(10\.[^?#\s]+)", url)
    if m:
        ids.append("DOI:" + m.group(1))
    m = re.search(r"nature\.com/articles/([^/?#]+)", url)
    if m:
        ids.append("DOI:10.1038/" + m.group(1))
    return ids


def _s2_headers():
    return {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}


def _papers_batch(cfg, ids, fields):
    out = []
    for i in range(0, len(ids), 500):
        chunk = ids[i:i + 500]
        try:
            r = http_request("POST", f"{S2}/paper/batch", params={"fields": fields}, json_body={"ids": chunk},
                             headers=_s2_headers(), cfg=cfg, max_retries=12 if os.environ.get("S2_API_KEY") else 40)
        except RuntimeError as e:
            log.warning("paper batch failed (%s); %d ids left unresolved", e, len(chunk))
            r = {"status": -1}
        out.extend(r["body"] if r["status"] == 200 else [None] * len(chunk))
    return out


def ids():
    cfg = load_config()
    cand = pd.read_csv(CSV).drop_duplicates("paper_id")
    c = cand.set_index("paper_id")
    st = pd.read_csv(DATA / "papers.csv", dtype={"arxiv_id": str}).set_index("paper_id")
    # first: S2 results from the runs whose title matches
    url_ids = {k for u in cand.paper_url for k in _url_ids(u)}
    match, from_runs = _title_matcher(cand), {}
    for setup in ("s2_only", "s2_plus_google"):
        if not (RUNS / f"runs_{setup}.jsonl").exists():
            continue
        for r in runs(setup):
            for s in r["searches"]:
                for x in s.get("results_shown") or []:
                    cid = str(x.get("corpus_id"))
                    if cid.isdigit() and not (_url_ids(x.get("url")) & url_ids):
                        p = match(x.get("title"))
                        if p is not None:
                            from_runs.setdefault(p, cid)
    rows = {p: dict(paper_id=p, title=c.loc[p, "paper_title"], corpus_id=cid, how="runs")
            for p, cid in from_runs.items()}
    # then S2 batch lookup by external id, then S2 title match
    todo = [p for p in c.index if p not in rows]
    look = {p: _ext_ids(c.loc[p, "paper_url"], st.arxiv_id.get(p)) for p in todo}
    flat = sorted({i for v in look.values() for i in v})
    got = dict(zip(flat, _papers_batch(cfg, flat, "corpusId,title")))
    for p in todo:
        t = c.loc[p, "paper_title"]
        hit = next((got[i] for i in look[p] if got.get(i) and sim(got[i].get("title"), t) >= 0.85), None)
        how = "ext_id"
        if hit is None:
            try:
                r = http_request("GET", f"{S2}/paper/search/match", params={"query": t[:300], "fields": "corpusId,title"},
                                 headers=_s2_headers(), cfg=cfg, max_retries=6)
                code, body = r["status"], r["body"]
            except RuntimeError as e:
                log.warning("title match failed for %s: %s", p, e)
                code, body = None, None
            cand_ = (body or {}).get("data", [None])[0] if code == 200 else None
            hit, how = (cand_, "title") if cand_ and sim(cand_.get("title"), t) >= 0.85 else (None, "none")
        rows[p] = dict(paper_id=p, title=t, corpus_id=str(hit["corpusId"]) if hit else None, how=how,
                       s2_title=(hit or {}).get("title"))
    out = pd.DataFrame(rows.values()).sort_values("paper_id")
    out.to_csv(DATA / "s2_ids.csv", index=False)
    log.info("corpus ids: %s", out.how.value_counts().to_dict())


_last = [0.0]


def _snippet_raw(query, paper_ids, limit=1000, tries=60):
    import requests
    params = {"query": query[:1000], "limit": limit, "paperIds": ",".join(paper_ids)}
    for attempt in range(1, tries + 1):
        time.sleep(max(0.0, _last[0] + 1.6 - time.time()))
        _last[0] = time.time()
        try:
            r = requests.get(f"{S2}/snippet/search", params=params, headers=_s2_headers(), timeout=60)
        except (requests.Timeout, requests.ConnectionError) as e:
            what = f"network error {type(e).__name__}"
        else:
            if r.status_code == 200:
                return r.json()
            if r.status_code != 429 and r.status_code < 500:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            what = f"HTTP {r.status_code}"
        log.warning("S2 %s, try %d/%d | %s", what, attempt, tries, paper_ids[0])
        time.sleep(2 * (1 + random.random() * 0.5))
    raise RuntimeError(f"gave up after {tries} tries")


def passages(*pids):
    load_env()
    RAW.mkdir(parents=True, exist_ok=True)
    I = pd.read_csv(DATA / "s2_ids.csv", dtype={"corpus_id": str}).dropna(subset=["corpus_id"])
    if pids:
        I = I[I.paper_id.isin(pids)]
    n = 0
    for r in I.itertuples():
        f = RAW / f"{r.paper_id}.json"
        if f.exists():
            continue
        try:
            body = _snippet_raw(r.title, [f"CorpusId:{r.corpus_id}"])
        except RuntimeError as e:
            log.error("%s: %s (fetched again on the next run)", r.paper_id, e)
            continue
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(body))
        tmp.rename(f)
        n += 1
    log.info("fetched %d papers; %d of %d papers with a corpus id have their passages", n,
             sum((RAW / f"{p}.json").exists() for p in I.paper_id), len(I))


def _has_passages(pid):
    f = RAW / f"{pid}.json"
    return f.exists() and bool(json.loads(f.read_text()).get("data"))


def pairs():
    """Studied: seed or survey-cited paper that is in S2 and has passages there."""
    c = pd.read_csv(CSV)
    ids_ = pd.read_csv(DATA / "s2_ids.csv", dtype={"corpus_id": str}).set_index("paper_id").corpus_id
    c["corpus_id"] = c.paper_id.map(ids_)
    c["in_s2"] = c.corpus_id.notna()
    c["s2_passages"] = [_has_passages(p) for p in c.paper_id]
    c["studied"] = c.in_s2 & c.s2_passages & c.evidence_tier.isin(STRONG)
    P = c[["query_id", "paper_id", "corpus_id", "evidence_tier", "in_s2", "s2_passages", "studied"]]
    P.to_parquet(DATA / "pairs.parquet", index=False)
    s = P[P.evidence_tier.isin(STRONG)]
    log.info("pairs %d | seed or survey-cited %d: not in S2 %d, no S2 passages %d, studied %d (%d papers)", len(P),
             len(s), int((~s.in_s2).sum()), int((s.in_s2 & ~s.s2_passages).sum()), int(s.studied.sum()),
             s[s.studied].paper_id.nunique())


def saved_lists():
    if LISTS.exists():
        for line in open(LISTS):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def lists(limit=100):
    """Every distinct S2 query of the S2-only runs, sent again with limit 100 (the agent's filters were never forwarded)."""
    from s2rec import s2api
    load_env()
    order = {}
    for r in runs():
        for s in r["searches"]:
            q = s["request"]["query"] if s["backend"] == "semantic_scholar" else ""
            if q.strip():
                order[q] = min(order.get(q, (r["seed"], r["query_id"], s["step"])), (r["seed"], r["query_id"], s["step"]))
    done = {j["query"] for j in saved_lists()}
    todo = sorted((q for q in order if q not in done), key=order.get)
    log.info("%d distinct queries, %d already saved, %d to fetch (limit %s)", len(order), len(done & set(order)),
             len(todo), limit)
    if LISTS.exists() and LISTS.stat().st_size and not LISTS.read_bytes().endswith(b"\n"):
        with open(LISTS, "a") as f:  # close a truncated last line
            f.write("\n")
    t0, ok, bad = time.time(), 0, 0
    with open(LISTS, "a") as fo:
        for i, q in enumerate(todo, 1):
            try:
                L = s2api.fetch_s2_list(q, limit=int(limit), max_wait=2, max_retries=60)
            except Exception as e:  # retried on the next run
                log.error("giving up on this query for now: %r | %r", e, q[:80])
                bad += 1
                continue
            fo.write(json.dumps({"query": q, "fetched_at": L.fetched_at, "limit": L.limit,
                                 "rows": L.rows.to_dict("records")}, ensure_ascii=False) + "\n")
            fo.flush()
            ok += 1
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                log.info("%d/%d saved %d, failed %d | %.0f min, ETA %.0f min", i, len(todo), ok, bad, el / 60,
                         el / i * (len(todo) - i) / 60)


if __name__ == "__main__":
    setup_logging()
    {"papers": papers, "ids": ids, "passages": passages, "pairs": pairs, "lists": lists}[sys.argv[1]](*sys.argv[2:])
