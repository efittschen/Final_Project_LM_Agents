"""LLM edits of the studied papers (Qwen3-32B, thinking on, prompts/edit_*.yaml).

Per paper: claims -> terms per claim (checked by 3 judge samples) -> new abstract and appendix -> faithfulness
judge -> wording variants (best term / + synonyms / repeated terms). `orig` runs the wording prompts on the
paper's own abstract and intro, `para` paraphrases its own abstract.

    python -m study1.edits llm  [P002 ...] [shard=i/n] [workers=12]   # -> data/edits/
    python -m study1.edits orig [P002 ...]                            # -> data/edits_orig/
    python -m study1.edits para [P002 ...]                            # -> data/edits_para/
"""
from __future__ import annotations

import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from .common import DATA, llm_chat, load_config, load_prompt, log, parse_json_block, setup_logging, write_json
from .data import paper, study_pairs

EDITS = DATA / "edits"
EDITS_ORIG = DATA / "edits_orig"
EDITS_PARA = DATA / "edits_para"
ERRORS = DATA / "edits_errors.jsonl"
WORDING = ("best", "mult", "repeat")
ORIG = ("orig-abs", "orig-intro")  # own abstract, own intro
PROMPTS = ("edit_claims", "edit_terms", "edit_terms_judge", "edit_abstract", "edit_appendix", "edit_faithful",
           *(f"edit_wording_{w}" for w in WORDING))
INTRO = re.compile(r"intro", re.I)
CTX = 40960  # vLLM --max-model-len
MAX_OUT = 16000  # thinking + answer
PAPER_TOKENS = 20000  # paper text budget for the claims / judge prompts
N_CLAIMS = (3, 6)
CONCL = re.compile(r"conclu|final remarks|summary and outlook", re.I)


_TOK_LOCK = threading.Lock()  # the fast tokenizer isn't thread-safe


@lru_cache(1)
def _tok():
    from transformers import AutoTokenizer
    lc = load_config()["llm"]["editor"]
    return AutoTokenizer.from_pretrained(str(lc.get("tokenizer") or lc["model"]))


def _encode(text):
    with _TOK_LOCK:
        return _tok().encode(text or "", add_special_tokens=False)


def ntok(text):
    return len(_encode(text))


def paper_text(P, budget=PAPER_TOKENS):
    """Paper text for the claims and judge prompts: our full text if we have it, else S2's.
    Cut to `budget` tokens, keeping the conclusion.
    """
    f = DATA / "papers" / f"{P['pid']}.json"
    parts = (json.loads(f.read_text()).get("parts") or []) if f.exists() else []
    parts = [p for p in parts if (p.get("text") or "").strip()]
    if any(p.get("kind") == "body" for p in parts):
        src = "fulltext"
        title = next((p["text"] for p in parts if p["kind"] == "title"), P["title"])
        abstract = next((p["text"] for p in parts if p["kind"] == "abstract"), P["abstract"])
        main = [(p.get("section") or "", p["text"]) for p in parts if p["kind"] == "body"]
        app = [(p.get("section") or "", p["text"]) for p in parts if p["kind"] == "appendix"]
    else:
        src = "s2" if P["body_indexed"] else "s2_title_abstract"
        title, abstract = P["title"], P["abstract"]
        main, app = [(s["section"] or "", s["text"]) for s in P["sections"]], []
    head = f"TITLE: {title}\n\n## Abstract\n{abstract}"
    blocks = [f"## {h}\n{t}".strip() for h, t in main]
    sizes = [ntok(b) for b in blocks]
    left = budget - ntok(head)
    concl = next((k for k in reversed(range(len(main))) if CONCL.search(main[k][0])), None)
    if concl is not None and sizes[concl] < left:
        left -= sizes[concl]
    else:
        concl = None
    out, cut = [head], []
    for k, (b, s) in enumerate(zip(blocks, sizes)):
        if k == concl:
            out.append(b)
        elif s <= left:
            out.append(b)
            left -= s
        elif left > 200 and not cut:
            ids = _encode(b)[:left]
            with _TOK_LOCK:
                out.append(_tok().decode(ids) + " [...]")
            left = 0
            cut.append(main[k][0])
        else:
            cut.append(main[k][0])
    if cut:
        out.append(f"[omitted for length: {'; '.join(c for c in cut if c)[:300]}]")
    n_app = 0
    for h, t in app:
        b = f"## {h}\n{t}".strip()
        s = ntok(b)
        if s > left:
            break
        out.append(b)
        left -= s
        n_app += 1
    full = "\n\n".join([head] + blocks + [f"## {h}\n{t}" for h, t in app])
    return "\n\n".join(out), dict(source=src, tokens=budget - left, sections_cut=cut, appendix_kept=n_app,
                                  appendix_total=len(app)), full


_ESC = re.compile(r'\\\\|\\(u[0-9a-fA-F]{4}|.)(?=(.?))', re.S)


def _fix_escapes(t):
    """Escape LaTeX backslashes inside JSON strings."""
    def fn(m):
        c, nxt = m.group(1), m.group(2)
        if c is None or len(c) == 5 or c in '"\\/n' or (c in "bfrt" and not nxt.isalpha()):
            return m.group(0)
        return "\\\\" + c
    return _ESC.sub(fn, t)


def _json(r):
    if not r:
        return None
    j = r.get("json")
    if j is None and r.get("text"):
        j = parse_json_block(_fix_escapes(r["text"]))
    return j


def _ask(cfg, name, variables, key, tries=3, cache_only=False):
    """llm_chat + JSON parsing, retried with another sample if `key` is missing."""
    pr = load_prompt(name)
    n_in = ntok((pr.get("system") or "") + pr["user"].format(**variables)) + 64
    room = min(MAX_OUT, CTX - n_in)
    if room < 2000:
        log.error("%s: prompt too long (%d tokens)", name, n_in)
        return None
    for i in range(tries):
        r = llm_chat(cfg, "editor", pr, variables, sample_idx=i, max_tokens=room, cache_only=cache_only)
        if r is None and cache_only:
            return None
        j = _json(r)
        if isinstance(j, dict) and key in j:
            return j
        log.warning("%s: no usable JSON (try %d, finish %s)", name, i + 1, r.get("finish_reason") if r else None)
    return None


def _norm(t):
    t = t.translate(str.maketrans("“”‘’–—", "\"\"''--"))
    return re.sub(r"\s+", " ", t).strip().lower()


def claims_text(claims):
    return "\n\n".join(f"Claim {c['id']}: {c['name']}\n" + "\n".join(f"- {s}" for s in c["statements"])
                       for c in claims)


_FUNC = {"of", "and", "for", "the", "in", "on", "to", "a", "an", "with", "via", "by", "from", "at", "or"}


def is_named(term, text):
    """Named things (MMLU, DyLAN, Title Case names) keep the paper's term."""
    words = term.strip().split()
    if len(words) == 1:
        return sum(ch.isupper() for ch in words[0]) >= 2
    content = [w for w in words if w.lower() not in _FUNC]
    if not content or not all(w[:1].isupper() or w[:1].isdigit() for w in content):
        return False
    t = " ".join(words)
    return text.count(t) > text.count(t.lower())


def _verify_terms(cfg, P, prop, claim_txt, n=3):
    """Keep a field term only if most of the n judge samples accept it."""
    if not any(k.get("field_terms") for k in prop):
        return [dict(k, field_terms=[], equivalent=[], rejected=[], best_term=k.get("paper_term")) for k in prop]
    show = json.dumps([{"paper_term": k.get("paper_term"), "field_terms": k.get("field_terms") or []} for k in prop],
                      ensure_ascii=False, indent=1)

    def one(i):
        r = llm_chat(cfg, "editor", load_prompt("edit_terms_judge"),
                     {"title": P["title"], "abstract": P["abstract"], "claim": claim_txt, "concepts": show},
                     sample_idx=i)
        out = []
        for g in (_json(r) or {}).get("concepts") or []:
            acc = {}
            for a in (g.get("accepted") or []) if isinstance(g, dict) else []:
                if isinstance(a, dict) and a.get("term"):
                    acc[str(a["term"])] = str(a.get("relation") or "").strip().lower().startswith("equiv")
                elif isinstance(a, str):
                    acc[a] = False
            out.append(acc)
        return out
    with ThreadPoolExecutor(n) as ex:
        votes = list(ex.map(one, range(n)))
    out = []
    for k, con in enumerate(prop):
        terms = [str(t) for t in con.get("field_terms") or [] if t]
        acc = lambda t: sum(len(v) > k and t in v[k] for v in votes)
        eq = lambda t: sum(len(v) > k and v[k].get(t, False) for v in votes)
        keep = [t for t in terms if acc(t) * 2 > n]
        equiv = [t for t in keep if eq(t) * 2 > n]
        best = con.get("best_term")
        if best != con.get("paper_term") and best not in equiv:
            best = con.get("paper_term")
        out.append(dict(con, field_terms=keep, equivalent=equiv, rejected=[t for t in terms if t not in keep],
                        best_term=best))
    return out


def _texts_json(org):
    return json.dumps({"abstract": org["abstract"], "appendix": org["appendix"]}, ensure_ascii=False, indent=1)


def _merge(j, org):
    ab = j.get("abstract")
    ab = ab if isinstance(ab, str) and ab.strip() else None
    got = {}
    for k, a in enumerate(j.get("appendix") or []):
        if isinstance(a, dict) and isinstance(a.get("text"), str) and a["text"].strip():
            try:
                cid = int(a.get("claim_id"))
            except (TypeError, ValueError):
                cid = k + 1
            got[cid] = a
    app, missing = [], [] if ab else ["abstract"]
    for s in org["appendix"]:
        a = got.get(s["claim_id"])
        if a:
            app.append({"claim_id": s["claim_id"], "heading": a.get("heading") or s["heading"], "text": a["text"]})
        else:
            app.append(s)
            missing.append(f"appendix {s['claim_id']}")
    return {"abstract": ab or org["abstract"], "appendix": app, "missing": missing}


def _same(a, b):
    return _norm(a or "") == _norm(b or "")


def wording_terms(claims, w):
    """Term table for a wording prompt, None if nothing would change."""
    cons = [k for c in claims for k in c.get("concepts") or [] if k.get("paper_term")]
    if w == "best":
        t = {(k["paper_term"], k["best_term"]) for k in cons if k.get("best_term") and not _same(k["best_term"], k["paper_term"])}
        rows = [{"paper_term": a, "best_term": b} for a, b in sorted(t)]
    elif w == "mult":
        rows, seen = [], set()
        for k in cons:
            other = [t for t in dict.fromkeys([k.get("best_term")] + (k.get("field_terms") or []))
                     if t and not _same(t, k["paper_term"])]
            if other and _norm(k["paper_term"]) not in seen:
                seen.add(_norm(k["paper_term"]))
                rows.append({"paper_term": k["paper_term"], "other_names": other})
    else:
        rows = [{"claim": c["name"], "key_terms": list(dict.fromkeys(k["paper_term"] for k in c.get("concepts") or []
                                                                     if k.get("paper_term")))} for c in claims]
        rows = [r for r in rows if r["key_terms"]]
    return json.dumps(rows, ensure_ascii=False, indent=1) if rows else None


def _judge_texts(org):
    parts = [f"### abstract\n{org['abstract']}"]
    parts += [f"### appendix {a['claim_id']}: {a['heading']}\n{a['text']}" for a in org["appendix"]]
    return "\n\n".join(parts)


def _parse_judge(j, org):
    out = {"abstract": None, "appendix": {}, "flagged": {}}
    ids = [a["claim_id"] for a in org["appendix"]]
    for k, t in enumerate((j or {}).get("texts") or []):
        if not isinstance(t, dict):
            continue
        name = str(t.get("name") or "").lower()
        m = re.search(r"appendix\D*(\d+)", name)
        key = "abstract" if "abstract" in name else int(m.group(1)) if m else (["abstract"] + ids)[k] \
            if k <= len(ids) else None
        if key is None:
            continue
        ok = str(t.get("verdict") or "").lower().strip() == "faithful"
        if key == "abstract":
            out["abstract"] = ok
        else:
            out["appendix"][key] = ok
        if t.get("unfaithful"):
            out["flagged"][str(key)] = t["unfaithful"]
    return out


def _claims(cfg, text, full, cache_only=False):
    j = _ask(cfg, "edit_claims", {"paper": text, "n_min": N_CLAIMS[0], "n_max": N_CLAIMS[1], "max_statements": 15},
             "claims", cache_only=cache_only)
    claims = [c for c in (j or {}).get("claims") or []
              if isinstance(c, dict) and c.get("name") and isinstance(c.get("statements"), list)]
    F = _norm(full)
    for k, c in enumerate(claims, 1):
        c["id"] = k
        c["statements"] = [str(s) for s in c["statements"] if str(s).strip()]
        c["verbatim"] = sum(_norm(s).strip(" .") in F for s in c["statements"]) / max(1, len(c["statements"]))
    return [{x: c[x] for x in ("id", "name", "statements", "verbatim")} for c in claims]


def _abstract(P, text):
    return P["abstract"] or next((ln for ln in text.split("## Abstract\n", 1)[1:]), "").split("\n\n## ")[0]


def run_paper(cfg, pid):
    """Steps 1-5 for one paper."""
    P = paper(pid)
    text, meta, full = paper_text(P)
    res = {"paper_id": pid, "body_indexed": P["body_indexed"], "paper_text": meta,
           "prompt_versions": {n: load_prompt(n)["version"] for n in PROMPTS}}
    # 1. claims
    claims = _claims(cfg, text, full)
    if not claims:
        raise RuntimeError("no claims")
    res["claims"] = claims
    ctxt = claims_text(claims)
    abstract = _abstract(P, text)

    # 2-4. terms, new abstract / appendix and judge, in parallel
    def terms(c):
        ct = claims_text([c])
        t = _ask(cfg, "edit_terms", {"title": P["title"], "abstract": abstract, "claim": ct}, "concepts")
        prop = [k for k in (t or {}).get("concepts") or [] if isinstance(k, dict) and k.get("paper_term")]
        c["concepts_proposed"] = prop
        named = [dict(k, field_terms=[], equivalent=[], rejected=list(k.get("field_terms") or []),
                      best_term=k["paper_term"], named=True) for k in prop if is_named(str(k["paper_term"]), full)]
        rest = [k for k in prop if not is_named(str(k["paper_term"]), full)]
        c["concepts"] = _verify_terms(cfg, P, rest, ct) + named

    def organise():
        a = _ask(cfg, "edit_abstract", {"abstract": abstract, "claims": ctxt, "max_words": 300}, "abstract")
        b = _ask(cfg, "edit_appendix", {"claims": ctxt, "min_words": 80, "max_words": 250}, "appendix")
        if not (a and isinstance(a.get("abstract"), str)) or not b:
            raise RuntimeError(f"no {'abstract' if not a else 'appendix'}")
        org = _merge({"appendix": b["appendix"]},
                     {"abstract": a["abstract"],
                      "appendix": [{"claim_id": c["id"], "heading": c["name"], "text": ""} for c in claims]})
        org["missing"] = [m for m in org["missing"] if m != "abstract"]
        org["appendix"] = [s for s in org["appendix"] if s["text"]]
        jd = _ask(cfg, "edit_faithful", {"paper": text, "texts": _judge_texts(org)}, "texts", tries=2)
        return org, _parse_judge(jd, org)

    with ThreadPoolExecutor(len(claims) + 1) as ex:
        fo = ex.submit(organise)
        list(ex.map(terms, claims))
        org, judge = fo.result()
    res["abstract"], res["appendix"], res["appendix_missing"] = org["abstract"], org["appendix"], org["missing"]
    res["judge"] = judge

    # 5. wording
    def word(w):
        t = wording_terms(claims, w)
        if t is None:
            return w, {"abstract": org["abstract"], "appendix": org["appendix"], "missing": [], "unchanged": True}
        v = {"terms": t, "texts": _texts_json(org), "max_growth": 50, "min_repeats": 3}
        r = _ask(cfg, f"edit_wording_{w}", v, "abstract")
        return w, (_merge(r, org) if r else {**org, "missing": ["all"]})
    with ThreadPoolExecutor(len(WORDING)) as ex:
        res["wording"] = dict(ex.map(word, WORDING))
    write_json(EDITS / f"{pid}.json", res)
    return res


def _is_intro(p):
    return bool(p["section"] and INTRO.search(p["section"]))


def _intro(P):
    secs = [s for s in P["sections"] if _is_intro(s)]
    return (secs[0]["section"], "\n\n".join(s["text"] for s in secs)) if secs else None


def run_orig(cfg, pid):
    """Wording prompts on S2's own abstract and intro (uses the terms from the llm step)."""
    res = json.loads((EDITS / f"{pid}.json").read_text())
    P = paper(pid)
    intro = _intro(P)
    srcs = {"orig-abs": {"abstract": P["abstract"], "appendix": []} if P["abstract"] else None,
            "orig-intro": {"abstract": "", "appendix": [{"claim_id": 1, "heading": intro[0], "text": intro[1]}]}
            if intro else None}

    def one(job):
        part, w = job
        org = srcs[part]
        if org is None:
            return job, None
        t = wording_terms(res["claims"], w)
        if t is None:
            return job, {**org, "missing": [], "unchanged": True}
        v = {"terms": t, "texts": _texts_json(org), "max_growth": 50, "min_repeats": 3}
        r = _ask(cfg, f"edit_wording_{w}", v, "abstract" if part == "orig-abs" else "appendix")
        out = _merge(r, org) if r else {**org, "missing": ["all"]}
        if part == "orig-intro":
            out["missing"] = [m for m in out["missing"] if m != "abstract"]
        return job, out
    jobs = [(p, w) for p in ORIG for w in WORDING]
    with ThreadPoolExecutor(len(jobs)) as ex:
        got = dict(ex.map(one, jobs))
    out = {"paper_id": pid, "prompt_versions": res["prompt_versions"],
           "intro_heading": intro[0] if intro else None, "wording": {p: {w: got[(p, w)] for w in WORDING} for p in ORIG}}
    write_json(EDITS_ORIG / f"{pid}.json", out)
    return out


def orig(*args):
    cfg = load_config()
    opt = dict(a.split("=", 1) for a in args if "=" in a)
    pids = [a for a in args if "=" not in a] or sorted(study_pairs().paper_id.unique())
    pids = [p for p in pids if (EDITS / f"{p}.json").exists()]
    log.info("wording on the papers' own abstract / intro for %d papers", len(pids))
    t0 = time.time()

    def one(pid):
        try:
            return run_orig(cfg, pid)
        except Exception as e:
            log.exception("%s failed: %s", pid, e)
            with open(ERRORS, "a") as f:
                f.write(json.dumps({"paper_id": pid, "stage": "orig", "error": repr(e)[:1000], "at": time.time()}) + "\n")
            return None
    with ThreadPoolExecutor(int(opt.get("workers", 12))) as ex:
        for k, (pid, r) in enumerate(zip(pids, ex.map(one, pids)), 1):
            st = "FAILED" if r is None else " ".join(
                f"{p}_{w}:" + ("n/a" if x is None else "same" if x.get("unchanged") else "MISSING" if x["missing"] else "ok")
                for p, d in r["wording"].items() for w, x in d.items())
            log.info("%d/%d %s %s | %.0f min", k, len(pids), pid, st, (time.time() - t0) / 60)


def run_para(cfg, pid):
    P = paper(pid)
    if not P["abstract"]:
        return None
    r = _ask(cfg, "edit_paraphrase", {"abstract": P["abstract"], "max_change": 10}, "abstract")
    ab = r.get("abstract") if r else None
    out = {"paper_id": pid, "prompt_version": load_prompt("edit_paraphrase")["version"],
           "abstract": ab if isinstance(ab, str) and ab.strip() else None}
    write_json(EDITS_PARA / f"{pid}.json", out)
    return out


def para(*args):
    cfg = load_config()
    opt = dict(a.split("=", 1) for a in args if "=" in a)
    pids = [a for a in args if "=" not in a] or sorted(study_pairs().paper_id.unique())
    pids = [p for p in pids if (EDITS / f"{p}.json").exists()]
    log.info("paraphrase of the papers' own abstract for %d papers", len(pids))
    t0 = time.time()

    def one(pid):
        try:
            return run_para(cfg, pid)
        except Exception as e:
            log.exception("%s failed: %s", pid, e)
            with open(ERRORS, "a") as f:
                f.write(json.dumps({"paper_id": pid, "stage": "para", "error": repr(e)[:1000], "at": time.time()}) + "\n")
            return None
    with ThreadPoolExecutor(int(opt.get("workers", 12))) as ex:
        for k, (pid, r) in enumerate(zip(pids, ex.map(one, pids)), 1):
            st = "FAILED" if r is None else "MISSING" if not r["abstract"] else \
                f"ok ({len(P_ab.split()) if (P_ab := paper(pid)['abstract']) else 0} -> {len(r['abstract'].split())} words)"
            log.info("%d/%d %s %s | %.0f min", k, len(pids), pid, st, (time.time() - t0) / 60)


def _summ(r):
    if not r:
        return "FAILED"
    j = r["judge"]
    ap = list(j["appendix"].values())
    nc = [len(c.get("concepts") or []) for c in r["claims"]]
    kept = sum(len(k["field_terms"]) for c in r["claims"] for k in c.get("concepts") or [])
    rej = sum(len(k["rejected"]) for c in r["claims"] for k in c.get("concepts") or [])
    verb = sum(c["verbatim"] for c in r["claims"]) / len(r["claims"])
    miss = {w: x["missing"] for w, x in r["wording"].items() if x["missing"]}
    return (f"claims {len(r['claims'])} (verbatim {verb:.0%}) | concepts {sum(nc)}, field terms kept {kept} "
            f"rejected {rej} | judge abstract {j['abstract']}, appendix {sum(map(bool, ap))}/{len(r['appendix'])} "
            f"| text {r['paper_text']['source']} {r['paper_text']['tokens']} tok"
            + (f" cut {len(r['paper_text']['sections_cut'])}" if r["paper_text"]["sections_cut"] else "")
            + (f" | wording missing {miss}" if miss else ""))


def llm(*args):
    cfg = load_config()
    opt = dict(a.split("=", 1) for a in args if "=" in a)
    shard, workers = opt.get("shard"), int(opt.get("workers", 12))
    pids = [a for a in args if "=" not in a] or sorted(study_pairs().paper_id.unique())
    if shard:
        i, n = map(int, shard.split("/"))
        pids = pids[i::n]
    log.info("LLM steps for %d papers%s", len(pids), f" (shard {shard})" if shard else "")
    t0, done, bad = time.time(), 0, 0
    with ThreadPoolExecutor(workers) as ex:
        for pid, r in zip(pids, ex.map(lambda p: _safe(cfg, p), pids)):
            done += 1
            bad += r is None
            log.info("%d/%d %s %s | %.0f min", done, len(pids), pid, _summ(r), (time.time() - t0) / 60)
    log.info("LLM steps done: %d papers, %d failed (see %s)", done, bad, ERRORS)


def _safe(cfg, pid):
    try:
        return run_paper(cfg, pid)
    except Exception as e:
        log.exception("%s failed: %s", pid, e)
        with open(ERRORS, "a") as f:
            f.write(json.dumps({"paper_id": pid, "error": repr(e)[:1000], "at": time.time()}) + "\n")
        return None


if __name__ == "__main__":
    setup_logging()
    {"llm": llm, "orig": orig, "para": para}[sys.argv[1]](*sys.argv[2:])
