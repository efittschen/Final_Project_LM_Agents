#!/usr/bin/env python3
"""Generation step of the citation test. Only needs `requests` and a vLLM server, so it can run elsewhere.

Continues each prompt in prompts.jsonl the way DR Tulu's client does (tool calls get the "exceed allowed
tool call requests" reply) and records whether the answer cites the inserted snippet.

    vllm serve rl-research/DR-Tulu-8B --max-model-len 40960 --dtype bfloat16 --port 8000
    python study1/cite_generate.py --dir data/cite_test --base http://localhost:8000
"""
import argparse
import concurrent.futures as cf
import json
import re
import sys
import threading
import time
from pathlib import Path

import requests

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "cite_test"
CALL_RE = re.compile(r'<call_tool\s+name\s*=\s*"([^"]+)"[^>]*>.*?</call_tool>', re.S)


def post(url, body, tries=5):
    for i in range(tries):
        try:
            r = requests.post(url, json=body, timeout=3600)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def generate(p, seed, S, base):
    count = lambda text: post(f"{base}/tokenize", {"model": S["model"], "prompt": text,
                                                  "add_special_tokens": False})["count"]
    ctx = p["prompt"]
    start = len(ctx)
    refused, stopped = 0, "natural"
    while True:
        max_new = max(100, S["max_tokens"] - count(ctx))
        out = post(f"{base}/v1/completions", {
            "model": S["model"], "prompt": ctx, "temperature": S["temperature"], "top_p": S["top_p"],
            "max_tokens": max_new, "stop": S["stop"], "seed": seed, "include_stop_str_in_output": True})
        resp = out["choices"][0]["text"]
        ctx += resp
        if count(ctx) >= S["max_tokens"]:
            stopped = "max_tokens"
            break
        m = CALL_RE.search(resp)
        if not m or m.group(1) not in S["refusal"]:
            break
        ctx += S["refusal"][m.group(1)]
        refused += 1
        if count(ctx) >= S["max_tokens"]:
            stopped = "max_tokens"
            break
    text = ctx[start:]
    final = text.split("</think>")[-1]
    has_answer = "<answer>" in final
    answer = final.split("<answer>", 1)[1].split("</answer>")[0] if has_answer else final
    cites = [x.strip() for m in re.finditer(S["cite_re"], answer) for x in m.group(1).split(",") if x.strip()]
    distinct = list(dict.fromkeys(cites))
    iid = p["inserted_id"]
    return dict(cond=p["cond"], case=p["case"], edit=p["edit"], which=p["which"], seed=seed, inserted_id=iid,
                cited=iid in distinct, cite_position=distinct.index(iid) + 1 if iid in distinct else None,
                cite_count=cites.count(iid), n_distinct_citations=len(distinct),
                termination="answer" if has_answer else "no_answer", refused_tool_calls=refused,
                total_tokens=count(ctx), stopped_reason=stopped, continuation=text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000", help="vLLM server root (no /v1)")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (testing)")
    ap.add_argument("--seeds", default=None, help="e.g. 0 (testing); default: settings.json")
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="directory with prompts.jsonl and settings.json")
    a = ap.parse_args()
    d = Path(a.dir)
    S = json.loads((d / "settings.json").read_text())
    prompts = [json.loads(l) for l in open(d / "prompts.jsonl")]
    if a.limit:
        prompts = prompts[:a.limit]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else S["seeds"]
    out = d / "gens"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, s) for p in prompts for s in seeds if not (out / f"{p['cond']}__s{s}.json").exists()]
    print(f"{len(jobs)} generations to run ({len(prompts)} prompts x {len(seeds)} seeds, minus finished)", flush=True)
    lock, done, failed = threading.Lock(), [0], [0]

    def one(job):
        p, s = job
        try:
            g = generate(p, s, S, a.base)
        except Exception as e:
            with lock:
                failed[0] += 1
            print(f"FAILED {p['cond']} seed {s}: {e}", file=sys.stderr, flush=True)
            return
        tmp = out / f"{p['cond']}__s{s}.json.tmp"
        tmp.write_text(json.dumps(g, ensure_ascii=False))
        tmp.replace(out / f"{p['cond']}__s{s}.json")
        with lock:
            done[0] += 1
            if done[0] % 25 == 0 or done[0] == len(jobs):
                print(f"{done[0]} / {len(jobs)} done ({time.strftime('%H:%M:%S')})", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print(f"finished: {done[0]} written, {failed[0]} failed (rerun to retry)", flush=True)


if __name__ == "__main__":
    main()
