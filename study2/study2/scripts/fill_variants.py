"""Unattended: bring every text condition to a quota of approved variants.

Each condition is filled on its own. After retry rounds on the existing draft files, a
condition short of the quota gets new targets that have not had that condition yet, taken
in the fixed order of the prefix-stable stratified sample (targets_sample_all.jsonl). The
batch is sized from the condition's observed pass rate, and the loop repeats until every
condition has the quota. Finally the first `quota` approved variants per condition, in
sample order, are written to variants_final.jsonl.

Readability/overlap drafts may be split across nodes by request index: --parts is a glob of
the other nodes' draft files, and the driver waits until the main draft file plus the parts
cover every request in artifacts/rewrite_requests_readability_overlap.jsonl, then merges
the parts into artifacts/variants_rq_draft.jsonl.

Usage: nohup python scripts/fill_variants.py [--wait PID ...] [--parts GLOB] \
           > artifacts/logs/fill_variants.log 2>&1 &
"""
import argparse
import collections
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study2.common import rows, write_json, write_rows  # noqa: E402
from study2.design import variant_requests  # noqa: E402
from study2.replay import TEXT_CONDITIONS  # noqa: E402
from study2.variants import approve_variants, generate_variants, validate_variants  # noqa: E402

A = Path("artifacts")
CONFIG = "configs/rewriter.json"


def log(*args):
    print(f"== {datetime.now():%H:%M:%S}", *args, flush=True)


def validate(draft, checked):
    log("validate", draft, validate_variants(draft, checked, semantic=True))


def retry_rounds(draft, checked, rounds=((1, 4), (2, 4), (3, 8))):
    """Validate, then resample failing snippets; the last round samples more candidates."""
    validate(draft, checked)
    for attempt, n in rounds:
        snapshot = str(checked).replace(".jsonl", f".round{attempt - 1}.jsonl")
        write_rows(snapshot, rows(checked))
        log(f"{draft} retry attempt {attempt} (n={n})",
            generate_variants(None, CONFIG, draft, n=n, retry=snapshot, attempt=attempt))
        validate(draft, checked)


def approve(name):
    log("approve", name, approve_variants(A / f"{name}_checked.jsonl", None, A / f"{name}_approved.jsonl",
                                          auto=True))


def key(v):
    return v["unit_id"], v["target_paper_id"]


def first_pass_rate(condition, names):
    passed = total = 0
    for name in names:
        path = A / (f"{name}_checked.round0.jsonl" if name in ("variants", "variants_rq")
                    else f"{name}_checked.jsonl")
        if not path.exists():
            continue
        for v in rows(path):
            if v["condition"] == condition:
                total += 1
                passed += not v["validation"]["flags"]
    return passed / total if total else 0.7


def state(names):
    attempted, approved = collections.defaultdict(set), collections.defaultdict(set)
    for name in names:
        for v in rows(A / f"{name}_draft.jsonl"):
            attempted[v["condition"]].add(key(v))
        for v in rows(A / f"{name}_approved.jsonl"):
            if v["status"] == "approved":
                approved[v["condition"]].add(key(v))
    return attempted, approved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", nargs="*", type=int, default=[])
    parser.add_argument("--parts", help="Glob of other nodes' readability/overlap drafts, "
                        "e.g. 'artifacts/variants_rq_draft.part_*.jsonl'")
    parser.add_argument("--skip-initial", action="store_true",
                        help="Initial files are already validated and retried; start at approval")
    parser.add_argument("--quota", type=int, default=1000)
    parser.add_argument("--sample", default=str(A / "targets_sample_all.jsonl"))
    parser.add_argument("--units", default=str(A / "prepared/units.jsonl"))
    args = parser.parse_args()
    if args.skip_initial:
        args.parts = None
    for pid in args.wait:
        while Path(f"/proc/{pid}").exists():
            time.sleep(60)
    main_draft = A / "variants_rq_draft.jsonl"
    if args.parts:
        wanted = {r["variant_id"] for r in rows(A / "rewrite_requests_readability_overlap.jsonl")}

        def drafts():
            found = {}
            for path in [main_draft, *sorted(Path().glob(args.parts))]:
                if Path(path).exists():
                    for v in rows(path):
                        if v.get("candidates"):
                            found.setdefault(v["variant_id"], v)
            return found
        while len(wanted - set(drafts())) > 0:
            log("waiting for parts:", len(wanted - set(drafts())), "requests without drafts")
            time.sleep(300)
        time.sleep(120)  # let any part writer that just finished exit cleanly
        merged = drafts()
        write_rows(main_draft, [merged[k] for k in sorted(merged) if k in wanted])
        log("merged", len(merged), "readability/overlap drafts from",
            [str(main_draft), *map(str, sorted(Path().glob(args.parts)))])

    names = ["variants", "variants_rq"]
    if not args.skip_initial:
        # Paraphrase/off-topic already had attempts 1-3; readability/overlap get them now.
        validate(A / "variants_draft.jsonl", A / "variants_checked.jsonl")
        retry_rounds(A / "variants_rq_draft.jsonl", A / "variants_rq_checked.jsonl")
    for name in names:
        approve(name)

    sample = list(rows(args.sample))
    order = {key(t): i for i, t in enumerate(sample)}
    batch = 1
    while True:
        attempted, approved = state(names)
        deficits = {c: args.quota - len(approved[c]) for c in sorted(TEXT_CONDITIONS)}
        log("approved", {c: len(approved[c]) for c in deficits}, "deficits", deficits)
        if all(d <= 0 for d in deficits.values()):
            break
        picks = {}
        for condition, deficit in deficits.items():
            if deficit <= 0:
                continue
            # first-pass rate (fill batches get no retries); the 1,000-target sample's
            # round0 snapshot is the best estimate until fill batches exist
            rate = max(0.2, first_pass_rate(condition, names))
            size = math.ceil(deficit / rate * 1.25) + 5
            fresh = [t for t in sample if key(t) not in attempted[condition]][:size]
            if not fresh:
                raise SystemExit(f"target pool exhausted for {condition}")
            picks[condition] = {key(t) for t in fresh}
        name = f"variants_fill{batch}"
        targets = [t for t in sample if any(key(t) in p for p in picks.values())]
        write_rows(A / f"targets_{name}.jsonl", targets)
        tmp = A / f"rewrite_requests_{name}.all.jsonl"
        variant_requests(args.units, A / f"targets_{name}.jsonl", tmp)
        requests = [r for r in rows(tmp) if key(r) in picks.get(r["condition"], ())]
        os.unlink(tmp)
        write_rows(A / f"rewrite_requests_{name}.jsonl", requests)
        log(name, "requests", dict(collections.Counter(r["condition"] for r in requests)))
        log(name, generate_variants(A / f"rewrite_requests_{name}.jsonl", CONFIG, A / f"{name}_draft.jsonl"))
        # No retry rounds for fresh targets: failures are replaced by more fresh targets.
        validate(A / f"{name}_draft.jsonl", A / f"{name}_checked.jsonl")
        approve(name)
        names.append(name)
        batch += 1

    final, summary = [], {}
    for condition in sorted(TEXT_CONDITIONS):
        pool = {}
        for name in names:
            for v in rows(A / f"{name}_approved.jsonl"):
                if v["condition"] == condition and v["status"] == "approved":
                    pool.setdefault(key(v), v)
        chosen = sorted(pool.values(), key=lambda v: order[key(v)])[:args.quota]
        final += chosen
        summary[condition] = {"approved": len(pool), "kept": len(chosen),
                              "from_first_1000": sum(order[key(v)] < 1000 for v in chosen),
                              "max_sample_position": max(order[key(v)] for v in chosen)}
    write_rows(A / "variants_final.jsonl", final)
    write_json(A / "variants_final.summary.json", {"quota": args.quota, "files": names, "conditions": summary})
    log("done", json.dumps(summary))


if __name__ == "__main__":
    main()
