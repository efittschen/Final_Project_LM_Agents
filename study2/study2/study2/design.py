"""Independent screening, target selection, rewrite requests, and paired jobs."""
import collections
import itertools
import random

from .common import digest, read_json, rows, write_json, write_rows
from .data import SNIPPET
from .replay import CONDITIONS, METADATA_CONDITIONS, TEXT_CONDITIONS, snippet_text


def select_targets(units_path, jobs_path, results_path, out_path, reviews_path=None):
    units = {u["unit_id"]: u for u in rows(units_path)}
    jobs = {j["job_id"]: j for j in rows(jobs_path)}
    if any(j["stage"] != "screen" for j in jobs.values()):
        raise ValueError("Screening jobs only")
    reviews = {(r["unit_id"], r["paper_id"]): r for r in rows(reviews_path)} if reviews_path else {}
    results = {}
    paths = results_path if isinstance(results_path, (list, tuple)) else [results_path]
    for result in itertools.chain.from_iterable(rows(p) for p in paths):
        job_id = result["job_id"]
        if job_id not in jobs:
            raise ValueError("Unexpected screening job")
        if result.get("status") != "ok" or result.get("backend") == "mock":
            continue
        if job_id in results:
            raise ValueError("Duplicate successful result; merge shards explicitly")
        job = jobs[job_id]
        if result["candidate_set_sha256"] != job["candidate_set_sha256"]:
            raise ValueError("Screening candidate-set hash mismatch")
        results[job_id] = result
    by_unit = collections.defaultdict(list)
    for job in jobs.values():
        by_unit[job["unit_id"]].append(job)
    selected, incomplete = [], []
    for unit_id, expected in sorted(by_unit.items()):
        missing = [j["job_id"] for j in expected if j["job_id"] not in results]
        if missing:
            incomplete.append({"unit_id": unit_id, "missing_or_failed_jobs": missing})
            continue
        unit = units[unit_id]
        batch = [results[j["job_id"]] for j in expected]
        protocols = {(r["config_sha256"], r["backend"]) for r in batch}
        if len(protocols) != 1:
            raise ValueError("Mixed inference configurations within screening unit")
        for candidate in unit["candidates"]:
            eligible = candidate["target_eligible"]
            review = reviews.get((unit_id, candidate["paper_id"]))
            if review:
                if not review.get("reviewer") or not review.get("reason"):
                    raise ValueError("Eligibility overrides require reviewer and reason")
                eligible = review["target_eligible"]
            if not eligible:
                continue
            counts = []
            for result in batch:
                match = [p for p in result["metrics"]["paper_outcomes"] if p["paper_id"] == candidate["paper_id"]]
                if len(match) != 1:
                    raise ValueError("Missing or duplicate candidate outcome")
                counts.append(match[0])
            n_cited = sum(p["cited"] for p in counts)
            rate = n_cited / len(expected)
            if 0.2 <= rate <= 0.8:
                selected.append({"unit_id": unit_id, "query_id": unit["query_id"],
                                 "setup": unit["setup"], "target_paper_id": candidate["paper_id"],
                                 "title": candidate["title"], "citation_ids": candidate["citation_ids"],
                                 "candidate_set_sha256": unit["candidate_set_sha256"],
                                 "screen_n": len(expected), "screen_cited": n_cited,
                                 "screen_exposed": sum(p["exposed"] for p in counts),
                                 "screen_config_sha256": batch[0]["config_sha256"]})
    write_rows(out_path, selected)
    write_rows(str(out_path) + ".incomplete.jsonl", incomplete)
    summary = {"selected_targets": len(selected), "complete_units": len(by_unit) - len(incomplete),
               "incomplete_units": len(incomplete), "successful_screening_jobs": len(results)}
    write_json(str(out_path) + ".summary.json", summary)
    return summary


# Off-topic controls are written about a field unrelated to every Study 2 question
# (all of which concern LLM multi-agent systems); the field is fixed per target.
OFF_TOPIC_FIELDS = ("marine ecology", "soil chemistry", "medieval history", "volcanology",
                    "dairy cattle nutrition", "urban hydrology", "paleobotany", "ceramic engineering")


def variant_requests(units_path, targets_path, out_path):
    units = {u["unit_id"]: u for u in rows(units_path)}
    requests = []
    for target in rows(targets_path):
        unit = units[target["unit_id"]]
        ids = set(target["citation_ids"])
        original = {m.group(1): snippet_text(m.group(0)) for e in unit["events"]
                    for m in SNIPPET.finditer(e["output"]) if m.group(1) in ids}
        for condition in sorted(TEXT_CONDITIONS):
            requests.append({"variant_id": digest([target["unit_id"], target["target_paper_id"], condition]),
                             "unit_id": target["unit_id"], "target_paper_id": target["target_paper_id"],
                             "candidate_set_sha256": unit["candidate_set_sha256"],
                             "condition": condition, "question": unit["question"],
                             "original_texts": original, "texts": {}, "status": "pending",
                             "validation": None})
            if condition == "off_topic":
                index = int(digest([target["unit_id"], target["target_paper_id"]])[:8], 16)
                requests[-1]["off_topic_field"] = OFF_TOPIC_FIELDS[index % len(OFF_TOPIC_FIELDS)]
    write_rows(out_path, requests)
    return {"rewrite_requests": len(requests)}


def complete_targets(targets_path, variants_paths, out_path, n=None):
    """Targets, in sample order, whose every text condition has an approved variant.

    The stratified sample is prefix-stable in n, so drawing a larger sample with the same
    seed only appends replacement targets; this keeps the first n complete ones.
    """
    approved = {(v["unit_id"], v["target_paper_id"], v["condition"])
                for path in variants_paths for v in rows(path) if v.get("status") == "approved"}
    complete, missing = [], collections.Counter()
    for target in rows(targets_path):
        lacking = [c for c in sorted(TEXT_CONDITIONS)
                   if (target["unit_id"], target["target_paper_id"], c) not in approved]
        missing.update(lacking)
        if not lacking and (n is None or len(complete) < n):
            complete.append(target)
    write_rows(out_path, complete)
    return {"complete": len(complete), "requested": n, "missing_by_condition": dict(missing),
            "queries": len({t["query_id"] for t in complete}),
            "setups": dict(collections.Counter(t["setup"] for t in complete))}


def make_jobs(targets_path, variants_path, metadata_path, out_path, replicates=3, conditions=None):
    conditions = conditions or list(CONDITIONS)
    if "original" not in conditions or set(conditions) - set(CONDITIONS):
        raise ValueError("Specify known conditions including original")
    variants = {(v["unit_id"], v["target_paper_id"], v["condition"]): v for v in rows(variants_path)} if variants_path else {}
    metadata = read_json(metadata_path) if metadata_path else {}
    jobs, blocked = [], []
    for target in rows(targets_path):
        for condition in conditions:
            variant = None
            if condition in TEXT_CONDITIONS:
                variant = variants.get((target["unit_id"], target["target_paper_id"], condition))
                if not variant or variant.get("status") != "approved":
                    blocked.append({"unit_id": target["unit_id"], "target_paper_id": target["target_paper_id"], "condition": condition, "reason": "approved_variant_required"})
                    continue
            elif condition in METADATA_CONDITIONS:
                labels = metadata.get(condition, [])
                if not labels:
                    blocked.append({"unit_id": target["unit_id"], "target_paper_id": target["target_paper_id"], "condition": condition, "reason": "metadata_labels_required"})
                    continue
            for replicate in range(replicates):
                v = variant
                if condition in METADATA_CONDITIONS:
                    # Pair high/low alternatives using the same index; cycle
                    # labels across replicates and distribute across target units.
                    labels = metadata[condition]
                    index = (int(digest([target["unit_id"], target["target_paper_id"], "metadata"])[:8], 16) + replicate) % len(labels)
                    v = {"label": labels[index], "synthetic": True, "label_index": index}
                job = {"unit_id": target["unit_id"], "candidate_set_sha256": target["candidate_set_sha256"],
                       "stage": "experiment", "condition": condition, "replicate": replicate,
                       "seed": 20000 + replicate, "target_paper_id": target["target_paper_id"],
                       "variant": v, "screen_config_sha256": target["screen_config_sha256"]}
                job["job_id"] = digest(job)
                jobs.append(job)
    random.Random(20261030).shuffle(jobs)
    write_rows(out_path, jobs)
    write_rows(str(out_path) + ".blocked.jsonl", blocked)
    return {"experiment_jobs": len(jobs), "blocked_target_conditions": len(blocked)}


def sample_targets(targets_path, out_path, n, seed=20261031):
    """Fixed-seed subsample spread evenly over (setup, query) strata.

    Strata are visited round-robin in shuffled order, drawing one random target
    per visit, so every query contributes before any query contributes twice.
    """
    strata = collections.defaultdict(list)
    for target in rows(targets_path):
        strata[(target["setup"], target["query_id"])].append(target)
    rng = random.Random(seed)
    for members in strata.values():
        rng.shuffle(members)
    order = sorted(strata)
    rng.shuffle(order)
    sample = []
    while len(sample) < n and any(strata.values()):
        for key in order:
            if strata[key] and len(sample) < n:
                sample.append(strata[key].pop())
    write_rows(out_path, sample)
    return {"sampled": len(sample), "requested": n,
            "queries": len({t["query_id"] for t in sample}),
            "setups": dict(collections.Counter(t["setup"] for t in sample)),
            "screen_cited": dict(sorted(collections.Counter(t["screen_cited"] for t in sample).items()))}
