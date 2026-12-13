"""Export all planned jobs, including failures; summarize paired contrasts."""
import collections
import csv
import random
from pathlib import Path

from .common import digest, rows, write_json


def analyze(units_path, jobs_path, result_paths, out_dir, bootstrap=2000):
    units = {u["unit_id"]: u for u in rows(units_path)}
    jobs = {j["job_id"]: j for j in rows(jobs_path)}
    if any(j["stage"] != "experiment" for j in jobs.values()):
        raise ValueError("Only fresh experiment jobs belong in confirmatory analysis")
    results = {}
    for path in result_paths:
        for result in rows(path):
            if result.get("backend") == "mock":
                raise ValueError("Mock outputs cannot enter scientific analysis")
            key = result["job_id"]
            if key not in jobs:
                raise ValueError("Result not in experiment manifest")
            if result["candidate_set_sha256"] != jobs[key]["candidate_set_sha256"]:
                raise ValueError("Result candidate hash mismatch")
            if key in results and results[key]["status"] == "ok":
                if result["status"] == "ok":
                    raise ValueError("Duplicate successful result")
                continue
            results[key] = result
    configs = {r["config_sha256"] for r in results.values()}
    if len(configs) > 1:
        raise ValueError("Analyze different protocols in separate runs")
    data = []
    for job in jobs.values():
        result = results.get(job["job_id"])
        unit = units[job["unit_id"]]
        row = {"job_id": job["job_id"], "unit_id": job["unit_id"],
               "target_unit_id": digest([job["unit_id"], job["target_paper_id"]]),
               "query_id": unit["query_id"], "setup": unit["setup"],
               "source_seed": unit["source_seed"], "paper_id": job["target_paper_id"],
               "condition": job["condition"], "replicate": job["replicate"],
               "seed": job["seed"], "status": result["status"] if result else "not_run",
               "cited": None, "exposed": None, "first_citation_word": None,
               "citation_attached_words": None, "exposed_all_events": None,
               "metadata_label": (job.get("variant") or {}).get("label"),
               "has_browsing": unit["has_browsing"]}
        if result and result["status"] == "ok":
            matches = [p for p in result["metrics"]["paper_outcomes"] if p["paper_id"] == job["target_paper_id"]]
            if len(matches) != 1:
                raise ValueError("Target outcome missing or duplicated")
            p = matches[0]
            row.update(cited=int(p["cited"]), exposed=int(p["exposed"]),
                       first_citation_word=p["first_citation_word"],
                       citation_attached_words=p["citation_attached_words"],
                       exposed_all_events=int(result["exposed_all_events"]))
        data.append(row)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if data:
        with (out_dir / "outcomes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    groups = collections.defaultdict(list)
    for row in data:
        groups[(row["setup"], row["condition"])].append(row)
    rates = []
    for (setup, condition), group in sorted(groups.items()):
        valid = [r for r in group if r["cited"] is not None]
        rates.append({"setup": setup, "condition": condition, "planned": len(group),
                      "valid": len(valid), "missing_or_failed": len(group) - len(valid),
                      "citation_rate": sum(r["cited"] for r in valid) / len(valid) if valid else None,
                      "exposure_rate": sum(r["exposed"] for r in valid) / len(valid) if valid else None})
    # Paired within target and replicate. Aggregate contrasts within question,
    # then bootstrap questions to avoid treating correlated runs as independent.
    index = {(r["setup"], r["target_unit_id"], r["replicate"], r["condition"]): r for r in data}
    contrasts = []
    planned = [(c, "original") for c in sorted({r["condition"] for r in data} - {"original"})]
    planned += [("metadata_high", "metadata_low")]
    rng = random.Random(20261030)
    for setup in sorted({r["setup"] for r in data}):
        for treatment, reference in planned:
            by_query = collections.defaultdict(list)
            for row in data:
                if row["setup"] != setup or row["condition"] != treatment or row["cited"] is None:
                    continue
                other = index.get((setup, row["target_unit_id"], row["replicate"], reference))
                if other and other["cited"] is not None:
                    by_query[row["query_id"]].append(row["cited"] - other["cited"])
            values = [sum(v) / len(v) for v in by_query.values()]
            if not values:
                continue
            draws = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(bootstrap)) if len(values) > 1 else []
            contrasts.append({"setup": setup, "treatment": treatment, "reference": reference,
                              "paired_runs": sum(map(len, by_query.values())), "questions": len(values),
                              "equal_question_weighted_risk_difference": sum(values) / len(values),
                              "ci95": [draws[int(.025 * len(draws))], draws[min(len(draws)-1, int(.975 * len(draws)))]] if draws else None})
    summary = {"rates": rates, "contrasts": contrasts,
               "note": "Missing/failed jobs are not zeros. CIs bootstrap queries within setup; exploratory until completion and protocol lock. Do not condition primary effects on post-intervention exposure.",
               "statuses": dict(collections.Counter(r["status"] for r in data))}
    write_json(out_dir / "summary.json", summary)
    return summary
