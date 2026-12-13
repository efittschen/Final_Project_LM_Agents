"""Preserve every recorded result; identify paper-level targets conservatively."""
import collections
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .common import digest, file_digest, rows, write_json, write_rows

TOOL_OUTPUT = re.compile(r"<tool_output>(.*?)</tool_output>", re.S)
SNIPPET = re.compile(r'<snippet\s+id=["\']?([^\s>"\']+)["\']?\s*>(.*?)</snippet>', re.S)
CITE = re.compile(r'<cite\s+ids?=["\']([^"\']+)["\'][^>]*>(.*?)</cite>', re.S)


def title_key(title):
    return re.sub(r"[^a-z0-9]", "", title.lower())


def stable_url(url):
    if not url:
        return None
    p = urlsplit(url)
    if not p.hostname or p.scheme not in {"http", "https"}:
        return None
    if "google." in p.hostname and p.path.startswith(("/goto", "/url")):
        return None  # opaque redirects do not identify a paper
    if p.hostname in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
        match = re.search(r"/(?:abs|pdf|html)/(.+?)(?:\.pdf)?$", p.path)
        if match:
            return "arxiv:" + re.sub(r"v\d+$", "", match.group(1))
    return urlunsplit(("https", p.netloc.lower(), p.path.rstrip("/"), p.query, ""))


def identity(result):
    if result.get("corpus_id"):
        return "s2:" + str(result["corpus_id"])
    return stable_url(result.get("url"))


def build_unit(run, source, line_number):
    blocks = TOOL_OUTPUT.findall(run["transcript"])
    searches = run["searches"]
    if len(blocks) != len(searches):
        raise ValueError(f"{run['run_id']}: tool-output/search alignment failed")
    appearances = []
    events = []
    for event_index, (search, block) in enumerate(zip(searches, blocks)):
        parsed = {m.group(1): m.group(0) for m in SNIPPET.finditer(block)}
        for result in search.get("results_shown", []):
            citation_id = result["id"]
            if citation_id not in parsed:
                raise ValueError(f"{run['run_id']}: {citation_id} missing from transcript")
            appearances.append({**result, "paper_id": identity(result),
                                "event_index": event_index, "block": parsed[citation_id]})
        events.append({"index": event_index, "step": search["step"],
                       "tool": search["tool"], "backend": search["backend"],
                       "query": search.get("query"), "error": search.get("error"),
                       "recorded_call": search.get("tool_params"),
                       "output": block, "output_sha256": digest(block),
                       "result_ids": [r["id"] for r in search.get("results_shown", [])]})
    # Exact normalized title matches are alias evidence, not proof. Mark ambiguity
    # for review; preserve all displays and never silently delete duplicates.
    titles = collections.defaultdict(set)
    for item in appearances:
        if item["paper_id"]:
            titles[title_key(item["title"])].add(item["paper_id"])
    groups = collections.defaultdict(list)
    for item in appearances:
        key = item["paper_id"] or "unresolved:" + item["id"]
        groups[key].append(item)
    candidates = []
    for paper_id, members in sorted(groups.items()):
        reasons = []
        if paper_id.startswith("unresolved:"):
            reasons.append("unstable_identity")
        if not all((m.get("text") or "").strip() for m in members):
            reasons.append("empty_snippet")
        if any(len(titles[title_key(m["title"])]) > 1 for m in members):
            reasons.append("possible_cross_source_alias")
        # S2 confirms paper identity. Google records remain in context, but need
        # human classification as papers before use as intervention targets.
        if not paper_id.startswith("s2:"):
            reasons.append("paper_type_requires_review")
        candidates.append({"paper_id": paper_id, "title": members[0]["title"],
                           "citation_ids": [m["id"] for m in members],
                           "occurrences": [{"event_index": m["event_index"],
                                            "rank": m["rank"], "citation_id": m["id"]}
                                           for m in members],
                           "target_eligible": not reasons, "review_reasons": reasons})
    payload = {"question": run["question"], "events": events}
    return {"schema_version": 1, "unit_id": run["run_id"], "setup": run["setup"],
            "query_id": run["query_id"], "source_seed": run["seed"],
            "source": source, "source_line": line_number,
            "question": run["question"], "candidate_set_sha256": digest(payload),
            "events": events, "candidates": candidates,
            "has_browsing": any(e["backend"] == "web_page" for e in events),
            "search_error_count": sum(bool(e["error"]) for e in events)}


def prepare(source_dir, out_dir, screening_replicates=5):
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    questions_path = source_dir / "questions.jsonl"
    questions = list(rows(questions_path))
    question_map = {q["query_id"]: q for q in questions}
    if len(question_map) != len(questions):
        raise ValueError("Duplicate query_id in questions.jsonl")
    units, inventory, review, observed = [], [], [], []
    seen = set()
    for path in sorted(source_dir.glob("runs_*.jsonl")):
        source_hash = file_digest(path)
        count = 0
        for number, run in enumerate(rows(path), 1):
            if run["query_id"] not in question_map or run["question"] != question_map[run["query_id"]]["query"]:
                raise ValueError(f"Question metadata mismatch: {run['run_id']}")
            if run["run_id"] in seen:
                raise ValueError(f"Duplicate run_id: {run['run_id']}")
            seen.add(run["run_id"])
            unit = build_unit(run, {"file": path.name, "sha256": source_hash}, number)
            units.append(unit)
            cited = {c["id"] for c in run["citations"] if c.get("resolved")}
            for candidate in unit["candidates"]:
                row = {"unit_id": unit["unit_id"], "query_id": unit["query_id"],
                       "setup": unit["setup"], **candidate}
                if candidate["review_reasons"]:
                    review.append(row)
                observed.append({**row, "live_run_cited": bool(cited.intersection(candidate["citation_ids"])),
                                 "use": "descriptive_only_not_fixed_set_screening"})
            count += 1
        inventory.append({"file": path.name, "sha256": source_hash, "runs": count})
    if not units:
        raise ValueError(f"No runs_*.jsonl under {source_dir}")
    write_rows(out_dir / "units.jsonl", units)
    write_rows(out_dir / "questions.jsonl", questions)
    write_rows(out_dir / "candidate_review.jsonl", review)
    write_rows(out_dir / "live_observations.jsonl", observed)
    jobs = [{"job_id": digest([u["candidate_set_sha256"], "screen", i]),
             "unit_id": u["unit_id"], "candidate_set_sha256": u["candidate_set_sha256"],
             "stage": "screen", "condition": "original", "replicate": i,
             "seed": 10000 + i, "target_paper_id": None}
            for u in units for i in range(screening_replicates)]
    write_rows(out_dir / "screen_jobs.jsonl", jobs)
    summary = {"sources": inventory, "units": len(units),
               "question_source_sha256": file_digest(questions_path),
               "setups": dict(collections.Counter(u["setup"] for u in units)),
               "questions": len({u["query_id"] for u in units}),
               "events": sum(len(u["events"]) for u in units),
               "candidate_paper_units": len(observed),
               "automatically_eligible_paper_units": sum(c["target_eligible"] for u in units for c in u["candidates"]),
               "candidate_reviews": len(review), "screening_jobs": len(jobs),
               "units_with_browsing": sum(u["has_browsing"] for u in units),
               "units_with_search_errors": sum(u["search_error_count"] > 0 for u in units),
               "status": "prepared_not_screened"}
    write_json(out_dir / "inventory.json", summary)
    return summary
