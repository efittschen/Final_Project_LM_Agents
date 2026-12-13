"""Command-line entry points; all paths are relative to the working directory."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Extract all frozen sessions and screening jobs")
    p.add_argument("--source", default="../dr_tulu_multiagent100_seeds0-9")
    p.add_argument("--out", default="artifacts/prepared")
    p.add_argument("--replicates", type=int, default=5)
    p = commands.add_parser("run", help="Run or preview screening/experiment jobs")
    p.add_argument("--units", default="artifacts/prepared/units.jsonl")
    p.add_argument("--jobs", default="artifacts/prepared/screen_jobs.jsonl")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--concurrency", type=int, help="In-flight jobs; >1 requires HTTP backend")
    p.add_argument("--start", type=int, default=0, help="First manifest index to run (inclusive)")
    p.add_argument("--end", type=int, help="Manifest index to stop at (exclusive)")
    p.add_argument("--skip-results", nargs="+", default=[],
                   help="Other result files whose successful jobs are skipped")
    p = commands.add_parser("select", help="Apply the 20-80 percent screening filter")
    p.add_argument("--units", default="artifacts/prepared/units.jsonl")
    p.add_argument("--jobs", default="artifacts/prepared/screen_jobs.jsonl")
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--reviews")
    p.add_argument("--out", default="artifacts/targets.jsonl")
    p = commands.add_parser("sample", help="Fixed-seed subsample of targets, spread over queries")
    p.add_argument("--targets", default="artifacts/targets.jsonl")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=20261031)
    p.add_argument("--out", default="artifacts/targets_sample.jsonl")
    p = commands.add_parser("complete", help="Keep sampled targets with every text condition approved")
    p.add_argument("--targets", default="artifacts/targets_sample.jsonl")
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--n", type=int)
    p.add_argument("--out", default="artifacts/targets_final.jsonl")
    p = commands.add_parser("requests", help="Build rewrite requests for screened targets")
    p.add_argument("--units", default="artifacts/prepared/units.jsonl")
    p.add_argument("--targets", default="artifacts/targets.jsonl")
    p.add_argument("--out", default="artifacts/rewrite_requests.jsonl")
    p = commands.add_parser("rewrite", help="Generate best-of-n draft snippet rewrites")
    p.add_argument("--requests", default="artifacts/rewrite_requests.jsonl")
    p.add_argument("--config", default="configs/rewriter.json")
    p.add_argument("--out", default="artifacts/variants_draft.jsonl")
    p.add_argument("--limit", type=int)
    p.add_argument("--candidates", type=int, default=4, help="Rewrites sampled per snippet")
    p.add_argument("--retry", help="Validated file: resample its failing snippets into --out")
    p.add_argument("--attempt", type=int, default=0, help="Retry round number; salts the seeds")
    p.add_argument("--start", type=int, default=0, help="First request index (inclusive)")
    p.add_argument("--end", type=int, help="Request index to stop at (exclusive)")
    p = commands.add_parser("validate", help="Check candidates and keep the first that passes")
    p.add_argument("--input", default="artifacts/variants_draft.jsonl")
    p.add_argument("--out", default="artifacts/variants_checked.jsonl")
    p.add_argument("--semantic", action="store_true")
    p.add_argument("--nli-model", default="facebook/bart-large-mnli")
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p = commands.add_parser("approve", help="Auto-approve passing variants and/or apply human reviews")
    p.add_argument("--input", default="artifacts/variants_checked.jsonl")
    p.add_argument("--reviews", help="Human review records; these override automatic decisions")
    p.add_argument("--auto", action="store_true", help="Approve variants that passed every check")
    p.add_argument("--audit-fraction", type=float, default=0.1,
                   help="Share of auto-approved variants queued for human audit")
    p.add_argument("--queue", help="Review queue path (default: <out>.review_queue.jsonl)")
    p.add_argument("--out", default="artifacts/variants_approved.jsonl")
    p = commands.add_parser("jobs", help="Create randomized paired experiment jobs")
    p.add_argument("--targets", default="artifacts/targets.jsonl")
    p.add_argument("--variants")
    p.add_argument("--metadata", default="configs/metadata.json")
    p.add_argument("--out", default="artifacts/experiment_jobs.jsonl")
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--conditions", nargs="+")
    p = commands.add_parser("analyze", help="Export planned outcomes and query-bootstrap contrasts")
    p.add_argument("--units", default="artifacts/prepared/units.jsonl")
    p.add_argument("--jobs", default="artifacts/experiment_jobs.jsonl")
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--out", default="artifacts/analysis")
    p.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if hasattr(args, "replicates") and args.replicates < 1:
        parser.error("replicates must be positive")
    if hasattr(args, "limit") and args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.command == "prepare":
        from .data import prepare
        result = prepare(args.source, args.out, args.replicates)
    elif args.command == "run":
        from .inference import run_jobs
        result = run_jobs(args.units, args.jobs, args.config, args.out, args.limit,
                          args.shard_index, args.num_shards, args.mock, args.dry_run, args.concurrency,
                          args.start, args.end, args.skip_results)
    elif args.command == "select":
        from .design import select_targets
        result = select_targets(args.units, args.jobs, args.results, args.out, args.reviews)
    elif args.command == "sample":
        from .design import sample_targets
        result = sample_targets(args.targets, args.out, args.n, args.seed)
    elif args.command == "complete":
        from .design import complete_targets
        result = complete_targets(args.targets, args.variants, args.out, args.n)
    elif args.command == "requests":
        from .design import variant_requests
        result = variant_requests(args.units, args.targets, args.out)
    elif args.command == "rewrite":
        from .variants import generate_variants
        result = generate_variants(args.requests, args.config, args.out, args.limit, args.candidates,
                                    args.retry, args.attempt, args.start, args.end)
    elif args.command == "validate":
        from .variants import validate_variants
        result = validate_variants(args.input, args.out, args.semantic, args.nli_model, args.embedding_model)
    elif args.command == "approve":
        from .variants import approve_variants
        if not args.auto and not args.reviews:
            parser.error("approve needs --auto and/or --reviews")
        result = approve_variants(args.input, args.reviews, args.out, args.auto,
                                  args.audit_fraction, args.queue)
    elif args.command == "jobs":
        from .design import make_jobs
        result = make_jobs(args.targets, args.variants, args.metadata, args.out, args.replicates, args.conditions)
    elif args.command == "analyze":
        if args.bootstrap < 1:
            parser.error("bootstrap must be positive")
        from .analysis import analyze
        result = analyze(args.units, args.jobs, args.results, args.out, args.bootstrap)
    print(json.dumps(result, indent=2))
