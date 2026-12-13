# Study 2: controlled citation selection

Standalone code for the project's Study 2. Uses **all 1,500 recorded runs** as frozen sessions, keeping S2-only and S2+Google as separate strata. The original input files are never edited. Each frozen session gets five fresh screening replicates; all eligible papers in that session are screened together. All passing targets are retained, without an arbitrary cap.

This codebase implements preparation, replay, inference, screening, snippet variants, validation, experiment scheduling, outcomes, query-cluster bootstrap contrasts, and an R mixed-effects analysis script. It does **not** contain completed Study 2 scientific outcomes.

## Current artifacts

`artifacts/prepared/` was generated from the supplied data:

- `units.jsonl`: 1,500 frozen sessions, exact ordered tool output text, stable paper identities, aliases within each paper, source hashes and line numbers.
- `questions.jsonl`: all 100 questions and their survey/source metadata.
- `screen_jobs.jsonl`: 7,500 fresh baseline jobs.
- `live_observations.jsonl`: 23,339 paper/session records for descriptive analysis only.
- `candidate_review.jsonl`: 3,328 candidates requiring identity, snippet, or paper-type review.
- `inventory.json`: input checksums and counts. 20,011 paper/session candidates qualify automatically before screening.

Every source session is retained, including three sessions with browsing and two sessions with no-results search errors. Google web pages and opaque redirect URLs remain in the evidence, but are not automatically eligible paper targets. Do not classify every website as a paper. A review file may override eligibility with a named reviewer and reason; unresolved cross-source aliases should be resolved before approval.

## Install and test

The dedicated Conda environment is at
`/weka/projects/dkhasha1/auzunog1/envs/study2`. Activate it in **each** terminal
used for the server or client:

```bash
source /weka/projects/dkhasha1/auzunog1/miniforge3/etc/profile.d/conda.sh
conda activate /weka/projects/dkhasha1/auzunog1/envs/study2
cd /weka/projects/dkhasha1/auzunog1/lmagents-proj/study2
```

This environment includes the `serving`, `inference`, `validation`, and `analysis`
extras, plus R, lme4, and emmeans. `PYTHONNOUSERSITE=1` is set on activation to
prevent older packages in `~/.local` from leaking into the environment.
`environment.yml` describes the complete environment for recreation.
Installed stack: Python 3.12, vLLM 0.31.0, torch 2.13.0+cu130, Transformers 5.17.0.
An activation hook (`etc/conda/activate.d/zz_study2_libstdcxx.sh` in the env) puts
the env's `lib/` first on `LD_LIBRARY_PATH`, because the cluster's spack gcc-12
`libstdc++` otherwise shadows it and vLLM fails importing `sqlite3`
(`CXXABI_1.3.15 not found`). `scripts/serve_vllm.sh` does the same.

Check the environment (on a GPU node): `python scripts/check_environment.py --cuda`.

Run commands from this directory:

```bash
python -m unittest discover -s tests -v
python -m study2 --help
python -m study2 prepare
```

The data pipeline, replay logic, scheduling, and tests use Python's standard library. Install additional dependencies into your chosen environment only when needed:

```bash
pip install -e '.[inference,validation,analysis]'
```

`prepare` deterministically regenerates **derived** artifacts. It does not overwrite raw logs. Scientific result files are append-only and resumable. One writer per output file; use separate outputs for shards.

## Protocol choices before expensive runs

Both configs use the **official DR-Tulu prompt**, pinned to
[dr-tulu@9d7b037](https://github.com/rlresearch/dr-tulu/blob/9d7b0371c085e9311ddec483ed39768c0bd9fe99/agent/dr_agent/shared_prompts/unified_tool_calling_v20250907.yaml):
`prompts/dr_tulu_v20250907_system.txt` as the system turn, and the user turn
`question + "\n\n" + prompts/dr_tulu_v20250907_long_form.txt`, exactly as
`agent/workflows/auto_search_sft.py` builds it for long-form scientific questions.
The source YAML is kept in `prompts/SOURCE_unified_tool_calling_v20250907.yaml`.
The Study 1 transcripts use this same XML protocol. `prompts/research.txt` is the
earlier hand-written compact prompt; it is no longer used.

Settings follow the official workflow defaults where they exist (temperature 0.7,
at most 10 tool calls; Study 1 runs used 2-6). The model is pinned to commit
`80181f15805fe8532efe24ec233717678fd66588`; top-p 0.9 / top-k 20 come from the
checkpoint's generation config. Study 1's exact sampling settings are not recorded,
so these are not claimed to reproduce them exactly.

**Token budget.** Study 1 final answers are long: median ~4.4k tokens, max ~6.3k,
in a single turn. The per-turn limit therefore equals the total budget (16,384);
an earlier 4,096 per-turn cap truncated about half of all answers. A turn that
exhausts its budget is recorded as `turn_token_limit`, distinct from
`missing_protocol_boundary` (model stopped without a tool call or answer).

Changing the prompt or any setting changes `config_sha256`; the runner refuses to
resume into an output file from another configuration. The two pre-change pilot
records in `artifacts/screen_results.jsonl` (compact prompt, 4,096 cap) are
superseded and must not be used for screening.

Two modes are available in the config:

- `replay`: the nth generated tool call receives the nth recorded tool response, even if the requested wording or tool differs. Differences and exhausted calls are logged. This fixes the available response sequence, but early stopping can change actual exposure. Primary outcomes must not be filtered on exposure after the intervention. Report exposure, divergence, failures and incomplete sessions alongside effects.
- `fixed_context`: all recorded outputs are supplied up front, in order, and the model generates an answer without new searches. This ensures equal evidence exposure but changes the task to evidence-conditioned synthesis. Use this when strict candidate exposure is essential. It is a different protocol, so screen separately and do not pool modes.

The runner rejects context overflow rather than silently truncating evidence. The two retrieval setups must be analyzed separately; their seeds and sample sizes differ. Restricting to common source seeds 0–4 is a useful sensitivity analysis, not a substitute for the full results.

## 1. Run a pilot, then screening

Preview workload without loading a model:

```bash
python -m study2 run --out artifacts/screen_results.jsonl --dry-run
```

The full manifest has 7,500 jobs, with a configured upper bound of 122,880,000 generated tokens. This is not a runtime estimate. Start with a real small pilot and inspect protocol validity, context usage and latency before launching the whole manifest:

```bash
python -m study2 run --out artifacts/screen_results.jsonl --limit 5
python -m study2 run --out artifacts/screen_results.jsonl
```

The first real run may download the approximately 8B model weights. Run on an allocated GPU. No model weights or dependencies were downloaded during data preparation. Successful jobs are skipped on resume; failed attempts remain in the audit log and can be retried. A configuration mismatch refuses resume into the old result file. Changing the screening protocol requires re-screening, not reusing older target-selection outcomes.

For vLLM, use `backend: "http"` and `completion_url: "http://localhost:8000/v1/completions"` in the config. This requires an endpoint that supports raw prompt continuation, `seed`, stop strings, and `include_stop_str_in_output`. The tokenizer is still loaded locally. If needed, set the endpoint token through `STUDY2_API_KEY`; it is not saved in results. The HTTP integration is exercised against a live vLLM 0.31 server (see "Measured throughput").

For multiple workers use `--num-shards N --shard-index I` with **distinct output paths**. No concurrent workers should append to the same file. Work is assigned deterministically by job ID. GPU scheduling and launching a model server are external to this codebase.

### Higher-throughput vLLM execution

The local Transformers runner uses batch size one. Each tool continuation
re-prefills the growing transcript; it does not retain KV state across calls.
Use one vLLM server and concurrent clients to batch independent trajectories.
vLLM's automatic prefix cache can reuse shared prompt blocks across continuations
and replicates. It primarily saves prefill work, not the serial decoding steps of
a single answer. See the [vLLM serving options](https://docs.vllm.ai/en/latest/cli/serve/)
and [prefix caching documentation](https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md).

vLLM is installed in the same `envs/study2` environment. Stop any Transformers
run on the GPU first, then start the server (it logs "Application startup complete"
when ready; loading takes a few minutes):

```bash
bash scripts/serve_vllm.sh
```

Then, in the existing client environment, run:

```bash
python -m study2 run --config configs/vllm.json \
  --out artifacts/screen_vllm.jsonl --limit 16
```

The server and config pin the model revision to the first completed pilot's
checkpoint. Sampling stays at temperature 0.7, top-p 0.9 and top-k 20 (the latter
was inherited by Transformers from the checkpoint's generation configuration).
The default client concurrency is 32 and the server's `--max-num-seqs` is 64. `--concurrency` overrides the
client count; server `--max-num-seqs` sets its own scheduling cap. See "Measured throughput" below.

The runner keeps at most the configured number of jobs in flight. Only the main
thread appends results, and successful jobs are skipped on resume. On an exception,
new submissions stop while in-flight jobs finish and are saved. Each job retains
its own seed and replay state. Local Transformers concurrency above one is rejected
because concurrent model calls/global reseeding are unsafe for this implementation.

Both backends now print generation-start/end events to stderr, a heartbeat every
15 seconds without job completions, and completed/total plus an estimated remaining
time after each job. These are progress events, not token-by-token streaming.
To save progress, append `2> artifacts/progress.log` to your command.

Keep vLLM results separate from Transformers pilot results and re-screen with the
chosen engine. Equal seeds do not guarantee identical samples across engines or
batch schedules. The concurrent scheduler is tested; a live vLLM throughput
benchmark has not yet been performed. The launcher does not install packages,
stop existing processes, or submit cluster jobs.

### Measured throughput

On one A100-80GB (2026-10-30, vLLM 0.31, official prompt): a 16-job pilot
(concurrency 16) completed 16/16 `ok` in 128 s wall time, i.e. ~450 jobs/hour,
versus 139 s for a single job with the Transformers backend. Pilot outputs matched
Study 1 behaviour: 3.9k-5.7k generated tokens, 3-4 tool calls, no truncation, no
unresolved citation IDs, ~85% of candidate papers cited. The server's KV cache
holds ~397k tokens (~12 full 32k contexts); prefix caching (~70% hit rate) lets
32 concurrent trajectories fit. Full screening (7,500 jobs) writes to
`artifacts/screen_vllm.jsonl` with progress in `artifacts/logs/screen_vllm.log`.

`scripts/serve_vllm.sh` sets `VLLM_USE_FLASHINFER_SAMPLER=0`: otherwise FlashInfer
JIT-compiles its top-k/top-p kernel with the system nvcc 12.8 and conda gcc 16,
which fails (and would not match torch's CUDA 13.0 build).

### Splitting across interactive GPU jobs

Each interactive job (one GPU node) runs its own vLLM server and a client over a
range of manifest indices `[--start, --end)`, writing to its own output file.
In every interactive job:

```bash
source /weka/projects/dkhasha1/auzunog1/miniforge3/etc/profile.d/conda.sh
conda activate /weka/projects/dkhasha1/auzunog1/envs/study2
cd /weka/projects/dkhasha1/auzunog1/lmagents-proj/study2
mkdir -p artifacts/screen artifacts/logs
nohup bash scripts/serve_vllm.sh > artifacts/logs/vllm_$(hostname -s).log 2>&1 &
until curl -s -m 2 http://127.0.0.1:8000/v1/models >/dev/null; do sleep 10; done
START=2500 END=5000   # different range per job
nohup python -m study2 run --config configs/vllm.json \
  --start $START --end $END --skip-results artifacts/screen_vllm.jsonl \
  --out artifacts/screen/screen_${START}_${END}.jsonl \
  > artifacts/logs/screen_${START}_${END}.out 2> artifacts/logs/screen_${START}_${END}.log &
```

- Ranges index `artifacts/prepared/screen_jobs.jsonl` (7,500 lines). Use multiples of
  5 so the five replicates of a session stay in one range.
- `--skip-results` skips jobs that already succeeded in other files (here the 1,393
  records from the first single-node run). Re-running the same command resumes.
- Run one interactive job per node: the server always uses port 8000.
- Don't pass `--concurrency` differently per node. Client concurrency is part of the
  config hash, and `select` refuses sessions whose replicates mix configurations.
- Select over all files at the end:
  `python -m study2 select --results artifacts/screen_vllm.jsonl artifacts/screen/*.jsonl`

For software-only smoke testing:

```bash
python -m study2 run --mock --limit 3 --out artifacts/mock/smoke.jsonl
```

Mock results are labeled and explicitly rejected by scientific screening and analysis.

## 2. Screen targets

```bash
python -m study2 select --results artifacts/screen_results.jsonl
```

`--results` accepts multiple shard files. Selection requires all five successful replicates under one configuration. Candidates cited in 1–4 of the five runs pass. Incomplete sessions are written to `targets.jsonl.incomplete.jsonl`; they are not silently assigned a zero citation rate. `targets.jsonl.summary.json` reports completion.

All eligible borderline candidates are retained. The five screening outcomes are used only for selection; experiments use **fresh seeds beginning at 20000**, including the original condition. Screening seeds begin at 10000.

Optional eligibility overrides (`select --reviews path.jsonl`) have this schema:

```json
{"unit_id":"s2_only/Q001/seed0","paper_id":"s2:123","target_eligible":true,"reviewer":"reviewer-name","reason":"Verified paper identity and resolved all alias concerns"}
```

Do not override `unstable_identity` or `possible_cross_source_alias` without resolving the underlying paper mapping; the current override mechanism documents decisions but does not merge identities.

## 3. Generate, check and approve snippet variants

Conditions: original, neutral paraphrase, query-term overlap, readability, metadata
prestige (high/low), off-topic, removed. Position, claim framing and length were dropped.
Only the four text conditions need rewrites; metadata and removal are applied at run time.

Serve the rewriter (Qwen3.8-27B-FP8, pinned; ~28 GB of weights) on port 8001:

```bash
nohup bash scripts/serve_rewriter.sh > artifacts/logs/rewriter_$(hostname -s).log 2>&1 &
```

Then:

```bash
python -m study2 requests                              # one request per target x text condition
python -m study2 rewrite --limit 5                     # inspect a few drafts first
python -m study2 rewrite                               # best-of-4 candidates per snippet; resumable
python -m study2 validate --semantic                   # keep first candidate passing every check
python -m study2 approve --auto                        # approve passing; queue flagged + 10% audit
```

Snippets that still fail get more candidates in retry rounds; each round resamples only the
failing snippets with seeds salted by `--attempt` and appends to the same draft records
(`attempts` records each round):

```bash
cp artifacts/variants_checked.jsonl artifacts/variants_checked.round1.jsonl
python -m study2 rewrite --retry artifacts/variants_checked.round1.jsonl --attempt 1
python -m study2 validate --semantic                   # then round 2, 3, ...
```

Some targets cannot pass at all (e.g. an original containing `<think>` markup, or one too
long for the NLI model). Each condition is then filled to 1,000 approved variants on its own
with new targets: the stratified sample is prefix-stable in `n`, so `sample --n 5583`
(`artifacts/targets_sample_all.jsonl`) lists replacements after the first 1,000 in a fixed
order. `scripts/fill_variants.py` runs the retry rounds, approves, sizes each condition's
next batch from its pass rate, generates only the short conditions for unused targets, and
repeats until every condition has 1,000. It writes the first 1,000 approved variants per
condition in sample order to `artifacts/variants_final.jsonl` (summary in
`variants_final.summary.json`). Conditions therefore cover overlapping but not identical
target sets; the paired analysis compares each condition with the original on its own
targets. (`python -m study2 complete` instead keeps only targets with all four approved.)

```bash
nohup python scripts/fill_variants.py > artifacts/logs/fill_variants.log 2>&1 &
```

**Generation.** `configs/rewriter.json` uses Qwen3.8 non-thinking mode with the
model card's instruct sampling (temperature 0.7, top-p 0.8) except presence penalty 0
(1.5 pushed faithful rewrites toward odd synonyms) and samples 4 candidates per snippet
occurrence (vLLM `n`). Prompts are in
`study2/variants.py` (`PROMPTS`). Every occurrence of the target paper in its session is
rewritten; other snippets stay byte-identical. The query-overlap prompt alone sees the
question. It may (1) prepend a 2-8 word lead-in ("On <idea>:") naming an idea the passage
explicitly discusses, in the question's words, and (2) swap a word for an exact-synonym
question term; nothing else changes. Pure synonym swapping was tried first and failed: a
borderline-cited passage rarely contains a true synonym for a question term it lacks, so
the rewriter either changed meaning or left the text unchanged (3/50 passed). A lead-in
built from the whole question named topics the passage does not discuss (17/50). The
final design passed 32/50 before retries, but the manipulation is mild (usually +1
question term) and adds a lead-in format that other conditions lack; keep that in mind
when interpreting the query-overlap effect. Off-topic controls are generated about a field unrelated to all Study 2 questions
(fixed per target, e.g. marine ecology). Snippets from other questions would not work as
controls because every question concerns LLM multi-agent systems.

**Repair, trimming, judge.** Within `rewrite`, each candidate that fails a measurable
check (length, readability, query-term overlap) is revised once with concrete feedback
(e.g. "it has 312 words but must have at most 254"); revisions are appended as extra
candidates and recorded under `repairs`. Prompts forbid adding sentences to reach a length.
Off-topic drafts are trimmed by whole trailing sentences into the length band (synthetic
text, so this cannot break faithfulness). For faithful conditions the rewriter then judges
every candidate at temperature 0 (`JUDGE` prompt: does the edit add, change, or remove any
claim?); `validate` rejects anything not judged FAITHFUL. The judge was added because NLI
on ~250-word passages missed inserted sentences and swapped terms in the pilot. The judge is
told that the manipulated factor itself is fine (`JUDGE_ALLOWANCE`: plainer words for
readability; the lead-in and exact synonyms for query overlap). Up to two candidates per
snippet that pass the cheap checks but are judged UNFAITHFUL are revised once with the
judge's stated reason and judged again.

**Checks** (`THRESHOLDS` in `study2/variants.py`). Each faithful condition moves one
factor and holds the others:

| Condition | Must change | Must hold |
|---|---|---|
| neutral paraphrase | wording | length ±10%, query-term overlap ±1, Flesch ±10, no new numbers, mutual NLI entailment >= 0.5, embedding cosine >= 0.85 |
| query overlap | +1 distinct question term (the passing candidate with the largest gain is kept) | length 0.9-1.2 (room for the lead-in), Flesch, numbers, entailment, cosine as above |
| readability | Flesch +10 | length 0.8-1.1 (plain wording is shorter), overlap, numbers, entailment, cosine as above |
| off-topic | n/a | length ±10%, <= 1 question term, cosine to question <= 0.3 |

Query terms are stemmed content words of the question. Candidates are checked in order; the
cheap checks run first, NLI/embeddings only on candidates that pass them. If no candidate
passes, the least-flagged one is kept and flagged. NLI inputs longer than the model's limit
are flagged instead of truncated.

**Approval.** `approve --auto` approves every variant with no flags and a FAITHFUL judge verdict (requires
`validate --semantic`) and records the policy and thresholds as the review. It writes
`artifacts/variants_approved.jsonl.review_queue.jsonl` with every flagged variant plus a
random 10% audit sample of automatic approvals. Fill in `approved`, `reviewer`,
`rationale` (and `flag_resolution` when approving a flagged variant) and rerun:

```bash
python -m study2 approve --auto --reviews artifacts/variants_approved.jsonl.review_queue.jsonl
```

Human decisions override automatic ones, so an audit rejection removes an auto-approved
variant. Approvals are bound to the exact text hash; edited text is rejected at execution.
Report the audit's agreement with the automatic policy.

**Metadata.** `configs/metadata.json` pairs a venue and an affiliation into one high or
low prestige cue (both lines are inserted above the snippet). Labels are synthetic and need
a prestige manipulation check; high/low entries at the same index are paired across
replicates. Do not claim effects of real institutional affiliation.

## 4. Schedule and execute experiments

```bash
python -m study2 jobs --targets artifacts/targets_experiment.jsonl \
  --variants artifacts/variants_experiment.jsonl --replicates 3
python -m study2 run --config configs/vllm.json --jobs artifacts/experiment_jobs.jsonl \
  --start A --end B --out artifacts/experiment/exp_A_B.jsonl       # split across nodes as in screening
```

The experiment uses a paired design on **704 targets**: the targets of the 1,000-target
stratified sample whose four text conditions were all auto-approved (no further
generation; `targets_experiment.summary.json`). All 8 conditions run on every target, so
`experiment_jobs.jsonl` has 704 x 8 x 3 = 16,896 jobs and nothing is blocked. Targets where
some rewrite could not pass the checks are excluded from every condition; this selects
somewhat toward passages that admit a faithful query-overlap edit and a readability gain.
The per-condition 1,000-variant set (`variants_final.jsonl`, 1,226 targets) is kept but
not used.

8 conditions x 3 replicate seeds (from 20000) per target, in a deterministic shuffled order.
`experiment_jobs.jsonl.blocked.jsonl` lists target/condition pairs lacking approved variants.
Conditions that need no rewrites can start before variants are ready:

```bash
python -m study2 jobs --conditions original metadata_high metadata_low removed
```

Browsing outputs are unchanged. The target may still be discussed on a browsed page or in another paper's snippet, so removal is a snippet-removal control, not guaranteed erasure of all semantic evidence. Include a no-browsing sensitivity analysis. Unknown citation IDs are recorded separately; known IDs can still be cited after removal, so the removal rate need not be identically zero.

## 5. Analyze

```bash
python -m study2 analyze --results artifacts/experiment_results.jsonl
Rscript scripts/fit_model.R artifacts/analysis/outcomes.csv artifacts/analysis/models
```

The Python analysis exports every planned job, including not-run and failed jobs, to `outcomes.csv`. Missing outcomes are never interpreted as non-citations. `summary.json` contains rates and paired risk differences, averaging within query and bootstrapping query clusters separately by setup. Main contrasts are high vs. low metadata and each condition vs. original. Bootstrap summaries are exploratory, unadjusted intervals; the R script supplies Holm-adjusted model contrasts. Do not treat thousands of related runs as independent observations.

The R model uses query, paper, frozen session, and target/session random intercepts. It reports singular fits and convergence diagnostics; inspect these before choosing a simpler model. The source data alone cannot guarantee statistical power or model identifiability. R, lme4 and emmeans are not installed or tested by the Python pipeline.

The primary metric is whether the target's known snippet ID appears in a final-answer citation, with comma-separated IDs and repeated paper appearances handled. Secondary implemented metrics are **first citation word position** and **citation-attached word count**. These are transparent proxies, not semantic first mention or full discussion length; the latter require an additional annotation/judging procedure. Failure rates, unexposed citations, unknown citations, and exposure traces are retained for audit.

## Verification scope

Automated tests cover exact replay, paper grouping, manipulation isolation, positions/removal, multi-ID citation parsing, hashes, screening completeness, rejection of mock results, fresh experiment seeds, missingness, and approved-edit integrity. Data preparation validates the exact tool-response/search alignment across the supplied dataset. Full-checkpoint inference, optional semantic validators, the HTTP backend and R model require their respective runtime dependencies and have not yet been exercised on scientific jobs.
