# Study 1: edits and search ranking

Code for Study 1 of *From Search to Citation*. We edit papers that DR Tulu's searches miss (new abstract, appendix,
rewording), score them offline against the agent's own Semantic Scholar searches with a local copy of S2's
snippet scorer (`s2rec/`), and test whether the edited passages get cited.

## Setup

```
pip install -r requirements.txt
bash s2rec/java/build.sh        # needs JDK 17+ and Maven
echo "S2_API_KEY=..." > .env
```

## Data

Not included. Put these in `data/`:

- `runs/runs_s2_only.jsonl`: the DR Tulu runs (dr_tulu_multiagent100_seeds0-9)
- `candidates.csv`: query_id, paper_id, paper_title, paper_url, evidence_tier

## Run

```
python -m study1.prepare papers
python -m study1.prepare ids
python -m study1.prepare passages
python -m study1.prepare pairs
python -m study1.prepare lists

vllm serve Qwen/Qwen3-32B-AWQ --served-model-name editor --port 8010 --max-model-len 40960
python -m study1.edits llm
python -m study1.edits orig
python -m study1.edits para

python -m study1.score precompute
python -m study1.score score
python -m study1.analysis tables      # Table 1 and the appendix tables
python -m study1.analysis scorer
python -m study1.analysis bands

python -m study1.cite_test cases
python -m study1.cite_test prompts
vllm serve rl-research/DR-Tulu-8B --port 8000 --max-model-len 40960
python study1/cite_generate.py --base http://localhost:8000
python -m study1.cite_test report
```

## Notes

- Run the S2 steps (ids, passages, lists) one at a time.
- S2's results change over time. Our lists were fetched on 7-8 Dec 2026.
- LLM calls and HTTP requests are cached in `cache/`, so reruns only redo what's missing.
- `score score` needs about 64 GB of RAM.
