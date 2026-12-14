# Study 0: Query design

This folder contains 100 literature-search queries about LLM multi-agent systems. We adapted 70 queries from eight surveys and wrote 30 from recent papers. The report calls them questions.

## Files

- `data/`: the query list, eight survey records, 30 seed papers, paper topic labels, and query topic labels.
- `build_study0.py`: selects paper candidates using the topic labels and saves CSV, TXT, and JSONL files.
- `make_workbook.py`: creates the two Excel workbooks from the CSV files.
- `results/`: the 100 queries, paper candidates, partial survey references, and checks.

## Run

From this folder:

```bash
python3 build_study0.py
```

The CSV and text outputs use only the Python standard library. The Excel step needs `artifact_tool`, which is not a public package. You can skip it. The finished Excel files are in `results/`.

```bash
python3 make_workbook.py
```

## How candidates were selected

The paper list has 241 research-paper records with unique URLs. Each paper and each query gets topic labels from a fixed list. Each query has four labels, in order of importance.

A paper is a candidate when it shares at least two labels with the query. The seed paper of a hand-written query always counts. The score adds 10 points per shared label, then 4, 3, 2, or 1 point based on label order. Seed papers get 15 extra points. Papers marked as cited in the same survey get 2 extra points, and those marked in the matching section get another 12. We sort by score, break ties with paper ID, and remove repeated titles.

## Limits

The results include 2,660 candidate pairs. The top 10 per query give 1,000 query–paper pairs covering 226 papers, counted by URL. Only 120 of these pairs have direct evidence. In 90, the source survey section cites the paper. In 30, the paper is the seed of a hand-written query. The other 880 pairs are topic matches only.

The partial survey-reference list has 157 query–paper pairs and covers 43 of the 70 survey queries.

These are topic-based candidates, not verified gold papers. Paper links were not all checked. Full-text relevance was not reviewed, and no live Semantic Scholar retrieval test was run. The survey-reference extraction is incomplete.
