# s2rec

Recreates Semantic Scholar's snippet-search score, so any passage text can be scored and ranked for a query
without calling S2.

```python
from s2rec import S2List, fetch_s2_list, calibrate

lst = fetch_s2_list("multi-agent debate factuality")   # one S2 request (S2_API_KEY)
lst.save("debate.json")

cq = calibrate(S2List.load("debate.json"))              # offline from here
cq.score(texts, corpus_id="268032887")                  # score, rank, E, K, gate, ...
```

`passages_from_pdf("paper.pdf")` cuts a PDF into S2-style body passages (needs the GROBID image, see below).
Function reference: [API.md](API.md).

## Model

```
score = E(d) + K if weakAnd accepts the passage, else E(d)
E(d)  = 0.6 (1/(1+d) - 1/409) / (1/158 - 1/409), d = Hamming distance of mxbai-embed-large-v1 CLS sign bits
K     = sum_t w_t f(k1+1) / (f + k1(1-b) + k1 b len/avgdl), k1 1.0, b 0.5, avgdl 33.75 (30.9 for ~21% of passages)
w_t   least squares on the query's own S2 list (K = S2 score - E)
rank  1 + passages of other papers in the list that score higher
```

On the 10 held-out best passages of 3,012 searches, the predicted rank equals S2's for 96% (median error 0.00009).

## Setup

- `bash s2rec/java/build.sh` builds Vespa's query parser, tokenizer and language detection (JDK 17+, Maven).
- mxbai-embed-large-v1 is downloaded on first use, or set `S2REC_MXBAI` to a local copy.
- For PDFs only: `python -m s2rec.grobid build` (Apptainer). It needs `grobid/pdfalto`, which isn't included:
  build kermitt2/pdfalto at 499ed89 with commit 8cf749a and `grobid/fixcast.patch` applied.

## Limitations

- Papers whose S2 text glues sentences together (~Feb-Jun 2024) aren't reproduced.
- Title and abstract snippets aren't built from PDFs; score their text directly.
- Don't run two processes that call S2 at the same time.
