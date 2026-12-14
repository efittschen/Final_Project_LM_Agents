# s2rec API Reference

`s2rec` reproduces Semantic Scholar's snippet search locally. It turns a PDF into the passages S2 would index, and
computes the score and rank S2 would give any passage text for a query.

- [Quick start](#quick-start)
- [Passages](#passages): `passages_from_pdf`, `passages_from_pdfs`, `passages_from_tei`, `Passage`
- [S2 result lists](#s2-result-lists): `fetch_s2_list`, `S2List`
- [Scoring](#scoring): `calibrate`, `CalibratedQuery`
- [GROBID](#grobid): `grobid.tei`, `grobid.build`
- [Lower-level modules](#lower-level-modules): `passages`, `embed`, `keyword`, `vespa`
- [Command-line tools](#command-line-tools)
- [Configuration](#configuration)
- [Accuracy and limitations](#accuracy-and-limitations)

---

## Quick start

```python
from s2rec import passages_from_pdf, fetch_s2_list, S2List, calibrate

passages = passages_from_pdf("edited_paper.pdf")             # S2-style body passages

lst = fetch_s2_list("multi-agent debate improves factuality")  # the only call to Semantic Scholar
lst.save("lists/debate.json")                                 # keep it: S2's index changes over time

cq = calibrate(S2List.load("lists/debate.json"))              # offline from here on
result = cq.score([p.text for p in passages], corpus_id="268032887")
best = result.sort_values("score", ascending=False).iloc[0]
print(best["rank"], best["score"])
```

`corpus_id` is the paper's S2 corpus ID. Its original passages are removed from S2's list before ranking, so the
edited passages compete only against other papers.

The workflow has three steps, and only the second contacts Semantic Scholar:

| Step | Function | Network | Needs |
|---|---|---|---|
| Extract passages | `passages_from_pdf(s)` | no | Apptainer, GROBID image |
| Get S2's results for a query | `fetch_s2_list` | **yes, one request** | `S2_API_KEY` |
| Calibrate and score | `calibrate`, `CalibratedQuery.score` | no | embedding model, Java 17+ |

---

## Passages

### `passages_from_pdf(pdf)`

Parse one PDF the way S2 does and cut its body text into S2 passages.

**Parameters**
- `pdf` (`str | Path`): path to the PDF.

**Returns**
- `list[Passage]`: body passages in reading order.

**Raises**
- `FileNotFoundError`: the GROBID image does not exist (build it with `python -m s2rec.grobid build`).
- `RuntimeError`: GROBID produced no output for the PDF; the message contains the end of GROBID's log.

**Notes**
- Starts one GROBID process, which needs about 25 s, mostly for loading its models. To parse several PDFs, use
  `passages_from_pdfs`, which loads the models once.
- Only body passages are produced. S2's title and abstract snippets come from paper metadata, not from the PDF.

---

### `passages_from_pdfs(pdfs)`

Parse several PDFs in a single GROBID process.

**Parameters**
- `pdfs` (`list[str | Path]`): paths to the PDFs.

**Returns**
- `list[list[Passage]]`: one passage list per PDF, in input order.

**Raises**
- Same as `passages_from_pdf`. If any PDF fails, the call raises and names the failed files.

**Example**
```python
original, edited = passages_from_pdfs(["original.pdf", "edited.pdf"])
```

---

### `passages_from_tei(tei, joiner=" ")`

Build S2 passages from GROBID TEI XML that you already have.

**Parameters**
- `tei` (`str`): TEI XML produced by GROBID 0.7.2 with sentence segmentation.
- `joiner` (`str`, default `" "`): text placed after each sentence. S2 uses `" "`. A few papers in S2 glue sentences
  together; `""` reproduces the glue, but not their other differences.

**Returns**
- `list[Passage]`

---

### `class Passage`

One S2 body passage.

| Attribute | Type | Description |
|---|---|---|
| `section` | `str \| None` | Section heading, as S2 reports it in `section`. `None` for text before the first heading. |
| `start` | `int` | Start offset in the body text. S2's `snippetOffset.start` equals `start + 1`. |
| `end` | `int` | End offset in the body text. S2's `snippetOffset.end` equals `end + 1`. |
| `text` | `str` | Passage text, identical to S2's snippet text. |
| `sentences` | `list[tuple[int, int]]` | Sentence spans, relative to `text`. |

Passages consist of whole sentences, contain at most 480 mxbai tokens (including `[CLS]` and `[SEP]`), overlap
their neighbour by one sentence and never cross a section boundary.

---

## S2 result lists

### `fetch_s2_list(query, limit=1000, paper_ids=None, max_retries=20)`

Send one request to S2's snippet search (`/graph/v1/snippet/search`). This is the only function in `s2rec` that
contacts Semantic Scholar; nothing is cached implicitly.

**Parameters**
- `query` (`str`): search query (truncated to 1000 characters).
- `limit` (`int`, default `1000`): number of results, at most 1000. Calibration works best with the full 1000.
- `paper_ids` (`list[str] | None`): restrict the search to these papers, for example `["CorpusId:268032887"]`.
- `max_retries` (`int`): attempts on rate limiting (HTTP 429) or server errors, with exponential back-off.

**Returns**
- `S2List`

**Raises**
- `requests.HTTPError`: a client error other than 429.
- `RuntimeError`: still failing after `max_retries`.

**Notes**
- Uses the API key in `S2_API_KEY`. Requests are spaced at least 1.6 s apart within a process. Do not run two
  processes that call S2 at the same time; the key's rate limit is shared.

---

### `class S2List`

S2's ranked result list for one query.

| Attribute | Type | Description |
|---|---|---|
| `query` | `str` | The query. |
| `rows` | `pandas.DataFrame` | One row per result: `rank`, `score`, `text`, `kind` (`body`, `abstract`, `title`), `section`, `start`, `end`, `corpusId`, `title`. |
| `fetched_at` | `str \| None` | UTC time of the request (ISO 8601); `None` if unknown. |
| `limit` | `int \| None` | Requested length. If the list has this many rows, S2 may have more results below its last row. |
| `paper_ids` | `list[str] \| None` | Set if the search was restricted to these papers. |

#### `S2List.save(path)` / `S2List.load(path)`

Write the list to a JSON file and read it back. Saving lists makes results reproducible: S2's index, and therefore
its scores, change over time.

#### Constructing a list yourself

`S2List(query, rows)` accepts any DataFrame with at least `rank`, `score`, `text`, `kind` and `corpusId`, for
example lists fetched by other code.

---

## Scoring

### `calibrate(s2list, device=None)`

Calibrate a query on its S2 list. No network access.

**Parameters**
- `s2list` (`S2List`): S2's list for the query, ideally the full top 1000.
- `device` (`str | None`): torch device for the embedding model. Default: `"cuda"` if available, else `"cpu"`. The
  model is loaded once per process and reused.

**Returns**
- `CalibratedQuery`

**Raises**
- `subprocess.CalledProcessError`: a Java tool failed, for example because no suitable Java is installed.

**What happens**
1. The query is parsed with Vespa's query parser, and its words are tokenized and stemmed as S2's index does.
2. For every passage in the list, the embedding part of S2's score is computed exactly. The rest of S2's score is
   the keyword part.
3. The weight of each query word is fitted by least squares on those keyword parts.
4. The gate threshold is fitted (see `CalibratedQuery.score`, column `gate`).

On a CPU, calibrating on 1000 passages takes several minutes, mostly for embeddings; on a GPU, seconds.

---

### `class CalibratedQuery`

A query calibrated on its S2 list. Created by `calibrate`; the same class as `s2rec.Query`
(`Query(query, fit_weights([s2list])).attach(s2list)`).

#### `CalibratedQuery.score(texts, corpus_id=None)`

Score passage texts for this query and rank them against the S2 list. No network access.

**Parameters**
- `texts` (`list[str]`): passage texts. Any text can be scored, for example passages from `passages_from_pdf` or
  hand-edited passages.
- `corpus_id` (`str | None`): S2 corpus ID of the paper the texts belong to. That paper's passages are removed from
  the list before ranking. Use `None` for a paper that is not in S2.

**Returns**
- `pandas.DataFrame`, one row per text:

| Column | Type | Description |
|---|---|---|
| `i` | int | Index into `texts`. |
| `d` | int | Hamming distance between the passage and query embeddings (1024 sign bits). |
| `E` | float | Embedding part of the score. Exact. |
| `K` | float | Keyword (BM25) part, if the passage is credited. |
| `wand` | float | Weak-AND score used for the gate. |
| `gate` | bool | Whether S2's keyword search is predicted to credit the passage. If `False`, `K` is not added. |
| `score` | float | Predicted S2 score: `E + K` if `gate`, else `E`. |
| `rank` | int | 1 + number of passages of other papers in the list that score higher. |
| `beyond_list` | bool | `True` if the score is below the last score of a full list; `rank` is then a lower bound. |
| `english_path` | bool | `False` if S2 processes the text as non-English; the keyword part is then approximate. |
| `n_terms` | int | Passage length in index terms (enters the BM25 length normalisation). |
| `unknown` | list[str] | Query words in the passage without a fitted weight; an estimate (`C_FALLBACK * idf`) is used for them. |
| `gate_fitted` | bool | Whether a gate threshold was fitted (`False` without an attached list: gate open). |
| `K_low`, `score_low`, `rank_low` | float, float, int | The same with the passage in S2's low length band (avgdl 30.9, ~21% of S2's passages; `K`, `score`, `rank` use the standard band, 33.75). |
| `score_expected` | float | `score` and `score_low` weighted by the two bands' shares. |

**Example**
```python
res = cq.score([p.text for p in passages], corpus_id="268032887")
paper_rank = res["rank"].min()               # best-ranked passage of the paper
uncertain = res[res.gate & (res.K > 0.01)]   # passages whose score depends on the gate
```

#### `CalibratedQuery.competitors(corpus_id=None)`

**Returns**
- `numpy.ndarray`: scores of the list without that paper's passages, in descending order.

#### `CalibratedQuery.report`

`dict` describing the calibration:

| Key | Description |
|---|---|
| `query_english_path` | `False` if S2 treats the query as non-English (keyword part approximate). |
| `n_list` | Passages in the list. |
| `n_credited` | Calibration passages with a keyword part. |
| `n_zero_credit` | Calibration passages that contain query words but received no keyword part. |
| `no_word_abs_residual` | Mean deviation on passages without query words. Should be close to 0; a large value indicates a setup problem (model, tokenizer). |
| `K_mae_credited` | Mean absolute error of the fitted keyword part on credited passages. |
| `low_share` | Share of credited passages whose keyword part fits the low length band better. |
| `gate_accuracy` | Share of calibration passages whose gate is predicted correctly. |
| `unknown_terms` | Query terms without a fitted weight (no credited passage contains them). |

#### Other attributes

| Attribute | Description |
|---|---|
| `query` | The query string. |
| `s2list` | The `S2List` it was calibrated on. |
| `terms` | Parsed query terms (`keyword.QueryTerms`). |
| `weights` | Fitted weight per query term (`keyword.WordWeights`). |
| `tau` | Gate threshold. |
| `qbits` | Query embedding sign bits. |

---

## GROBID

S2 parses PDFs with GROBID 0.7.2 (CRF models). `s2rec` runs it in an Apptainer image that is identical to the
official `lfoppiano/grobid:0.7.2` image except for one file: its PDF extractor `pdfalto` is replaced by a build with
one upstream bug fix (the original binary drops words depending on file paths; S2's output shows no such loss).

### `grobid.tei(pdfs, sif=None, heap="2500m", timeout=None)`

Run GROBID on PDFs and return its TEI XML.

**Parameters**
- `pdfs` (`list[str | Path]`): PDFs to parse.
- `sif` (`str | Path | None`): image path. Default: `S2REC_GROBID_SIF` or `s2rec/grobid/grobid-0.7.2-s2.sif`.
- `heap` (`str`): Java heap limit for GROBID.
- `timeout` (`float | None`): seconds before the process is killed.

**Returns**
- `list[str]`: TEI XML per PDF, in input order.

**Raises**
- `FileNotFoundError`: image missing.
- `RuntimeError`: Apptainer missing, or no output for some PDFs.
- `subprocess.TimeoutExpired`: `timeout` exceeded.

**Notes**
- Runs GROBID's batch mode (`processFullText`, sentence segmentation, no asset extraction) as one plain process.
  Its TEI body is byte-identical to GROBID's web service output.

### `grobid.build(out=None, base="docker://lfoppiano/grobid:0.7.2")`

Build the GROBID image. Needs Apptainer, no root rights. Command line: `python -m s2rec.grobid build [out]`.

**Parameters**
- `out` (`str | Path | None`): output path. Default: `S2REC_GROBID_SIF` or `s2rec/grobid/grobid-0.7.2-s2.sif`.
- `base` (`str`): base image, a `docker://` reference or a local `.sif`.

**Returns**
- `Path` of the built image.

For Docker, `s2rec/grobid/Dockerfile` builds the same image.

---

## Lower-level modules

These functions are used internally and are available for custom pipelines.

### `s2rec.passages`

| Function | Description |
|---|---|
| `sections(tei) -> list[tuple[str \| None, list[list[str]]]]` | Body sections as `(heading, paragraphs)`; each paragraph is a list of sentences. |
| `layout(secs, joiner=" ") -> tuple[str, list[tuple[int, int, int]]]` | S2 body text (headings and paragraphs separated by blank lines) and sentence spans `(section index, start, end)`. |
| `cut(text, spans, limit=480) -> list[tuple[int, int, int]]` | Passages as `(section index, first sentence index, last sentence index)`. |
| `n_tokens(text) -> int` | mxbai tokens, without `[CLS]`/`[SEP]`. |

### `s2rec.embed`

| Name | Description |
|---|---|
| `PROMPT` | Query prefix: `"Represent this sentence for searching relevant passages: "`. |
| `E(d)` | Embedding part for Hamming distance `d`: `0.6 * (1/(1+d) - 1/409) / (1/158 - 1/409)`. |
| `model(device=None)` | The process-wide mxbai-embed-large-v1 model (fp32), loaded on first use. `.bits(texts)` returns sign bits `bool[n, 1024]` of the CLS vectors (cached per text in memory and on disk, see Disk cache; the model loads only for unseen texts); `.query_bits(query)` adds `PROMPT`. |
| `hamming(bits, qbits)` | Number of differing bits. |

### `s2rec.keyword`

| Name | Description |
|---|---|
| `K1, B` | BM25 parameters: 1.0, 0.5. |
| `AVGDL, AVGDL_LOW, P_LOW` | S2's two length bands: average passage length 33.75 for most passages, 30.9 for a random share `P_LOW` = 0.209 (S2 since ~2026-12; lists fetched in October 2026 behave as 30.0). |
| `tfsat(f, L)` | BM25 term-frequency factor for frequency `f` in a passage of `L` terms. |
| `QueryTerms` | Parsed query: `free` (word counts), `groups` (hyphenated words that must all occur), `phrases` (quoted), `english`, `n_children`. |
| `query_terms(query, tree, english, tokenize)` | Build `QueryTerms` from a Vespa parse tree. |
| `contributions(toks, qt)` | Matched terms with their `tfsat` values, and the weak-AND children matched. |
| `WordWeights` | Word -> weight table; calling it with a word gives the fitted weight, or `C * idf(word)` (`C_FALLBACK` = 0.0063) for a word without one. `save(path)` / `load(path)`. Fitted by `s2rec.fit_weights(lists)` (least squares on the lists' keyword parts). |
| `idf(term)` | Fallback IDF from a bundled abstract document-frequency table. |
| `wand_score(children, fitted)` | Weak-AND score of a passage. |
| `fit_gate(wand, credited, zero)` | Gate threshold with the fewest misclassified passages. |

### `s2rec.vespa`

Wrappers around Vespa's own Java components, so tokenization matches S2's index exactly. Results are cached per
text in memory and on disk (see Disk cache).

| Function | Description |
|---|---|
| `parse(queries)` | Vespa query parser (weak-AND): language, item tree, words per item. |
| `detect(texts)` | Vespa language detection: ISO 639-3 code or `"und"`. |
| `tokenize(texts, langs)` | Index terms (lowercased, accents removed, KStem). |
| `english_path(decision, text)` | Whether Vespa processes a text with the English tokenizer. |

---

## Command-line tools

| Command | Description |
|---|---|
| `python -m s2rec.grobid build [out]` | Build the GROBID image. |
| `bash s2rec/java/build.sh` | Build the Java tools (Vespa query parser and tokenizer, language detection). |

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `S2_API_KEY` | none | Semantic Scholar API key (only `fetch_s2_list`). |
| `S2REC_GROBID_SIF` | `s2rec/grobid/grobid-0.7.2-s2.sif` | GROBID image. |
| `S2REC_MXBAI` | `models/mxbai-embed-large-v1`, else `mixedbread-ai/mxbai-embed-large-v1` | Embedding model (path or Hugging Face ID). |
| `S2REC_JAVA` | `java` on `PATH` | Java 17+ for the Vespa tools. |
| `S2REC_VESPA_QUERY`, `S2REC_VESPA_LANGDETECT`, `S2REC_DF` | bundled in `s2rec/java`, `s2rec/data` | Override bundled resources. |

Requirements: Python with `torch`, `transformers`, `tokenizers`, `numpy`, `pandas`, `requests`; Java 17+;
Apptainer.

---

## Accuracy and limitations

Measured against S2's own output:

- **Passages:** 341 of 341 S2 passages reproduced exactly (text, section, offsets) on 8 reference papers.
- **Scores:** on held-out papers from 47 queries (46,740 passages), predicted scores are within 0.0001 on average
  when the gate is predicted correctly (93% of passages). Ranks 1-10 are exact for 94% of passages.
- **Gate:** for about 7% of passages, the prediction of whether S2's keyword search credits the passage is wrong, and
  the score is then off by the whole keyword part. `E` and `E + K` bound the true score.
- **Glued papers:** papers whose S2 text has no space between sentences (S2 records created around February to June
  2024) are not reproduced.
- **Non-English text:** the keyword part is approximate when `english_path` is `False`.
- **One list per query:** each query needs its own S2 list. S2's index changes over time, so a calibration reflects
  the list's `fetched_at`.

## Disk cache

`s2rec/cache.py`. Results that depend only on their input text are stored on disk and reused by every later process:
mxbai sign bits (`mxbai_bits.sqlite`; keyed by model, precision, pooling, max length, device type `cuda`/`cpu`, text)
and Vespa's query parse, language decision and index tokens (`vespa.sqlite`; keyed by tool version and text). One
SQLite file per kind; several processes may read and write at once.

| Environment | Effect |
|---|---|
| `S2REC_CACHE` unset | cache in `<repo>/cache/s2rec/` |
| `S2REC_CACHE=/path` | cache in that directory |
| `S2REC_CACHE=off` | no disk cache (memory only, as before) |

`cache.Store(name)` (`get(keys) -> {key: value}`, `put([(key, value)])`) and `cache.key(*parts)` (SHA-1) are available
to callers, e.g. for fitted models.
