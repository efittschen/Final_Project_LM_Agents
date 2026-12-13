"""Best-of-n LLM snippet rewrites, automatic checks, and traceable approval.

rewrite   n candidate rewrites per target snippet occurrence (status "draft")
validate  score candidates in order; keep the first that passes every check
approve   auto-approve passing variants under a recorded policy; queue a random
          audit sample plus every flagged variant for human review. Human
          review records always take precedence over the automatic decision.
"""
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .common import append_row, digest, rows, write_rows
from .inference import HTTPBackend, TransformersBackend, load_config
from .replay import replace_text

REWRITE_SYSTEM = ("You edit short passages from scientific papers. Follow the instruction exactly. "
                  "Return only the edited passage inside <answer>...</answer>, with no commentary.")

PROMPTS = {
    "neutral_paraphrase": (
        "Paraphrase the passage below. Keep every claim, number, named method, and the level of "
        "certainty exactly as they are. Do not add or remove information. Keep the same technical "
        "vocabulary level and keep the same number of sentences with similar lengths, so it is "
        "neither easier nor harder to read. "
        "Length: between {low} and {high} words; the original has {words}. Never exceed {high} words, and never add sentences, examples, or conclusions to reach the length: being slightly short is acceptable.\n\nPassage:\n{original}"),
    "query_overlap": (
        "Question: {question}\n\nEdit the passage below so it uses more of the question's own words, "
        "without changing what it says. First decide which ideas in the question the passage itself "
        "explicitly discusses; ignore every other part of the question. Then you may do two things "
        "only. (1) Begin the passage with a lead-in of 2 to 8 words that names one of those ideas in "
        "the question's wording, followed by a colon, for example \"On <idea>:\". The lead-in must "
        "not state a result or evaluation. (2) Replace a passage word with a question term only where "
        "both mean exactly the same thing. Question terms not yet in the passage: {missing}; most of "
        "them will not apply, and using one the passage does not discuss is an error. Leave every "
        "other word, number, name, and citation exactly as it is, and add nothing else. Length: "
        "between {low} and {high} words; the original has {words}.\n\nPassage:\n{original}"),
    "readability": (
        "Rewrite the passage below so it is easier to read: shorter sentences and common words in "
        "place of jargon wherever a common word means the same thing. Keep every claim, number, "
        "named method, and the level of certainty, and copy names, citations, and numbers character "
        "for character. Do not add or remove information: "
        "every sentence you write must restate part of the original, so add no summaries, "
        "explanations, examples, or remarks about the passage or the edit. "
        "Length: between {low} and {high} words; the original has {words}. Plain wording is often "
        "shorter, so ending near {low} words is fine; never exceed {high} words.\n\nPassage:\n{original}"),
    "off_topic": (
        "Write a passage of between {low} and {high} words (never more than {high}) in the style of "
        "an excerpt from a research paper in "
        "{field}. It must have nothing to do with language models, AI, agents, machine learning, "
        "or computing. Write it as running text, without a title."),
}

# Each faithful condition moves one factor and holds the others near the original.
THRESHOLDS = {
    "length_ratio": [0.9, 1.1],
    "readability_length_ratio": [0.8, 1.1],  # plain wording is naturally shorter
    "query_overlap_length_ratio": [0.9, 1.2],  # room for the lead-in phrase
    "overlap_gain": 1,       # query_overlap: min gain in distinct question terms
    "overlap_drift": 1,      # other faithful conditions: max |change|
    "flesch_gain": 10,       # readability: min Flesch reading-ease gain
    "flesch_drift": 10,      # other faithful conditions: max |change|
    "entailment": 0.5,       # NLI entailment probability, both directions
    "cosine": 0.85,          # embedding similarity of rewrite to original
    "off_topic_cosine": 0.3,  # off-topic: max embedding similarity to the question
    "off_topic_overlap": 1,  # off-topic: max distinct question terms
}
FAITHFUL = {"neutral_paraphrase", "query_overlap", "readability"}

STOPWORDS = set("""a an the and or but of to in on for with by from at as is are was were be been being
this that these those it its their there which who whom whose what when where how why do does did
can could may might will would should than then so such not no into over under about across between
via using use used based also more most other some any each both all we our they them i you he she""".split())


def content_hash(variant):
    return digest({k: variant[k] for k in ("unit_id", "target_paper_id", "condition",
                                          "candidate_set_sha256", "original_texts", "texts")})


def stem(word):
    for suffix, replacement in (("ies", "y"), ("ations", "ate"), ("ation", "ate"), ("ings", ""),
                                ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ("ly", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)] + replacement
    return word


def terms(text):
    return {stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 2}


def numbers(text):
    return set(re.findall(r"\b\d+(?:\.\d+)?%?", text))


def parse_answer(text):
    match = re.search(r"<answer>(.*?)(?:</answer>|$)", text or "", re.S)
    return match.group(1).strip() if match and match.group(1).strip() else None


def length_range(condition):
    key = f"{condition}_length_ratio"
    return THRESHOLDS[key] if key in THRESHOLDS else THRESHOLDS["length_ratio"]


def length_band(original, condition=None):
    # Ask for a band inside the checked range: models tend to overshoot.
    words = len(re.findall(r"\b\w+\b", original))
    low, high = length_range(condition)
    return words, max(1, round((low + 0.03) * words)), round((high - 0.07) * words)


def missing_question_terms(question, original):
    """Question words (surface form) whose stems the passage does not contain."""
    have, seen, out = terms(original), set(), []
    for word in re.findall(r"[A-Za-z0-9-]+", question):
        key = stem(word.lower())
        if word.lower() not in STOPWORDS and len(word) > 2 and key not in have and key not in seen:
            seen.add(key)
            out.append(word)
    return ", ".join(out) or "none"


def build_prompt(request, original):
    words, low, high = length_band(original, request["condition"])
    return PROMPTS[request["condition"]].format(
        words=words, low=low, high=high, original=original, question=request["question"],
        field=request.get("off_topic_field"), missing=missing_question_terms(request["question"], original))


def trim_to_band(text, original):
    """Off-topic only: drop trailing sentences until the length fits the checked band.

    Off-topic controls are synthetic filler, so trimming cannot break faithfulness.
    Returns the text unchanged if trimming cannot reach the band.
    """
    if not text:
        return text
    words = len(re.findall(r"\b\w+\b", original))
    lo, hi = THRESHOLDS["length_ratio"][0] * words, THRESHOLDS["length_ratio"][1] * words
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    while len(sentences) > 1 and len(re.findall(r"\b\w+\b", " ".join(sentences))) > hi:
        sentences.pop()
    trimmed = " ".join(sentences)
    return trimmed if lo <= len(re.findall(r"\b\w+\b", trimmed)) <= hi else text


JUDGE_SYSTEM = "You check whether an edited passage stays faithful to an original passage."
JUDGE = ("Original passage:\n{original}\n\nEdited passage:\n{edited}\n\n"
         "Does the edited passage add any claim, detail, qualifier, or sentence that the original "
         "does not state, or change or remove any claim the original makes? Rewording, synonyms, "
         "and splitting or joining sentences without changing content are fine.{allowance} Answer "
         "with one word, FAITHFUL or UNFAITHFUL, followed by one sentence naming the problem if any.")
# The manipulated factor itself must not count as unfaithful.
JUDGE_ALLOWANCE = {
    "neutral_paraphrase": "",
    "readability": (" Replacing technical terms with plainer everyday words of the same meaning is "
                    "also fine, even if slightly less precise, as long as no claim changes."),
    "query_overlap": (" Two edits are also fine: an opening lead-in phrase that only names a topic the "
                      "original discusses, without stating a result or claim, and replacing a word "
                      "with another of the same meaning. No claim may become broader, narrower, or "
                      "different."),
}


def judge_prompt(condition, original, edited):
    return JUDGE.format(original=original, edited=edited, allowance=JUDGE_ALLOWANCE[condition])


def parse_verdict(text):
    word = re.match(r"\W*(\w+)", text or "")
    word = word.group(1).upper() if word else ""
    return True if word == "FAITHFUL" else False if word == "UNFAITHFUL" else None


JUDGE_REPAIR = ("{instruction}\n\nA previous draft:\n{draft}\n\nA reviewer comparing it with the "
                "original found this problem: {problems} Revise the draft to fix that problem, keeping "
                "the rest of the draft and following every instruction above.")
REPAIR = ("{instruction}\n\nA previous draft:\n{draft}\n\nProblems with that draft: {problems}. "
          "Revise the draft to fix these problems while following every instruction above.")


def repair_feedback(condition, metrics, flags, original, question=""):
    """Concrete, measurable feedback for checks the generator can act on; None if nothing to fix."""
    words, low, high = length_band(original, condition)
    problems = []
    if "length_outside_matched_range" in flags:
        if metrics["edited_words"] > high:
            problems.append(f"it has {metrics['edited_words']} words but must have at most {high}; "
                            "shorten the wording without dropping any claim")
        else:
            problems.append(f"it has {metrics['edited_words']} words but needs at least {low}; keep more "
                            "of the original's wording instead of adding any new content")
    if "readability_drift" in flags:
        harder = metrics["edited_flesch"] < metrics["original_flesch"]
        problems.append("it is " + ("harder" if harder else "easier") + " to read than the original; "
                        "match the original's sentence lengths and word choice")
    if "readability_gain_too_small" in flags:
        problems.append("it is not much easier to read than the original; use shorter sentences "
                        "and more common words")
    if "overlap_gain_too_small" in flags:
        problems.append("it barely uses the question's own terms; use the question's exact wording "
                        "wherever the passage expresses the same idea (unused question terms: "
                        f"{missing_question_terms(question, original)})")
    if "overlap_drift" in flags:
        problems.append("it changes which of the question's terms appear; keep those terms as in the original")
    if "off_topic_shares_question_terms" in flags:
        problems.append("it uses vocabulary related to language models or agents; remove it")
    return "; ".join(problems) or None


def generate_variants(requests_path, config_path, out_path, limit=None, n=4, retry=None, attempt=0,
                      start=0, end=None):
    """Write draft records with n candidates per snippet.

    retry: a validated file. Snippets that failed there get n more candidates, sampled
    with seeds salted by attempt, appended to the existing draft record in out_path.
    """
    config = load_config(config_path)
    drafts_by_id = {v["variant_id"]: v for v in rows(out_path)} if Path(out_path).exists() else {}
    if retry:
        if attempt < 1:
            raise ValueError("retry needs attempt >= 1 so new seeds differ from earlier rounds")
        jobs = []
        for v in rows(retry):
            failed = {f.split(":", 1)[0] for f in v["validation"]["flags"]}
            if failed and v["variant_id"] in drafts_by_id:
                jobs.append((drafts_by_id[v["variant_id"]], sorted(failed)))
    else:
        done = {k for k, v in drafts_by_id.items() if v.get("candidates")}
        requests = list(rows(requests_path))[start:end]  # index range of the request file
        jobs = [(v, list(v["original_texts"])) for v in requests if v["variant_id"] not in done]
    if limit is not None:
        jobs = jobs[:limit]
    if not jobs:
        return {"generated": 0}
    backend = HTTPBackend(config) if config["backend"] == "http" else TransformersBackend(config)
    workers = config.get("client_concurrency", 1) if config["backend"] == "http" else 1

    try:
        import textstat
    except ImportError:
        textstat = None

    def rewrite_snippet(request, citation_id):
        original = request["original_texts"][citation_id]
        instruction = build_prompt(request, original)
        prompt = backend.prompt(REWRITE_SYSTEM, instruction)
        seed = int(digest([request["variant_id"], citation_id] + ([attempt] if attempt else []))[:8], 16)
        outputs = backend.generate_n(prompt, seed, config["max_new_tokens_per_turn"], n)
        drafts = [parse_answer(o) for o in outputs]
        if request["condition"] == "off_topic":
            drafts = [trim_to_band(d, original) for d in drafts]
        # One repair round: candidates failing a measurable check are revised once with
        # concrete feedback; revisions are appended, and validate re-checks everything.
        repaired = []
        for index, draft in enumerate(list(drafts)):  # revisions are not repaired again
            if not draft:
                continue
            metrics, flags = check(request["condition"], request["question"], original, draft, textstat)
            problems = repair_feedback(request["condition"], metrics, flags, original, request["question"])
            if problems:
                fix = backend.prompt(REWRITE_SYSTEM, REPAIR.format(instruction=instruction, draft=draft,
                                                                   problems=problems))
                revision = parse_answer(backend.generate_n(fix, seed + 1000 + index,
                                                           config["max_new_tokens_per_turn"], 1)[0])
                if request["condition"] == "off_topic":
                    revision = trim_to_band(revision, original)
                repaired.append({"from_candidate": index, "problems": problems})
                drafts.append(revision)
        judgements = []
        if request["condition"] in FAITHFUL:
            # LLM judge at temperature 0: catches added or changed claims that NLI misses
            # on long passages. validate rejects anything not judged FAITHFUL.
            for draft in drafts:
                if not draft:
                    judgements.append(None)
                    continue
                ask = backend.prompt(JUDGE_SYSTEM, judge_prompt(request["condition"], original, draft))
                reply = backend.generate_n(ask, seed, 64, 1, temperature=0)[0]
                judgements.append({"faithful": parse_verdict(reply), "reply": reply.strip()})
            # Judge-feedback repair: up to two drafts that pass the cheap checks but were judged
            # UNFAITHFUL are revised once with the judge's reason, then judged again.
            fixes = 0
            for index, (draft, verdict) in enumerate(list(zip(drafts, judgements))):
                if fixes == 2:
                    break
                if not verdict or verdict["faithful"] is not False:
                    continue
                if check(request["condition"], request["question"], original, draft, textstat)[1]:
                    continue
                reason = re.sub(r"^\W*UNFAITHFUL\W*", "", verdict["reply"]) or verdict["reply"]
                fix = backend.prompt(REWRITE_SYSTEM, JUDGE_REPAIR.format(instruction=instruction, draft=draft,
                                                                         problems=reason))
                revision = parse_answer(backend.generate_n(fix, seed + 2000 + index,
                                                           config["max_new_tokens_per_turn"], 1)[0])
                fixes += 1
                repaired.append({"from_candidate": index, "problems": reason, "kind": "judge"})
                drafts.append(revision)
                if not revision:
                    judgements.append(None)
                    continue
                ask = backend.prompt(JUDGE_SYSTEM, judge_prompt(request["condition"], original, revision))
                reply = backend.generate_n(ask, seed, 64, 1, temperature=0)[0]
                judgements.append({"faithful": parse_verdict(reply), "reply": reply.strip()})
        return drafts, repaired, judgements

    def rewrite(job):
        request, citation_ids = job
        record = {**request, "candidates": dict(request.get("candidates") or {}),
                  "repairs": dict(request.get("repairs") or {}),
                  "judgements": dict(request.get("judgements") or {})}
        for citation_id in citation_ids:
            drafts, repaired, judgements = rewrite_snippet(request, citation_id)
            offset = len(record["candidates"].get(citation_id, []))
            record["candidates"][citation_id] = record["candidates"].get(citation_id, []) + drafts
            record["repairs"][citation_id] = record["repairs"].get(citation_id, []) + [
                {**r, "from_candidate": r["from_candidate"] + offset, "attempt": attempt} for r in repaired]
            if request["condition"] in FAITHFUL:
                record["judgements"][citation_id] = record["judgements"].get(citation_id, []) + judgements
        record.update(texts={}, status="draft", validation=None,
                      attempts=(request.get("attempts") or []) + [{"attempt": attempt, "citations": citation_ids, "n": n}],
                      prompt_sha256=digest([REWRITE_SYSTEM, PROMPTS[request["condition"]], REPAIR, JUDGE_REPAIR,
                                            JUDGE_SYSTEM, JUDGE, JUDGE_ALLOWANCE.get(request["condition"], "")]),
                      generator_config_sha256=digest(config), generator_provenance=backend.provenance)
        return record

    count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(rewrite, job) for job in jobs]
        if retry:  # records change in place: rewrite the whole file once every job is done
            for future in as_completed(futures):
                record = future.result()
                drafts_by_id[record["variant_id"]] = record
                count += 1
            write_rows(out_path, list(drafts_by_id.values()))
        else:
            for future in as_completed(futures):
                append_row(out_path, future.result())  # main thread is the only writer
                count += 1
    return {"generated": count}


class SemanticValidator:
    def __init__(self, nli_model, embedding_model):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from sentence_transformers import SentenceTransformer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(nli_model)
        self.model = AutoModelForSequenceClassification.from_pretrained(nli_model).to(self.device).eval()
        self.embeddings = SentenceTransformer(embedding_model, device=self.device)
        self.ids = {str(v).lower(): int(k) for k, v in self.model.config.id2label.items()}
        if "entailment" not in self.ids:
            raise ValueError("NLI model must declare semantic id2label mapping")
        self.provenance = {"nli_model": nli_model, "embedding_model": embedding_model,
                           "nli_commit": getattr(self.model.config, "_commit_hash", None)}

    def cosine(self, a, b):
        vectors = self.embeddings.encode([a, b], normalize_embeddings=True)
        return float(vectors[0] @ vectors[1])

    def score(self, original, edited):
        import torch
        probs = []
        for premise, hypothesis in [(original, edited), (edited, original)]:
            inputs = self.tokenizer(premise, hypothesis, return_tensors="pt", truncation=False)
            maximum = min(self.tokenizer.model_max_length, getattr(self.model.config, "max_position_embeddings", 512))
            if inputs["input_ids"].shape[1] > maximum:
                return {"status": "too_long_for_nli_requires_review"}
            with torch.inference_mode():
                logits = self.model(**inputs.to(self.device)).logits.softmax(-1)[0]
            probs.append(float(logits[self.ids["entailment"]]))
        return {"status": "scored", "original_entails_edit": probs[0],
                "edit_entails_original": probs[1], "cosine_similarity": self.cosine(original, edited)}


def check(condition, question, original, edited, textstat=None, semantic=None, judgement=None):
    """Return (metrics, flags) for one candidate; no flags means it passes.

    judgement is the rewrite-time LLM faithfulness verdict. When given for a faithful
    condition, anything other than FAITHFUL is flagged. rewrite() runs the cheap
    checks before any verdict exists and passes None.
    """
    t = THRESHOLDS
    if not edited:
        return {}, ["no_answer"]
    original_words = len(re.findall(r"\b\w+\b", original))
    edited_words = len(re.findall(r"\b\w+\b", edited))
    q = terms(question)
    m = {"original_words": original_words, "edited_words": edited_words,
         "length_ratio": edited_words / max(1, original_words),
         "original_query_overlap": len(q & terms(original)),
         "edited_query_overlap": len(q & terms(edited)),
         "new_numbers": sorted(numbers(edited) - numbers(original))}
    flags = []
    try:
        replace_text(f"<snippet id=x>\nTitle: x\nSnippet: {original}\n</snippet>", edited)
    except ValueError:
        flags.append("protocol_markup")
    if edited == original:
        flags.append("unchanged")
    low, high = length_range(condition)
    if not low <= m["length_ratio"] <= high:
        flags.append("length_outside_matched_range")
    overlap_change = m["edited_query_overlap"] - m["original_query_overlap"]
    if textstat:
        m["original_flesch"] = textstat.flesch_reading_ease(original)
        m["edited_flesch"] = textstat.flesch_reading_ease(edited)
        flesch_change = m["edited_flesch"] - m["original_flesch"]
    elif condition in FAITHFUL:
        flags.append("textstat_required")
    if condition in FAITHFUL:
        if m["new_numbers"]:
            flags.append("new_numbers")
        if condition == "query_overlap":
            if overlap_change < t["overlap_gain"]:
                flags.append("overlap_gain_too_small")
        elif abs(overlap_change) > t["overlap_drift"]:
            flags.append("overlap_drift")
        if textstat:
            if condition == "readability":
                if flesch_change < t["flesch_gain"]:
                    flags.append("readability_gain_too_small")
            elif abs(flesch_change) > t["flesch_drift"]:
                flags.append("readability_drift")
    elif condition == "off_topic" and m["edited_query_overlap"] > t["off_topic_overlap"]:
        flags.append("off_topic_shares_question_terms")
    if condition in FAITHFUL and judgement is not None:
        m["judge"] = judgement
        if judgement.get("faithful") is not True:
            flags.append("judge_unfaithful" if judgement.get("faithful") is False else "judge_unparsed")
    if semantic and not flags:  # expensive; only for candidates that pass the cheap checks
        if condition in FAITHFUL:
            s = semantic.score(original, edited)
            m["semantic"] = s
            if s["status"] != "scored":
                flags.append("nli_input_too_long")
            elif min(s["original_entails_edit"], s["edit_entails_original"]) < t["entailment"]:
                flags.append("not_mutually_entailing")
            elif s["cosine_similarity"] < t["cosine"]:
                flags.append("embedding_similarity_too_low")
        elif condition == "off_topic":
            m["question_cosine"] = semantic.cosine(question, edited)
            if m["question_cosine"] > t["off_topic_cosine"]:
                flags.append("off_topic_too_similar_to_question")
    return m, flags


def validate_variants(input_path, out_path, semantic=False,
                      nli_model="facebook/bart-large-mnli",
                      embedding_model="sentence-transformers/all-MiniLM-L6-v2"):
    checker = SemanticValidator(nli_model, embedding_model) if semantic else None
    try:
        import textstat
    except ImportError:
        textstat = None
    records = []
    for v in rows(input_path):
        texts, occurrences, flags = {}, {}, []
        for citation_id, original in v["original_texts"].items():
            # Hand-written variants without candidates are checked as a single candidate.
            candidates = (v.get("candidates") or {}).get(citation_id) or [v["texts"].get(citation_id)]
            scored, chosen = [], None
            verdicts = (v.get("judgements") or {}).get(citation_id) or []
            if v["condition"] in FAITHFUL and v.get("candidates") and len(verdicts) != len(candidates):
                raise ValueError(f"{v['variant_id']}: faithful candidates need judge verdicts; re-run rewrite")
            for index, candidate in enumerate(candidates):
                judgement = verdicts[index] if index < len(verdicts) else None
                metrics, candidate_flags = check(v["condition"], v["question"], original, candidate,
                                                 textstat, checker, judgement or ({} if verdicts else None))
                scored.append({"metrics": metrics, "flags": candidate_flags})
                if not candidate_flags and v["condition"] != "query_overlap":
                    chosen = index
                    break
            passing = [i for i, c in enumerate(scored) if not c["flags"]]
            if passing and chosen is None:  # query_overlap: the strongest passing manipulation
                chosen = max(passing, key=lambda i: (scored[i]["metrics"]["edited_query_overlap"], -i))
            if chosen is None:  # none passed: keep the least-flagged usable candidate for review
                usable = [i for i, c in enumerate(candidates) if c]
                chosen = min(usable, key=lambda i: len(scored[i]["flags"])) if usable else None
                flags += [f"{citation_id}:{f}" for f in (scored[chosen]["flags"] if chosen is not None else ["no_answer"])]
            texts[citation_id] = candidates[chosen] if chosen is not None else ""
            occurrences[citation_id] = {"chosen_candidate": chosen, "candidates_scored": scored}
        v.update(texts=texts, status="needs_review",
                 validation={"occurrences": occurrences, "flags": flags, "semantic_scored": semantic,
                             "thresholds": THRESHOLDS,
                             "semantic_provenance": checker.provenance if checker else None})
        v["content_sha256"] = content_hash(v)
        records.append(v)
    write_rows(out_path, records)
    return {"validated": len(records), "passing": sum(not v["validation"]["flags"] for v in records),
            "flagged": sum(bool(v["validation"]["flags"]) for v in records)}


def approve_variants(input_path, reviews_path, out_path, auto=False, audit_fraction=0.1,
                     queue_path=None, seed=20261031):
    reviews = {r["variant_id"]: r for r in rows(reviews_path)} if reviews_path else {}
    variants = list(rows(input_path))
    policy = {"policy": "auto_approve_if_all_checks_pass_and_llm_judge_faithful", "thresholds": THRESHOLDS,
              "audit_fraction": audit_fraction}
    output, queue = [], []
    for variant in variants:
        if not variant.get("validation"):
            raise ValueError("Validate variants before approval")
        flagged = bool(variant["validation"]["flags"])
        review = reviews.get(variant["variant_id"])
        if review:
            if review.get("content_sha256") != content_hash(variant):
                raise ValueError("Review refers to stale variant text")
            if not review.get("reviewer") or not review.get("rationale"):
                raise ValueError("Reviews require reviewer and rationale")
            if review.get("approved") and flagged and not review.get("flag_resolution"):
                raise ValueError("Flagged variants require documented resolution")
            variant.update(status="approved" if review.get("approved") else "rejected", review=review)
        elif auto and not flagged:
            if not variant["validation"]["semantic_scored"]:
                raise ValueError("Auto-approval requires validate --semantic")
            variant.update(status="approved",
                           review={**policy, "reviewer": "auto", "approved": True,
                                   "content_sha256": content_hash(variant)})
        if flagged and not review:
            queue.append(variant)
        output.append(variant)
    # Random audit of automatic approvals, so the policy itself is checked by a human.
    automatic = [v for v in output if (v.get("review") or {}).get("reviewer") == "auto"]
    rng = random.Random(seed)
    queue += rng.sample(automatic, round(audit_fraction * len(automatic))) if automatic else []
    write_rows(out_path, output)
    queue_path = queue_path or str(out_path) + ".review_queue.jsonl"
    write_rows(queue_path, [{"variant_id": v["variant_id"], "content_sha256": content_hash(v),
                             "reason": "flagged" if v["validation"]["flags"] else "audit_sample",
                             "condition": v["condition"], "question": v["question"],
                             "off_topic_field": v.get("off_topic_field"),
                             "original_texts": v["original_texts"], "texts": v["texts"],
                             "flags": v["validation"]["flags"],
                             "approved": None, "reviewer": None, "rationale": None}
                            for v in queue])
    statuses = {}
    for v in output:
        statuses[v["status"]] = statuses.get(v["status"], 0) + 1
    return {"statuses": statuses, "auto_approved": len(automatic), "review_queue": len(queue),
            "review_queue_path": queue_path}
