import copy
import json
import tempfile
import unittest
import threading
import time
import contextlib
import io
from unittest.mock import patch
from pathlib import Path

from study2.common import digest, read_json, rows, write_rows
from study2.data import build_unit, prepare, stable_url
from study2.design import make_jobs, select_targets, variant_requests
from study2.inference import MockBackend, run_one, run_jobs, check_template_dependencies
from study2.metrics import citation_metrics
from study2.replay import FrozenReplay, manipulate
from study2.variants import content_hash, validate_variants, approve_variants, generate_variants, check, trim_to_band
from study2.analysis import analyze


def fixture():
    a = "<snippet id=a>\nTitle: Target\nSnippet: Agents coordinate tasks and share information.\n</snippet>"
    b = "<snippet id=b>\nTitle: Other\nSnippet: Another scientific claim.\n</snippet>"
    c = "<snippet id=c>\nTitle: Target\nSnippet: Agents share information when coordinating tasks.\n</snippet>"
    results = [
        [{"id": "b", "title": "Other", "text": "Another scientific claim.", "corpus_id": "2", "url": None, "rank": 1},
         {"id": "a", "title": "Target", "text": "Agents coordinate tasks and share information.", "corpus_id": "1", "url": None, "rank": 2}],
        [{"id": "c", "title": "Target", "text": "Agents share information when coordinating tasks.", "corpus_id": "1", "url": None, "rank": 1}]]
    outputs = [b + "\n" + a, c]
    searches = [{"step": i+1, "tool": "snippet_search", "backend": "semantic_scholar",
                 "query": "agents", "results_shown": rs} for i, rs in enumerate(results)]
    run = {"run_id": "s2_only/Q001/seed0", "query_id": "Q001", "setup": "s2_only", "seed": 0,
           "question": "How do agents coordinate?", "searches": searches,
           "transcript": "".join("<tool_output>" + x + "</tool_output>" for x in outputs),
           "citations": [{"id": "a", "resolved": True}], "answer": '<cite id="a">Claim</cite>'}
    return run, build_unit(run, {"file": "fixture"}, 1)


def config():
    return {"system_prompt": "Research.", "mode": "replay", "max_tool_calls": 5,
            "max_total_new_tokens": 1000, "max_new_tokens_per_turn": 100}


def job(unit):
    return {"job_id": "abc", "stage": "screen", "unit_id": unit["unit_id"], "condition": "original",
            "candidate_set_sha256": unit["candidate_set_sha256"], "seed": 10000,
            "target_paper_id": None, "replicate": 0}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.run, self.unit = fixture()

    def test_concurrent_runner_has_bounded_overlap_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            write_rows(p / "units", [self.unit])
            jobs = [{**job(self.unit), "job_id": f"ab{i}", "seed": 10000+i} for i in range(6)]
            write_rows(p / "jobs", jobs)
            lock = threading.Lock()
            state = {"active": 0, "peak": 0}
            real_run_one = run_one
            def slow_run(*args, **kwargs):
                with lock:
                    state["active"] += 1
                    state["peak"] = max(state["peak"], state["active"])
                try:
                    time.sleep(.02)
                    return real_run_one(*args, **kwargs)
                finally:
                    with lock:
                        state["active"] -= 1
            with patch("study2.inference.load_config", side_effect=lambda _: config()), patch("study2.inference.run_one", side_effect=slow_run), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                summary = run_jobs(p / "units", p / "jobs", "unused", p / "results", mock=True, concurrency=3)
                resumed = run_jobs(p / "units", p / "jobs", "unused", p / "results", mock=True, concurrency=3)
            self.assertEqual(summary["executed"], 6)
            self.assertEqual(resumed["executed"], 0)
            self.assertGreater(state["peak"], 1)
            self.assertLessEqual(state["peak"], 3)
            self.assertEqual(len({r["job_id"] for r in rows(p / "results")}), 6)

    def test_index_ranges_split_manifest_and_skip_other_results(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            write_rows(p / "units", [self.unit])
            write_rows(p / "jobs", [{**job(self.unit), "job_id": f"ab{i}", "seed": 10000+i} for i in range(6)])
            with patch("study2.inference.load_config", side_effect=lambda _: config()), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                run_jobs(p / "units", p / "jobs", "unused", p / "a", mock=True, start=0, end=4)
                run_jobs(p / "units", p / "jobs", "unused", p / "b", mock=True, start=4)
                again = run_jobs(p / "units", p / "jobs", "unused", p / "c", mock=True, dry_run=True,
                                 skip_results=[p / "a", p / "b"])
            self.assertEqual([r["job_id"] for r in rows(p / "a")], ["ab0", "ab1", "ab2", "ab3"])
            self.assertEqual([r["job_id"] for r in rows(p / "b")], ["ab4", "ab5"])
            self.assertEqual(again["pending_jobs"], 0)

    def test_local_transformers_concurrency_rejected_before_model_load(self):
        with patch("study2.inference.load_config", return_value={**config(), "backend": "transformers"}):
            with self.assertRaisesRegex(ValueError, "Concurrent jobs require"):
                run_jobs("unused", "unused", "unused", "unused", concurrency=2)

    def test_old_jinja_fails_with_actionable_error(self):
        import types
        old = types.SimpleNamespace(__version__="2.11.3", __file__="/example/jinja2/__init__.py")
        with patch.dict("sys.modules", {"jinja2": old}):
            with self.assertRaisesRegex(RuntimeError, "Chat templates require Jinja2"):
                check_template_dependencies()

    def test_preserves_exact_outputs_and_groups_repeated_paper(self):
        self.assertEqual(manipulate(self.unit), [e["output"] for e in self.unit["events"]])
        target = next(c for c in self.unit["candidates"] if c["paper_id"] == "s2:1")
        self.assertEqual(target["citation_ids"], ["a", "c"])

    def test_alignment_fails_closed(self):
        self.run["transcript"] = ""
        with self.assertRaises(ValueError):
            build_unit(self.run, {}, 1)

    def test_metadata_changes_all_occurrences_only(self):
        label = {"venue": "Test Venue", "affiliation": "Test University"}
        output = manipulate(self.unit, "s2:1", "metadata_high", {"label": label})
        self.assertEqual(sum(o.count("Venue: Test Venue\nAffiliation: Test University\nSnippet:") for o in output), 2)
        self.assertIn("Title: Other\nSnippet: Another scientific claim.", output[0])
        with self.assertRaises(ValueError):
            manipulate(self.unit, "s2:1", "metadata_low", {"label": {"venue": "Only venue"}})

    def test_remove_all_aliases(self):
        output = manipulate(self.unit, "s2:1", "removed")
        self.assertNotIn("id=a", output[0])
        self.assertNotIn("id=c", output[1])
        self.assertIn("id=b", output[0])

    def test_unapproved_rewrite_rejected(self):
        with self.assertRaises(ValueError):
            manipulate(self.unit, "s2:1", "readability", {"status": "draft"})

    def test_frozen_replay_handles_divergence_and_exhaustion(self):
        replay = FrozenReplay(self.unit)
        self.assertEqual(replay.call("google_search", "different"), self.unit["events"][0]["output"])
        self.assertFalse(replay.trace[0]["tool_matches"])
        replay.call("anything", "anything")
        self.assertIn("No additional results", replay.call("anything", "anything"))

    def test_comma_separated_and_plural_citations(self):
        m = citation_metrics('<cite id="a, b">two claims</cite><cite ids="c,unknown">three claims here</cite>', self.unit, ["a"])
        self.assertEqual(m["unresolved_citation_ids"], ["unknown"])
        target = next(x for x in m["paper_outcomes"] if x["paper_id"] == "s2:1")
        self.assertEqual(target["citation_count"], 2)
        self.assertEqual(target["citation_attached_words"], 5)

    def test_no_citation_has_null_position(self):
        m = citation_metrics("No citations.", self.unit)
        self.assertTrue(all(x["first_citation_word"] is None for x in m["paper_outcomes"]))

    def test_runner_mock_is_identified_and_exposure_logged(self):
        result = run_one(self.unit, job(self.unit), config(), MockBackend())
        self.assertEqual(result["backend"], "mock")
        self.assertEqual(result["status"], "ok")
        self.assertFalse(result["exposed_all_events"])

    def test_user_instruction_appended_to_question(self):
        seen = []
        class Recorder(MockBackend):
            def prompt(self, system, user):
                seen.append(user)
                return super().prompt(system, user)
        run_one(self.unit, job(self.unit), {**config(), "user_instruction": "Write long."}, Recorder())
        self.assertEqual(seen[0], self.unit["question"] + "\n\nWrite long.")

    def test_truncated_turn_is_labelled_token_limit(self):
        class Truncating(MockBackend):
            def generate(self, prompt, seed, max_tokens):
                return "<answer>unfinished", max_tokens
        result = run_one(self.unit, job(self.unit), config(), Truncating())
        self.assertEqual(result["status"], "turn_token_limit")

    def test_fixed_context_exposes_all_events(self):
        cfg = {**config(), "mode": "fixed_context"}
        result = run_one(self.unit, job(self.unit), cfg, MockBackend())
        self.assertTrue(result["exposed_all_events"])
        self.assertEqual(len(result["replay_trace"]), 2)

    def test_tampering_detected(self):
        self.unit["events"][0]["output"] += "tampered"
        with self.assertRaises(ValueError):
            run_one(self.unit, job(self.unit), config(), MockBackend())

    def test_canonical_urls(self):
        self.assertEqual(stable_url("https://arxiv.org/pdf/2401.12345v3.pdf"), "arxiv:2401.12345")
        self.assertIsNone(stable_url("https://www.google.com/goto?url=opaque"))

    def test_screening_requires_all_replicates_and_rejects_mock(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            write_rows(p / "units", [self.unit])
            jobs = [{**job(self.unit), "job_id": str(i), "replicate": i} for i in range(5)]
            write_rows(p / "jobs", jobs)
            results = [{**j, "status": "ok", "backend": "transformers", "config_sha256": "cfg",
                        "metrics": {"paper_outcomes": [{"paper_id": "s2:1", "cited": i < 2, "exposed": True},
                                                        {"paper_id": "s2:2", "cited": True, "exposed": True}]}}
                       for i, j in enumerate(jobs)]
            write_rows(p / "results", results[:4])
            summary = select_targets(p / "units", p / "jobs", p / "results", p / "targets")
            self.assertEqual(summary["incomplete_units"], 1)
            write_rows(p / "results", results)
            summary = select_targets(p / "units", p / "jobs", p / "results", p / "targets")
            self.assertEqual(summary["selected_targets"], 1)
            selected = list(rows(p / "targets"))
            self.assertEqual(selected[0]["screen_cited"], 2)
            variant_requests(p / "units", p / "targets", p / "requests")
            requests = list(rows(p / "requests"))
            self.assertEqual(sorted(r["condition"] for r in requests),
                             ["neutral_paraphrase", "off_topic", "query_overlap", "readability"])
            self.assertTrue(next(r for r in requests if r["condition"] == "off_topic")["off_topic_field"])
            make_jobs(p / "targets", None, None, p / "experiment", conditions=["original", "removed"])
            self.assertEqual(len(list(rows(p / "experiment"))), 6)
            self.assertTrue(all(j["seed"] >= 20000 for j in rows(p / "experiment")))
            results[0]["backend"] = "mock"
            write_rows(p / "results", results)
            summary = select_targets(p / "units", p / "jobs", p / "results", p / "targets")
            self.assertEqual(summary["selected_targets"], 0)

    def test_missing_results_are_not_citation_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            j = {**job(self.unit), "stage": "experiment", "target_paper_id": "s2:1"}
            write_rows(p / "units", [self.unit])
            write_rows(p / "jobs", [j])
            write_rows(p / "results", [])
            summary = analyze(p / "units", p / "jobs", [p / "results"], p / "analysis", 10)
            self.assertIsNone(summary["rates"][0]["citation_rate"])
            self.assertEqual(summary["rates"][0]["missing_or_failed"], 1)

    def test_approval_is_bound_to_text(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            v = {"variant_id": "v", "unit_id": self.unit["unit_id"], "target_paper_id": "s2:1",
                 "condition": "neutral_paraphrase", "candidate_set_sha256": self.unit["candidate_set_sha256"],
                 "question": self.unit["question"],
                 "original_texts": {"a": "Agents coordinate tasks and share information.", "c": "Agents share information when coordinating tasks."},
                 "texts": {"a": "Agents share information and coordinate tasks.", "c": "Agents coordinate tasks while sharing information."}}
            write_rows(p / "draft", [v])
            validate_variants(p / "draft", p / "validated")
            write_rows(p / "reviews", [{"variant_id": "v", "approved": True, "reviewer": "test", "rationale": "fixture",
                                        "flag_resolution": "fixture text is too short for drift checks", "content_sha256": content_hash(v)}])
            approve_variants(p / "validated", p / "reviews", p / "approved")
            approved = next(rows(p / "approved"))
            output = manipulate(self.unit, "s2:1", "neutral_paraphrase", approved)
            self.assertIn("Agents share information and coordinate tasks.", output[0])
            approved["texts"]["a"] = "Injected new claim."
            with self.assertRaises(ValueError):
                manipulate(self.unit, "s2:1", "neutral_paraphrase", approved)


class RewritePipelineTests(unittest.TestCase):
    question = "How do multi-agent debate protocols improve factual accuracy of language models?"
    original = ("Several agents propose answers and critique each other over rounds, "
                "which reduces hallucinated facts in the final response.")

    def request(self, condition="query_overlap"):
        return {"variant_id": "v-" + condition, "unit_id": "u", "target_paper_id": "s2:1",
                "candidate_set_sha256": "h", "condition": condition, "question": self.question,
                "original_texts": {"a": self.original}, "texts": {}, "status": "pending",
                "validation": None, "off_topic_field": "marine ecology"}

    def test_overlap_check_requires_gain_and_matched_length(self):
        _, flags = check("query_overlap", self.question, self.original, self.original)
        self.assertIn("unchanged", flags)
        self.assertIn("overlap_gain_too_small", flags)
        edited = ("Language model agents propose answers and debate each other over rounds, "
                  "which improves factual accuracy in the final response.")
        metrics, flags = check("query_overlap", self.question, self.original, edited)
        self.assertGreaterEqual(metrics["edited_query_overlap"] - metrics["original_query_overlap"], 1)
        self.assertNotIn("overlap_gain_too_small", flags)
        _, flags = check("query_overlap", self.question, self.original, edited + " " + edited)
        self.assertIn("length_outside_matched_range", flags)

    def test_off_topic_trim_drops_whole_trailing_sentences_into_band(self):
        original = " ".join(["word"] * 20)
        text = "One two three four five six seven eight nine ten. " * 3
        self.assertEqual(trim_to_band(text, original).count("."), 2)
        self.assertEqual(trim_to_band("Too short.", original), "Too short.")

    def test_new_numbers_flagged_except_off_topic(self):
        edited = self.original.replace("rounds", "3 rounds")
        self.assertIn("new_numbers", check("neutral_paraphrase", self.question, self.original, edited)[1])
        self.assertNotIn("new_numbers", check("off_topic", self.question, self.original, edited)[1])

    def test_validate_keeps_first_passing_candidate(self):
        passing = ("Language model agents propose answers and debate each other over rounds, "
                   "which improves factual accuracy in the final response.")
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            ok = {"faithful": True, "reply": "FAITHFUL"}
            draft = {**self.request(), "candidates": {"a": [None, self.original, passing, "unused"]},
                     "judgements": {"a": [None, ok, ok, ok]}}
            write_rows(p / "draft", [draft])
            with patch.dict("study2.variants.THRESHOLDS", {"flesch_drift": 1000}):
                summary = validate_variants(p / "draft", p / "checked")
            v = next(rows(p / "checked"))
            self.assertEqual(summary["passing"], 1)
            self.assertEqual(v["texts"]["a"], passing)
            self.assertEqual(v["validation"]["occurrences"]["a"]["chosen_candidate"], 2)
            # query_overlap scores every candidate to pick the largest passing overlap gain
            self.assertEqual(len(v["validation"]["occurrences"]["a"]["candidates_scored"]), 4)

    def test_judge_unfaithful_blocks_otherwise_passing_candidate(self):
        passing = ("Language model agents propose answers and debate each other over rounds, "
                   "which improves factual accuracy in the final response.")
        bad = {"faithful": False, "reply": "UNFAITHFUL Adds a claim about accuracy."}
        with patch.dict("study2.variants.THRESHOLDS", {"flesch_drift": 1000}):
            import textstat
            _, flags = check("query_overlap", self.question, self.original, passing, textstat, judgement=bad)
            self.assertEqual(flags, ["judge_unfaithful"])
            _, flags = check("query_overlap", self.question, self.original, passing, textstat,
                             judgement={"faithful": None, "reply": "maybe"})
            self.assertEqual(flags, ["judge_unparsed"])
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            write_rows(p / "draft", [{**self.request(), "candidates": {"a": [passing]}}])
            with self.assertRaisesRegex(ValueError, "need judge verdicts"):
                validate_variants(p / "draft", p / "checked")

    def test_generate_records_all_candidates_and_resumes(self):
        class FakeBackend:
            provenance = {"purpose": "test"}
            def __init__(self, config):
                self.calls = 0
            def prompt(self, system, user):
                return system + "\n" + user
            def generate_n(self, prompt, seed, max_tokens, n):
                assert "marine ecology" in prompt
                return [f"<answer>candidate {i}</answer>" for i in range(n - 1)] + ["no tags"]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            write_rows(p / "requests", [self.request("off_topic")])
            cfg = {"backend": "http", "max_new_tokens_per_turn": 64, "client_concurrency": 2}
            with patch("study2.variants.load_config", return_value=cfg), patch("study2.variants.HTTPBackend", FakeBackend):
                self.assertEqual(generate_variants(p / "requests", "unused", p / "draft", n=3)["generated"], 1)
                self.assertEqual(generate_variants(p / "requests", "unused", p / "draft", n=3)["generated"], 0)
            draft = next(rows(p / "draft"))
            # Two short drafts fail the length check and get one revision each ("no tags" -> None).
            self.assertEqual(draft["candidates"]["a"], ["candidate 0", "candidate 1", None, None, None])
            self.assertEqual([r["from_candidate"] for r in draft["repairs"]["a"]], [0, 1])
            self.assertIn("instead of adding any new content", draft["repairs"]["a"][0]["problems"])

    def test_retry_resamples_only_failed_snippets_and_appends(self):
        class FakeBackend:
            provenance = {"purpose": "test"}
            seeds = []
            def __init__(self, config):
                pass
            def prompt(self, system, user):
                return user
            def generate_n(self, prompt, seed, max_tokens, n, temperature=None):
                FakeBackend.seeds.append(seed)
                return [f"<answer>draft {seed}</answer>"] * n
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            draft = {**self.request("off_topic"), "original_texts": {"a": "x " * 4, "b": "y " * 4},
                     "candidates": {"a": ["old a"], "b": ["old b"]}, "repairs": {"a": [], "b": []},
                     "judgements": {}}
            write_rows(p / "draft", [draft])
            checked = {**draft, "validation": {"flags": ["b:length_outside_matched_range"]}}
            write_rows(p / "checked", [checked])
            cfg = {"backend": "http", "max_new_tokens_per_turn": 64, "client_concurrency": 1}
            with patch("study2.variants.load_config", return_value=cfg), patch("study2.variants.HTTPBackend", FakeBackend):
                with self.assertRaisesRegex(ValueError, "attempt"):
                    generate_variants("unused", "unused", p / "draft", n=1, retry=p / "checked")
                generate_variants("unused", "unused", p / "draft", n=1, retry=p / "checked", attempt=1)
            record = next(rows(p / "draft"))
            self.assertEqual(record["candidates"]["a"], ["old a"])
            self.assertEqual(record["candidates"]["b"][0], "old b")
            self.assertGreater(len(record["candidates"]["b"]), 1)
            self.assertEqual(record["attempts"], [{"attempt": 1, "citations": ["b"], "n": 1}])

    def test_readability_allows_shorter_and_overlap_prompt_lists_missing_terms(self):
        from study2.variants import missing_question_terms
        original = " ".join(["word"] * 100)
        short = " ".join(["word"] * 85)
        self.assertNotIn("length_outside_matched_range", check("readability", self.question, original, short)[1])
        self.assertIn("length_outside_matched_range", check("neutral_paraphrase", self.question, original, short)[1])
        missing = missing_question_terms("How do agents debate?", "Agents argue with each other.")
        self.assertEqual(missing, "debate")

    def test_auto_approval_queues_flagged_and_audit_sample_and_humans_override(self):
        def checked(i, flags):
            v = {**self.request(), "variant_id": f"v{i}", "texts": {"a": f"text {i}"},
                 "status": "needs_review", "validation": {"flags": flags, "semantic_scored": True}}
            v["content_sha256"] = content_hash(v)
            return v
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            variants = [checked(i, []) for i in range(10)] + [checked(10, ["a:new_numbers"])]
            write_rows(p / "checked", variants)
            summary = approve_variants(p / "checked", None, p / "approved", auto=True, audit_fraction=0.1)
            self.assertEqual(summary["statuses"], {"approved": 10, "needs_review": 1})
            queue = list(rows(str(p / "approved") + ".review_queue.jsonl"))
            self.assertEqual(sorted(q["reason"] for q in queue), ["audit_sample", "flagged"])
            approved = {v["variant_id"]: v for v in rows(p / "approved")}
            self.assertEqual(approved["v0"]["review"]["reviewer"], "auto")
            manipulate_ready = approved["v0"]["review"]["content_sha256"] == content_hash(approved["v0"])
            self.assertTrue(manipulate_ready)
            write_rows(p / "reviews", [{"variant_id": "v0", "approved": False, "reviewer": "human",
                                        "rationale": "changes meaning", "content_sha256": content_hash(variants[0])}])
            approve_variants(p / "checked", p / "reviews", p / "approved", auto=True)
            self.assertEqual(next(rows(p / "approved"))["status"], "rejected")
            unscored = [{**variants[1], "validation": {"flags": [], "semantic_scored": False}}]
            write_rows(p / "unscored", unscored)
            with self.assertRaisesRegex(ValueError, "requires validate --semantic"):
                approve_variants(p / "unscored", None, p / "x", auto=True)


if __name__ == "__main__":
    unittest.main()
