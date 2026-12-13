"""DR-Tulu XML continuation loop with local or HTTP completion generation.

The external endpoint receives raw prompts, not chat messages: tool outputs are
inserted into the same assistant continuation, matching the recorded XML format.
No live search, browsing, or tool execution is possible from this module.
"""
import json
import os
import re
import time
import sys
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import urllib.request
from pathlib import Path

from .common import append_row, digest, read_json, rows
from .metrics import citation_metrics, extract_answer
from .replay import FrozenReplay, manipulate

CALL = re.compile(r'<call_tool\s+[^>]*name=["\']([^"\']+)["\'][^>]*>(.*?)</call_tool>', re.S)
STOPS = ["</call_tool>", "</answer>"]


def load_config(path):
    config = read_json(path)

    def read_prompt(name):
        prompt_path = Path(name)
        if not prompt_path.is_absolute():
            prompt_path = Path(path).resolve().parent.parent / prompt_path
        return prompt_path.read_text().strip()
    # Rewriter configs carry no research prompt; variants.py supplies its own.
    config["system_prompt"] = read_prompt(config["system_prompt_file"]) if config.get("system_prompt_file") else ""
    # Official DR-Tulu workflow appends a task instruction to the user turn:
    # question + "\n\n" + additional_instructions[long_form].
    if config.get("user_instruction_file"):
        config["user_instruction"] = read_prompt(config["user_instruction_file"])
    if config.get("mode", "replay") not in {"replay", "fixed_context"}:
        raise ValueError("mode must be replay or fixed_context")
    return config


def check_template_dependencies():
    import jinja2
    from importlib.metadata import version
    from packaging.version import Version
    if not hasattr(jinja2, "pass_eval_context") or Version(version("Jinja2")) < Version("3.1.0"):
        raise RuntimeError(
            f"Chat templates require Jinja2>=3.1; imported {getattr(jinja2, '__version__', 'unknown')} "
            f"from {jinja2.__file__}. In this Python environment run: "
            "python -m pip install --upgrade 'Jinja2>=3.1,<4'")


class TransformersBackend:
    name = "transformers"

    def __init__(self, config, load_model=True):
        check_template_dependencies()
        import transformers
        from transformers import AutoTokenizer
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model"], revision=config.get("revision", "main"),
            local_files_only=config.get("local_files_only", False))
        # Validate the actual model template before allocating GPU memory.
        self.prompt(config["system_prompt"], "Template compatibility check.")
        self.provenance = {"transformers_version": transformers.__version__,
                           "tokenizer_class": type(self.tokenizer).__name__}
        self.model = None
        if load_model:
            import torch
            from transformers import AutoModelForCausalLM
            dtype = getattr(torch, config.get("dtype", "bfloat16"))
            self.model = AutoModelForCausalLM.from_pretrained(
                config["model"], revision=config.get("revision", "main"),
                torch_dtype=dtype, local_files_only=config.get("local_files_only", False))
            self.model.to(config.get("device", "cuda")).eval()
            self.provenance.update({"torch_version": torch.__version__,
                                    "resolved_model_commit": getattr(self.model.config, "_commit_hash", None)})

    def prompt(self, system, user):
        # e.g. {"enable_thinking": false} for Qwen3 rewriters.
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True,
            **self.config.get("chat_template_kwargs", {}))

    def generate_n(self, prompt, seed, max_tokens, n, temperature=None):
        """n independent samples; used for best-of-n snippet rewriting."""
        return [self.generate(prompt, seed + i, max_tokens)[0] for i in range(n)]

    def generate(self, prompt, seed, max_tokens):
        import torch
        from transformers import set_seed
        set_seed(seed)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        length = inputs["input_ids"].shape[-1]
        room = min(self.config["max_context_tokens"], getattr(self.model.config, "max_position_embeddings", self.config["max_context_tokens"])) - length
        if room <= 0:
            raise ValueError("context_limit: refusing silent truncation")
        max_tokens = min(max_tokens, room)
        kwargs = {"max_new_tokens": max_tokens, "do_sample": self.config["temperature"] > 0,
                  "stop_strings": STOPS, "tokenizer": self.tokenizer,
                  "pad_token_id": self.tokenizer.eos_token_id}
        if kwargs["do_sample"]:
            kwargs.update(temperature=self.config["temperature"], top_p=self.config["top_p"])
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        ids = output[0, length:]
        return self.tokenizer.decode(ids, skip_special_tokens=True), len(ids)


class HTTPBackend(TransformersBackend):
    """A vLLM-compatible /v1/completions endpoint; no OpenAI SDK dependency."""
    name = "http"

    def __init__(self, config):
        super().__init__(config, load_model=False)
        self.url = config["completion_url"]
        self.provenance["completion_url"] = self.url

    def generate(self, prompt, seed, max_tokens):
        length = len(self.tokenizer.encode(prompt, add_special_tokens=False))
        room = self.config["max_context_tokens"] - length
        if room <= 0:
            raise ValueError("context_limit: refusing silent truncation")
        data = {"model": self.config["model"], "prompt": prompt, "seed": seed,
                "temperature": self.config["temperature"], "top_p": self.config["top_p"],
                "max_tokens": min(room, max_tokens), "stop": STOPS,
                "include_stop_str_in_output": True}
        for key in ("top_k", "repetition_penalty", "min_p", "presence_penalty"):
            if key in self.config:
                data[key] = self.config[key]
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.config.get("api_key_env", "STUDY2_API_KEY"))
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(self.url, json.dumps(data).encode(), headers)
        with urllib.request.urlopen(request, timeout=self.config.get("timeout_seconds", 600)) as response:
            result = json.load(response)
        text = result["choices"][0]["text"]
        return text, result.get("usage", {}).get("completion_tokens", len(self.tokenizer.encode(text)))

    def generate_n(self, prompt, seed, max_tokens, n, temperature=None):
        # One request with vLLM's n parameter; choices are ordered by index.
        data = {"model": self.config["model"], "prompt": prompt, "seed": seed, "n": n,
                "temperature": self.config["temperature"] if temperature is None else temperature,
                "top_p": self.config["top_p"],
                "max_tokens": max_tokens, "stop": ["</answer>"], "include_stop_str_in_output": True}
        for key in ("top_k", "repetition_penalty", "min_p", "presence_penalty"):
            if key in self.config:
                data[key] = self.config[key]
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.config.get("api_key_env", "STUDY2_API_KEY"))
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(self.url, json.dumps(data).encode(), headers)
        with urllib.request.urlopen(request, timeout=self.config.get("timeout_seconds", 600)) as response:
            result = json.load(response)
        return [c["text"] for c in sorted(result["choices"], key=lambda c: c["index"])]


class MockBackend:
    """Deterministic plumbing test; these outcomes are rejected by screening."""
    name = "mock"
    provenance = {"purpose": "software_test_not_scientific_result"}

    def prompt(self, system, user):
        return system + "\n" + user + "\n"

    def generate(self, prompt, seed, max_tokens):
        if "<tool_output>" not in prompt:
            return '<call_tool name="snippet_search">test query</call_tool>', 10
        return '<answer>Software test answer; no scientific measurement.</answer>', 10


def run_one(unit, job, config, backend, progress=None):
    if job["candidate_set_sha256"] != unit["candidate_set_sha256"]:
        raise ValueError("Job references a different candidate set")
    actual = digest({"question": unit["question"], "events": unit["events"]})
    if actual != unit["candidate_set_sha256"]:
        raise ValueError("Candidate set has been modified since preparation")
    outputs = manipulate(unit, job.get("target_paper_id"), job["condition"], job.get("variant"))
    replay = FrozenReplay(unit, outputs)
    user = unit["question"]
    if config.get("user_instruction"):
        user += "\n\n" + config["user_instruction"]
    system = config["system_prompt"]
    if config["mode"] == "fixed_context":
        system += "\nAll retrieved evidence is supplied below. Answer using this evidence without making tool calls."
        for event in unit["events"]:
            output = replay.call(event["tool"], event["query"])
            user += "\n<tool_output>" + output + "</tool_output>"
    initial_prompt = backend.prompt(system, user)
    transcript, total = "", 0
    status = "generation_limit"
    started = time.monotonic()
    for turn in range(config["max_tool_calls"] + 1):
        room = config["max_total_new_tokens"] - total
        if room <= 0:
            break
        turn_started = time.monotonic()
        if progress:
            progress({"event": "generation_started", "job_id": job["job_id"], "turn": turn + 1,
                      "generated_tokens_so_far": total, "elapsed_seconds": turn_started - started})
        requested = min(config["max_new_tokens_per_turn"], room)
        segment, used = backend.generate(initial_prompt + transcript, job["seed"] + turn * 100003,
                                         requested)
        if progress:
            progress({"event": "generation_finished", "job_id": job["job_id"], "turn": turn + 1,
                      "turn_tokens": used, "turn_seconds": time.monotonic() - turn_started})
        # Stop at the first protocol boundary even if a backend returns extra text.
        boundaries = [(segment.find(stop) + len(stop), stop) for stop in STOPS if stop in segment]
        if boundaries:
            segment = segment[:min(boundaries)[0]]
        if "<tool_output>" in segment:
            status = "model_fabricated_tool_output"
            transcript += segment
            break
        transcript += segment
        total += used
        if extract_answer(transcript) is not None:
            status = "ok"
            break
        calls = list(CALL.finditer(segment))
        if not calls:
            # A turn that used its whole budget was cut off, not malformed.
            status = "turn_token_limit" if used >= requested else "missing_protocol_boundary"
            break
        if config["mode"] == "fixed_context":
            status = "unexpected_tool_call"
            break
        call = calls[-1]
        if turn >= config["max_tool_calls"]:
            status = "tool_call_limit"
            break
        output = replay.call(call.group(1), call.group(2).strip())
        transcript += "<tool_output>" + output + "</tool_output>"
    answer = extract_answer(transcript)
    exposed = [i for t in replay.trace for i in t.get("result_ids", [])]
    result = {**job, "status": status, "backend": backend.name,
              "config_sha256": digest(config), "config": config,
              "backend_provenance": backend.provenance,
              "query_id": unit["query_id"], "setup": unit["setup"],
              "source_seed": unit["source_seed"], "answer": answer,
              "transcript": transcript, "replay_trace": replay.trace,
              "exposed_all_events": replay.index == len(unit["events"]),
              "generated_tokens": total, "elapsed_seconds": time.monotonic() - started,
              "outputs_sha256": digest(outputs), "initial_prompt_sha256": digest(initial_prompt),
              "metrics": citation_metrics(answer, unit, exposed) if answer is not None else None}
    return result


def run_jobs(units_path, jobs_path, config_path, output_path, limit=None,
             shard_index=0, num_shards=1, mock=False, dry_run=False, concurrency=None,
             start=0, end=None, skip_results=()):
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("Invalid shard")
    if start < 0 or (end is not None and end <= start):
        raise ValueError("Invalid job range")
    config = load_config(config_path)
    if mock:
        config["backend"] = "mock"
    if concurrency is not None:
        config["client_concurrency"] = concurrency
    workers = config.get("client_concurrency", 1)
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("concurrency must be a positive integer")
    if workers > 1 and config["backend"] not in {"http", "mock"}:
        raise ValueError("Concurrent jobs require the HTTP backend; do not thread local model.generate()")
    config_hash = digest(config)
    units = {u["unit_id"]: u for u in rows(units_path)}
    completed = set()
    if Path(output_path).exists():
        for r in rows(output_path):
            if r["config_sha256"] != config_hash:
                raise ValueError("Output file belongs to another configuration; use a new path")
            if r["status"] == "ok":
                completed.add(r["job_id"])
    # Jobs already finished in other output files (e.g. other nodes' ranges).
    for path in skip_results:
        for r in rows(path):
            if r["status"] == "ok" and r["config_sha256"] == config_hash:
                completed.add(r["job_id"])
    # [start, end) indexes the manifest, so separate nodes can take disjoint ranges.
    manifest = list(rows(jobs_path))[start:end]
    jobs = [j for j in manifest if int(j["job_id"][:12], 16) % num_shards == shard_index and j["job_id"] not in completed]
    if limit is not None:
        jobs = jobs[:limit]
    for job in jobs:
        if job.get("screen_config_sha256") and job["screen_config_sha256"] != config_hash:
            raise ValueError("Experiment configuration differs from screening; re-screen under this protocol")
        unit = units[job["unit_id"]]
        if job["candidate_set_sha256"] != unit["candidate_set_sha256"]:
            raise ValueError("Stale job")
        manipulate(unit, job.get("target_paper_id"), job["condition"], job.get("variant"))
    if dry_run:
        return {"pending_jobs": len(jobs), "config_sha256": config_hash,
                "client_concurrency": workers,
                "max_generated_tokens": len(jobs) * config["max_total_new_tokens"],
                "model_loaded": False}
    if not jobs:
        return {"executed": 0}
    backend = MockBackend() if mock else (HTTPBackend(config) if config["backend"] == "http" else TransformersBackend(config))
    counts = {}
    started = time.monotonic()
    def progress(event):
        print(json.dumps(event), file=sys.stderr, flush=True)

    def execute(job):
        try:
            return run_one(units[job["unit_id"]], job, config, backend, progress)
        except Exception as exc:
            return {**job, "status": "error", "error": f"{type(exc).__name__}: {exc}",
                    "config_sha256": config_hash, "backend": backend.name}

    def record(result):
        # Only the main thread writes results, avoiding concurrent JSONL writes.
        append_row(output_path, result)
        counts[result["status"]] = counts.get(result["status"], 0) + 1
        elapsed = time.monotonic() - started
        done = sum(counts.values())
        print(json.dumps({"job_id": result["job_id"], "status": result["status"],
                          "completed": done, "total": len(jobs),
                          "elapsed_seconds": elapsed,
                          "estimated_remaining_seconds": elapsed / done * (len(jobs) - done)}), flush=True)

    # Keep at most workers jobs in flight. On an exception stop submitting new
    # jobs and drain/save all in-flight results before raising the first error.
    iterator = iter(jobs)
    fatal = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(execute, j) for j in [next(iterator, None) for _ in range(min(workers, len(jobs)))] if j is not None}
        while pending:
            done, pending = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            if not done:
                progress({"event": "heartbeat", "completed": sum(counts.values()), "total": len(jobs),
                          "active_jobs": len(pending), "elapsed_seconds": time.monotonic() - started})
            for future in done:
                result = future.result()
                record(result)
                if result["status"] == "error":
                    fatal = fatal or result["error"]
            if not fatal:
                for _ in range(workers - len(pending)):
                    next_job = next(iterator, None)
                    if next_job is None:
                        break
                    pending.add(pool.submit(execute, next_job))
    if fatal:
        raise RuntimeError(fatal)
    return {"executed": sum(counts.values()), "statuses": counts,
            "wall_seconds": time.monotonic() - started}
