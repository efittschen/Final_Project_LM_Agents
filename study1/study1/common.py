"""Config, disk caches, HTTP and LLM helpers.

Env: STUDY1_DATA, STUDY1_CACHE, STUDY1_CONFIG, STUDY1_EDITOR_BASE. API keys come from the environment or .env.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("STUDY1_DATA") or ROOT / "data")
CACHE = Path(os.environ.get("STUDY1_CACHE") or ROOT / "cache")
log = logging.getLogger("study1")


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def load_env():
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_config() -> dict:
    load_env()
    path = Path(os.environ.get("STUDY1_CONFIG") or ROOT / "config.yaml")
    cfg = yaml.safe_load(path.read_text())
    if os.environ.get("STUDY1_EDITOR_BASE"):
        cfg["llm"]["editor"]["base_url"] = os.environ["STUDY1_EDITOR_BASE"]
    return cfg


def stable_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1))
    tmp.rename(path)


def write_parquet(df, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.rename(path)


class DiskCache:

    def __init__(self, namespace: str):
        self.dir = CACHE / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / key[:2] / f"{key}.json"

    def get(self, key: str):
        p = self._path(key)
        if p.exists():
            try:
                return json.loads(p.read_text())
            except json.JSONDecodeError:
                return None
        return None

    def set(self, key: str, value):
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(p)


class _HostLimiter:
    def __init__(self):
        self.lock = threading.Lock()
        self.next_ok: dict[str, float] = {}

    def wait(self, host: str, min_interval: float):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_ok.get(host, 0.0))
            self.next_ok[host] = t + min_interval
        if t > now:
            time.sleep(t - now)


_limiter = _HostLimiter()
_http_cache = None
_session = requests.Session()
USER_AGENT = "study1-release/1.0"


def _secret_free(headers: dict | None) -> dict:
    return {k: v for k, v in (headers or {}).items() if k.lower() not in {"x-api-key", "authorization"}}


def http_request(method: str, url: str, *, params=None, json_body=None, headers=None, cfg=None, cache=True,
                 max_retries=8, timeout=60, expect_json=True, ok_status=(200,)):
    """Cached request with per-host spacing and backoff on 429 / 5xx."""
    global _http_cache
    if _http_cache is None:
        _http_cache = DiskCache("http")
    key = stable_hash({"m": method, "u": url, "p": params, "j": json_body, "d": None, "h": _secret_free(headers),
                       "json": expect_json})
    if cache:
        hit = _http_cache.get(key)
        if hit is not None:
            return {**hit, "cache_hit": True}
    host = urlparse(url).netloc
    min_interval = ((cfg or {}).get("rate_limits") or {}).get(host, 0.0)
    delay = 2.0
    for attempt in range(max_retries):
        _limiter.wait(host, min_interval)
        try:
            r = _session.request(method, url, params=params, json=json_body,
                                 headers={"User-Agent": USER_AGENT, **(headers or {})}, timeout=timeout)
        except requests.RequestException as e:
            log.warning("%s %s failed (%s); retry in %.0fs", method, url, e, delay)
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            ra = r.headers.get("Retry-After")
            wait = float(ra) if ra and ra.isdigit() else delay * (1 + random.random() * 0.5)
            log.info("%s %s -> %d; backoff %.0fs (attempt %d)", method, host, r.status_code, wait, attempt + 1)
            time.sleep(wait)
            delay = min(delay * 2, 120)
            continue
        if expect_json:
            try:
                body = r.json()
            except ValueError:
                body = {"_raw": r.text[:2000]}
        else:
            body = r.text
        out = {"status": r.status_code, "body": body}
        if cache and (r.status_code in ok_status or r.status_code in (400, 404)):
            _http_cache.set(key, out)
        return {**out, "cache_hit": False}
    raise RuntimeError(f"{method} {url}: gave up after {max_retries} attempts")


def http_get_bytes(url: str, *, cfg=None, timeout=120, max_retries=6) -> tuple[int, bytes]:
    d = CACHE / "blobs"
    d.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()
    p, meta = d / key, d / f"{key}.status"
    if meta.exists():
        status = int(meta.read_text())
        return status, (p.read_bytes() if p.exists() else b"")
    host = urlparse(url).netloc
    min_interval = ((cfg or {}).get("rate_limits") or {}).get(host, 0.0)
    delay = 3.0
    for _ in range(max_retries):
        _limiter.wait(host, min_interval)
        try:
            r = _session.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        except requests.RequestException as e:
            log.warning("GET %s failed (%s)", url, e)
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(delay)
            delay = min(delay * 2, 120)
            continue
        if r.status_code == 200:
            p.write_bytes(r.content)
        meta.write_text(str(r.status_code))
        return r.status_code, (r.content if r.status_code == 200 else b"")
    return -1, b""


def load_prompt(name: str) -> dict:
    d = yaml.safe_load((ROOT / "prompts" / f"{name}.yaml").read_text())
    d["name"] = name
    return d


_llm_cache = None


def llm_chat(cfg, role: str, prompt: dict, variables: dict, *, sample_idx=0, max_tokens=None,
             cache_only=False) -> dict | None:
    """Chat call to cfg['llm'][role], cached on disk. Sample i uses seed cfg['seed'] + i."""
    global _llm_cache
    if _llm_cache is None:
        _llm_cache = DiskCache("llm")
    from openai import OpenAI

    lc = cfg["llm"][role]
    messages = []
    if prompt.get("system"):
        messages.append({"role": "system", "content": prompt["system"].strip()})
    messages.append({"role": "user", "content": prompt["user"].format(**variables).strip()})
    thinking = bool(lc.get("enable_thinking", False))
    params = {"temperature": lc.get("temperature", 0.0), "top_p": lc.get("top_p", 1.0),
              "max_tokens": max_tokens or lc.get("max_tokens", 2048)}
    sampling_extra = {k: lc[k] for k in ("top_k", "min_p") if k in lc}
    seed = int(cfg.get("seed", 0)) + sample_idx
    key = stable_hash({"model": lc["model"], "prompt": prompt["name"], "v": prompt["version"],
                       "messages": messages, "params": params, "extra": sampling_extra, "thinking": thinking,
                       "seed": seed, "i": sample_idx})
    hit = _llm_cache.get(key)
    if hit is None and cache_only:
        return None
    if hit is None:
        client = OpenAI(base_url=lc["base_url"], api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), timeout=1800)
        extra = {"chat_template_kwargs": {"enable_thinking": thinking}, "seed": seed, **sampling_extra}
        for attempt in range(5):
            try:
                resp = client.chat.completions.create(model=lc.get("served_name", lc["model"]), messages=messages,
                                                      extra_body=extra, **params)
                break
            except Exception as e:  # server not up yet
                if getattr(e, "status_code", None) == 400:  # e.g. prompt too long
                    log.warning("LLM %s request rejected (%s)", role, str(e)[:200])
                    resp = None
                    break
                log.warning("LLM %s call failed (%s); retry", role, e)
                time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"LLM {role} unreachable at {lc['base_url']}")
        hit = ({"text": resp.choices[0].message.content or "", "finish_reason": resp.choices[0].finish_reason}
               if resp is not None else {"text": "", "finish_reason": "rejected"})
        _llm_cache.set(key, hit)
    return {"text": hit["text"], "json": parse_json_block(hit["text"]), "finish_reason": hit.get("finish_reason"),
            "model": lc["model"] + ("+thinking" if thinking else "+no_thinking"), "prompt": prompt["name"],
            "prompt_version": prompt["version"]}


def parse_json_block(text: str):
    """Last JSON object in a reply (after </think>)."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.replace("```json", "```")
    candidates = []
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start:i + 1])
    for c in reversed(candidates):
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            continue
    return None
