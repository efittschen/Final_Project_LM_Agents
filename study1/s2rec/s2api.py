"""S2 snippet search, the only code here that calls S2 (S2_API_KEY). Requests are spaced >= 1.6 s, don't run
two processes that call S2 at once.
"""
from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

URL = "https://api.semanticscholar.org/graph/v1/snippet/search"
SPACING = 1.6
COLUMNS = ["rank", "score", "text", "kind", "section", "start", "end", "corpusId", "title"]
_lock, _last = threading.Lock(), [0.0]
log = logging.getLogger("s2rec.s2api")
stats: Counter = Counter()  # per-process counts


@dataclass
class S2List:
    query: str
    rows: pd.DataFrame  # rank 1 = best
    fetched_at: str | None = None  # UTC, None if unknown
    limit: int | None = None  # requested limit
    paper_ids: list[str] | None = None  # if restricted to these papers

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"query": self.query, "fetched_at": self.fetched_at, "limit": self.limit,
                                          "paper_ids": self.paper_ids,
                                          "rows": self.rows.to_dict("records")}, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "S2List":
        j = json.loads(Path(path).read_text())
        return cls(j["query"], pd.DataFrame(j["rows"]), j.get("fetched_at"), j.get("limit"), j.get("paper_ids"))


def fetch_s2_list(query: str, limit: int = 1000, paper_ids: list[str] | None = None,
                  max_retries: int = 20, max_wait: float = 120.0) -> S2List:
    """One snippet-search request (limit <= 1000) with backoff on 429, 5xx and network errors."""
    import requests
    params = {"query": query[:1000], "limit": limit}
    if paper_ids:
        params["paperIds"] = ",".join(paper_ids)
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
    delay = 2.0
    for attempt in range(1, max_retries + 1):
        with _lock:
            time.sleep(max(0.0, _last[0] + SPACING - time.time()))
            _last[0] = time.time()
        fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        stats["requests"] += 1
        t0 = time.time()
        try:
            r = requests.get(URL, params=params, headers=headers, timeout=60)
        except (requests.Timeout, requests.ConnectionError) as e:
            stats["network_error"] += 1
            what = f"network error {type(e).__name__}"
        else:
            if r.status_code == 200:
                stats["ok"] += 1
                return S2List(query, _rows(r.json()), fetched_at, limit, paper_ids)
            if r.status_code != 429 and r.status_code < 500:
                stats["failed"] += 1
                log.error("S2 HTTP %d (not retried): %s | %r", r.status_code, r.text[:200], query[:80])
                r.raise_for_status()
            stats["http_429" if r.status_code == 429 else "http_5xx"] += 1
            what = f"HTTP {r.status_code}"
        wait = delay * (1 + random.random() * 0.5)
        log.warning("S2 %s after %.1fs, try %d/%d, waiting %.0fs | %r", what, time.time() - t0, attempt, max_retries,
                    wait, query[:80])
        time.sleep(wait)
        delay = min(delay * 2, max_wait)
    stats["failed"] += 1
    log.error("S2 gave up after %d tries | %r", max_retries, query[:80])
    raise RuntimeError(f"S2 snippet search failed after {max_retries} tries: {query[:80]!r}")


def _rows(body: dict) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(body.get("data") or [], 1):
        sn, pp = d.get("snippet") or {}, d.get("paper") or {}
        off = sn.get("snippetOffset") or {}
        rows.append(dict(rank=i, score=d.get("score"), text=sn.get("text") or "", kind=sn.get("snippetKind"),
                         section=sn.get("section"), start=off.get("start"), end=off.get("end"),
                         corpusId=str(pp.get("corpusId")), title=pp.get("title")))
    return pd.DataFrame(rows, columns=COLUMNS)
