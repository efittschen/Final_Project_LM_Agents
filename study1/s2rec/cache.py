"""SQLite caches for embeddings, Vespa output and fits. S2REC_CACHE sets the directory (off disables them)."""
from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from pathlib import Path

from . import paths

_env = os.environ.get("S2REC_CACHE", "")
OFF = _env.lower() in ("off", "0", "none")
DIR = Path(_env) if _env and not OFF else paths.PKG.parent / "cache" / "s2rec"


def key(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode("utf-8", "surrogatepass")).hexdigest()


class Store:

    def __init__(self, name: str):
        self.path = DIR / f"{name}.sqlite"
        self._db = None
        self._lock = threading.Lock()

    def _conn(self):
        if self._db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path, timeout=600, check_same_thread=False)
            self._db.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v BLOB NOT NULL)")
            self._db.commit()
        return self._db

    def get(self, keys) -> dict:
        keys = list(keys)
        if OFF or not keys:
            return {}
        out = {}
        with self._lock:
            db = self._conn()
            for i in range(0, len(keys), 900):
                ch = keys[i:i + 900]
                out.update(db.execute(f"SELECT k, v FROM kv WHERE k IN ({','.join('?' * len(ch))})", ch).fetchall())
        return out

    def put(self, items) -> None:
        items = list(items)
        if OFF or not items:
            return
        with self._lock:
            db = self._conn()
            db.executemany("INSERT OR REPLACE INTO kv VALUES (?, ?)", items)
            db.commit()
