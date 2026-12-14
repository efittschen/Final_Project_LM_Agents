"""Embedding part of the S2 score: sign bits of mxbai-embed-large-v1 (fp32) CLS vectors.

E(d) = 0.6 * (1/(1+d) - 1/409) / (1/158 - 1/409), d = Hamming distance between passage and query bits.
"""
from __future__ import annotations

import numpy as np

from . import cache, paths

PROMPT = "Represent this sentence for searching relevant passages: "
_STORE = cache.Store("mxbai_bits")


def E(d):
    return 0.6 * (1 / (1 + np.asarray(d, float)) - 1 / 409) / (1 / 158 - 1 / 409)


class Embedder:
    def __init__(self, device: str | None = None, batch_size: int | None = None):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.bs = batch_size or (64 if self.device.startswith("cuda") else 8)
        base = f"{str(paths.MXBAI).rstrip('/').split('/')[-1]}|fp32|cls|512|"
        self.tag = base + self.device.split(":")[0]
        self.tags = [base + "cuda"] + ([self.tag] if self.tag != base + "cuda" else [])  # prefer GPU-computed bits
        self.tok = self.model = None
        self.cache: dict[str, np.ndarray] = {}

    def _load(self):
        if self.model is None:
            from transformers import AutoModel, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(paths.MXBAI)
            self.model = AutoModel.from_pretrained(paths.MXBAI, dtype=self.torch.float32).to(self.device).eval()

    def bits(self, texts) -> np.ndarray:
        """Sign bits [n, 1024], cached per text."""
        texts = list(texts)
        todo = list(dict.fromkeys(t for t in texts if t not in self.cache))
        keys = {t: cache.key(self.tag, t) for t in todo}
        for tag in self.tags:
            look = {t: cache.key(tag, t) for t in todo if t not in self.cache}
            got = _STORE.get(look.values())
            for t, k in look.items():
                if k in got:
                    self.cache[t] = np.unpackbits(np.frombuffer(got[k], np.uint8)).astype(bool)
        order = sorted((t for t in todo if t not in self.cache), key=len, reverse=True)
        if order:
            self._load()
        new = []
        for i in range(0, len(order), self.bs):
            chunk = order[i:i + self.bs]
            b = self.tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                v = self.model(**b).last_hidden_state[:, 0].float().cpu().numpy()
            for t, x in zip(chunk, v):
                self.cache[t] = x > 0
                new.append((keys[t], np.packbits(x > 0).tobytes()))
            if len(new) >= 2048 or i + self.bs >= len(order):
                _STORE.put(new)
                new = []
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, 1024), bool)

    def query_bits(self, query: str) -> np.ndarray:
        return self.bits([PROMPT + query])[0]


def hamming(bits: np.ndarray, qbits: np.ndarray) -> np.ndarray:
    return (bits != qbits).sum(-1)


_model: Embedder | None = None


def model(device: str | None = None) -> Embedder:
    global _model
    if _model is None or (device is not None and _model.device != device):
        _model = Embedder(device)
    return _model
