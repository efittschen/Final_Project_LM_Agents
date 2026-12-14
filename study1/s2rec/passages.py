"""PDF -> S2 body passages, via GROBID 0.7.2.

Sections and paragraphs are joined with blank lines. Passages are whole sentences up to 480 mxbai tokens with
one sentence of overlap, never across sections. Papers whose S2 text glues sentences (~Feb-Jun 2024) aren't
handled.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import paths

LIMIT = 480
NS = {"t": "http://www.tei-c.org/ns/1.0"}


@dataclass
class Passage:
    section: str | None
    start: int  # S2's offsets are ours + a small constant (usually 1)
    end: int
    text: str
    sentences: list[tuple[int, int]] = field(default_factory=list)


def sections(tei: str) -> list[tuple[str | None, list[list[str]]]]:
    root = ET.fromstring(tei)
    out = []
    for div in root.find(".//t:text/t:body", NS).findall("t:div", NS):
        h = div.find("t:head", NS)
        head = "".join(h.itertext()) if h is not None else None
        paras = []
        for p in div.findall("t:p", NS):
            ss = ["".join(s.itertext()) for s in p.findall("t:s", NS)] or ["".join(p.itertext())]
            ss = [s for s in ss if s.strip()]
            if ss:
                paras.append(ss)
        out.append((head, paras))
    return out


def layout(secs, joiner: str = " "):
    """S2 body text and sentence spans [(section, start, end)]."""
    text, spans = "", []
    for k, (head, paras) in enumerate(secs):
        if head:
            text += ("\n\n" if text else "") + head
        for para in paras:
            base = len(text) + (2 if text else 0)
            block = ""
            for s in para:
                spans.append((k, base + len(block), base + len(block) + len(s)))
                block += s + joiner
            text += ("\n\n" if text else "") + block
    return text, spans


@lru_cache(1)
def _tokenizer():
    from tokenizers import Tokenizer
    p = Path(paths.MXBAI) / "tokenizer.json"
    tok = Tokenizer.from_file(str(p)) if p.exists() else Tokenizer.from_pretrained(paths.MXBAI)
    tok.no_truncation()
    tok.no_padding()
    return tok


def n_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def cut(text, spans, limit: int = LIMIT):
    """Passages as (section, first sentence, last sentence)."""
    out = []
    for k in sorted({k for k, _, _ in spans}):
        ss = [(i, a, b) for i, (kk, a, b) in enumerate(spans) if kk == k]
        cur = []
        for j, (_, a, b) in enumerate(ss):
            if cur and n_tokens(text[ss[cur[0]][1]:b]) + 2 > limit:
                out.append((k, ss[cur[0]][0], ss[cur[-1]][0]))
                last = ss[cur[-1]]
                cur = [cur[-1]] if n_tokens(text[last[1]:b]) + 2 <= limit else []
            cur.append(j)
        if cur:
            out.append((k, ss[cur[0]][0], ss[cur[-1]][0]))
    return out


def passages_from_tei(tei: str, joiner: str = " ") -> list[Passage]:
    secs = sections(tei)
    text, spans = layout(secs, joiner)
    out = []
    for k, i, j in cut(text, spans):
        a, b = spans[i][1], spans[j][2]
        out.append(Passage(secs[k][0], a, b, text[a:b], [(s - a, e - a) for _, s, e in spans[i:j + 1]]))
    return out


def passages_from_pdfs(pdfs: list[str | Path]) -> list[list[Passage]]:
    from . import grobid
    return [passages_from_tei(t) for t in grobid.tei(pdfs)]


def passages_from_pdf(pdf: str | Path) -> list[Passage]:
    return passages_from_pdfs([pdf])[0]
