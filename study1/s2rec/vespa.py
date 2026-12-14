"""Vespa's own query parser, language detection and tokenizer (Java tools in java/), cached."""
from __future__ import annotations

import json
import re
import subprocess

from . import cache, paths

WS = re.compile(r"[\t\r\n]+")
LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
_parse: dict[str, dict] = {}
_lang: dict[str, str] = {}
_tok: dict[tuple[str, str], list[str]] = {}
TAG = "vespa-8.763.13|opennlp|langdetect-183"
_STORE = cache.Store("vespa")


def _from_disk(kind, todo, keyf, decode):
    keys = {x: cache.key(TAG, kind, *keyf(x)) for x in todo}
    got = _STORE.get(keys.values())
    return {x: decode(got[k]) for x, k in keys.items() if k in got}


def _to_disk(kind, items, keyf, encode):
    _STORE.put((cache.key(TAG, kind, *keyf(x)), encode(v)) for x, v in items)


def _run(tool, main, args, lines):
    cp = f"{tool / 'classes'}:{tool / 'lib'}/*"
    r = subprocess.run([paths.java(), "-cp", cp, main, *args], input="".join(lines), capture_output=True, text=True,
                       encoding="utf-8", check=True)
    return r.stdout.splitlines()


def parse(queries: list[str]) -> list[dict]:
    """{query, language, tree, items} per query."""
    todo = list(dict.fromkeys(q for q in queries if q not in _parse))
    if todo:
        _parse.update(_from_disk("parse", todo, lambda q: (q,), json.loads))
        todo = [q for q in todo if q not in _parse]
    if todo:
        out = _run(paths.VESPA_QUERY, "QueryParse", ["weakAnd", "opennlp"], [WS.sub(" ", q) + "\n" for q in todo])
        new = dict(zip(todo, map(json.loads, out)))
        _parse.update(new)
        _to_disk("parse", new.items(), lambda q: (q,), json.dumps)
    return [_parse[q] for q in queries]


def detect(texts: list[str]) -> list[str]:
    """Language per text (ISO 639-3 or 'und')."""
    todo = list(dict.fromkeys(t for t in texts if t not in _lang))
    if todo:
        _lang.update(_from_disk("detect", todo, lambda t: (t,), str))
        todo = [t for t in todo if t not in _lang]
    if todo:
        out = _run(paths.VESPA_LANG, "VespaLangDetect", [str(paths.VESPA_LANG / "model" / "langdetect-183.bin")],
                   [f"{i}\t{WS.sub(' ', t)}\n" for i, t in enumerate(todo)])
        for line in out:
            i, _, _, dec = line.split("\t")
            _lang[todo[int(i)]] = dec
        _to_disk("detect", ((t, _lang[t]) for t in todo if t in _lang), lambda t: (t,), str)
    return [_lang[t] for t in texts]


def tokenize(texts: list[str], langs: list[str]) -> list[list[str]]:
    """Index terms: lowercased, accents removed, KStem on the English path."""
    todo = list(dict.fromkeys((t, lg) for t, lg in zip(texts, langs) if (t, lg) not in _tok))
    if todo:
        _tok.update(_from_disk("tok", todo, lambda k: (k[1], k[0]), lambda v: v.split()))
        todo = [k for k in todo if k not in _tok]
    if todo:
        out = _run(paths.VESPA_QUERY, "VespaTokenize", [],
                   [f"{i}\t{lg}\t{WS.sub(' ', t)}\n" for i, (t, lg) in enumerate(todo)])
        got = dict(l.split("\t", 1) if "\t" in l else (l, "") for l in out)
        for i, k in enumerate(todo):
            _tok[k] = got.get(str(i), "").split()
        _to_disk("tok", ((k, _tok[k]) for k in todo), lambda k: (k[1], k[0]), " ".join)
    return [_tok[(t, lg)] for t, lg in zip(texts, langs)]


def english_path(decision: str, text: str) -> bool:
    """True for 'eng' and for undecided Latin-script text."""
    if decision == "eng":
        return True
    if decision != "und":
        return False
    letters = LATIN.findall(text or "")
    return len(letters) >= 0.5 * max(1, sum(c.isalpha() for c in (text or "")))
