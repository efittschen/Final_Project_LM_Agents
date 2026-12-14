"""Paper full text with sections: arXiv HTML, then arXiv LaTeX source, then PDF."""
from __future__ import annotations

import gzip
import io
import re
import tarfile

from bs4 import BeautifulSoup

from .common import DiskCache, http_get_bytes, http_request, log

_cache = None


def _clean_ws(s):
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", s)).strip()


def from_arxiv_html(cfg, arxiv_id):
    r = http_request("GET", f"https://arxiv.org/html/{arxiv_id}", cfg=cfg, expect_json=False)
    if r["status"] != 200 or "ltx_document" not in r["body"]:
        return None
    soup = BeautifulSoup(r["body"], "lxml")
    for sel in ["section.ltx_bibliography", "nav", "div.ltx_page_footer", "header", "footer", "script", "style",
                "math annotation", "div.ltx_TOC"]:
        for el in soup.select(sel):
            el.decompose()
    for m in soup.select("math"):
        m.replace_with(" " + (m.get("alttext") or "") + " ")
    title = soup.select_one("h1.ltx_title")
    parts = []
    if title:
        parts.append({"section": "Title", "kind": "title", "text": title.get_text(" ", strip=True)})
    abs_ = soup.select_one("div.ltx_abstract")
    if abs_:
        h = abs_.select_one("h6")
        if h:
            h.decompose()
        parts.append({"section": "Abstract", "kind": "abstract", "text": abs_.get_text(" ", strip=True)})
    for sec in soup.select("section.ltx_section, section.ltx_appendix"):
        h = sec.find(re.compile("^h[1-6]$"))
        heading = h.get_text(" ", strip=True) if h else ""
        paras = [p.get_text(" ", strip=True) for p in sec.select("div.ltx_para, figure figcaption, h3, h4")]
        kind = "appendix" if "ltx_appendix" in sec.get("class", []) else "body"
        parts.append({"section": heading, "kind": kind, "text": _clean_ws("\n".join(paras))})
    if sum(len(p["text"]) for p in parts) < 2000:
        return None
    return parts


def _read_source(blob: bytes) -> dict[str, str]:
    files = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith((".tex", ".bbl")) and m.size < 5_000_000:
                    files[m.name] = tf.extractfile(m).read().decode("utf-8", "ignore")
    except tarfile.TarError:
        try:
            files["main.tex"] = gzip.decompress(blob).decode("utf-8", "ignore")
        except OSError:
            files["main.tex"] = blob.decode("utf-8", "ignore")
    return files


def _inline_inputs(text, files, depth=0):
    if depth > 5:
        return text

    def rep(m):
        name = m.group(1).strip()
        for cand in (name, name + ".tex"):
            for k in files:
                if k == cand or k.endswith("/" + cand):
                    return _inline_inputs(files[k], files, depth + 1)
        return ""
    return re.sub(r"\\(?:input|include)\{([^}]+)\}", rep, text)


def _latex_to_text(s):
    s = re.sub(r"(?<!\\)%.*", "", s)
    s = re.sub(r"\\begin\{(figure|table|algorithm|tabular|equation|align|lstlisting)\*?\}.*?\\end\{\1\*?\}", " ",
               s, flags=re.S)
    s = re.sub(r"\\(cite[tp]?|citep|citet|ref|eqref|autoref|cref|Cref|label|url)\*?(\[[^\]]*\])*\{[^}]*\}", " ", s)
    s = re.sub(r"\\(textbf|textit|emph|texttt|textsc|underline|mathrm|mathbf|text)\{([^}]*)\}", r"\2", s)
    s = re.sub(r"\$([^$]{0,200})\$", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", s)
    s = re.sub(r"[{}]", "", s)
    return _clean_ws(s)


def from_arxiv_latex(cfg, arxiv_id):
    status, blob = http_get_bytes(f"https://arxiv.org/e-print/{arxiv_id}", cfg=cfg)
    if status != 200 or not blob:
        return None
    files = _read_source(blob)
    mains = [k for k, v in files.items() if k.endswith(".tex") and "\\begin{document}" in v]
    if not mains:
        return None
    main = max(mains, key=lambda k: len(files[k]))
    doc = _inline_inputs(files[main], files)
    doc = doc.split("\\begin{document}", 1)[-1].split("\\end{document}", 1)[0]
    parts = []
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", doc, flags=re.S)
    if m:
        parts.append({"section": "Abstract", "kind": "abstract", "text": _latex_to_text(m.group(1))})
    body, _, appendix = doc.partition("\\appendix")
    for kind, chunk in (("body", body), ("appendix", appendix)):
        pieces = re.split(r"\\section\*?\{((?:[^{}]|\{[^{}]*\})*)\}", chunk)
        for i in range(1, len(pieces), 2):
            parts.append({"section": _latex_to_text(pieces[i]), "kind": kind, "text": _latex_to_text(pieces[i + 1])})
    if sum(len(p["text"]) for p in parts) < 2000:
        return None
    return parts


def from_pdf_url(cfg, url):
    status, blob = http_get_bytes(url, cfg=cfg)
    if status != 200 or not blob.startswith(b"%PDF"):
        return None
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(blob))
        text = "\n".join((pg.extract_text() or "") for pg in reader.pages[:60])
    except Exception as e:  # malformed PDF
        log.warning("pdf parse failed %s: %s", url, e)
        return None
    text = re.split(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", text)[0]
    if len(text) < 2000:
        return None
    # no sections in PDF text, guess headings
    text = re.sub(r"\n(\d{1,2}(?:\.\d)?\s+[A-Z][A-Za-z \-]{2,60})\n", r"\n## \1\n", text)
    return [{"section": "Full text (PDF, heuristic sections)", "kind": "body", "text": _clean_ws(text)}]


def get_fulltext(cfg, *, arxiv_id=None, pdf_url=None, abstract=None, title=None):
    """Returns (parts, access), parts = [{section, kind, text}]."""
    global _cache
    if _cache is None:
        _cache = DiskCache("fulltext")
    key = f"v1|{arxiv_id}|{pdf_url}|{bool(abstract)}"
    key = re.sub(r"[^\w|.-]", "_", key)
    import hashlib
    hkey = hashlib.sha256(key.encode()).hexdigest()
    hit = _cache.get(hkey)
    if hit:
        return hit["parts"], hit["access"]
    parts, access = None, "none"
    if arxiv_id:
        parts = from_arxiv_html(cfg, arxiv_id)
        access = "arxiv_html"
        if not parts:
            parts, access = from_arxiv_latex(cfg, arxiv_id), "arxiv_latex"
        if not parts:
            parts, access = from_pdf_url(cfg, f"https://arxiv.org/pdf/{arxiv_id}"), "arxiv_pdf"
    if not parts and pdf_url:
        parts, access = from_pdf_url(cfg, pdf_url), "oa_pdf"
    if not parts and abstract:
        parts = [{"section": "Abstract", "kind": "abstract", "text": abstract}]
        access = "abstract"
    if not parts:
        parts, access = [], "none"
    if title and not any(p["kind"] == "title" for p in parts):
        parts = [{"section": "Title", "kind": "title", "text": title}] + parts
    _cache.set(hkey, {"parts": parts, "access": access})
    return parts, access
