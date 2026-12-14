"""Resource paths, each can be overridden by an environment variable."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

PKG = Path(__file__).resolve().parent


def _p(env: str, default) -> Path:
    return Path(os.environ[env]) if os.environ.get(env) else Path(default)


# local copy or HF id
_local_mxbai = PKG.parent / "models" / "mxbai-embed-large-v1"
MXBAI = os.environ.get("S2REC_MXBAI") or (str(_local_mxbai) if _local_mxbai.exists() else
                                         "mixedbread-ai/mxbai-embed-large-v1")
VESPA_QUERY = _p("S2REC_VESPA_QUERY", PKG / "java" / "vespa_query")
VESPA_LANG = _p("S2REC_VESPA_LANGDETECT", PKG / "java" / "vespa_langdetect")
DF = _p("S2REC_DF", PKG / "data" / "df_abstracts.json")
WEIGHTS = _p("S2REC_WEIGHTS", PKG / "data" / "word_weights.json")
GROBID_SIF = _p("S2REC_GROBID_SIF", PKG / "grobid" / "grobid-0.7.2-s2.sif")


def java() -> str:
    j = os.environ.get("S2REC_JAVA") or shutil.which("java")
    if not j:
        raise RuntimeError("java (>= 17) not found: put it on PATH or set S2REC_JAVA")
    return j
