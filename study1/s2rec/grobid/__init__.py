"""GROBID 0.7.2 in batch mode, one process per call (same TEI as the web service).

The image is lfoppiano/grobid:0.7.2 with a patched pdfalto (see s2rec/README.md):
python -m s2rec.grobid build
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .. import paths

HERE = Path(__file__).resolve().parent
BASE_IMAGE = "docker://lfoppiano/grobid:0.7.2"
BATCH = ["org.grobid.core.main.batch.GrobidMain", "-gH", "grobid-home", "-dIn", "/mnt/in", "-dOut", "/mnt/out",
         "-exe", "processFullText", "-segmentSentences", "-ignoreAssets"]


def _apptainer() -> str:
    a = shutil.which("apptainer") or shutil.which("singularity")
    if not a:
        raise RuntimeError("apptainer not found")
    return a


def tei(pdfs: list[str | Path], sif: str | Path | None = None, heap: str = "2500m",
        timeout: float | None = None) -> list[str]:
    """TEI XML per PDF, from one GROBID process."""
    sif = Path(sif or paths.GROBID_SIF)
    if not sif.exists():
        raise FileNotFoundError(f"{sif}: build it with `python -m s2rec.grobid build`")
    with tempfile.TemporaryDirectory(prefix="s2rec-grobid-") as d:
        d = Path(d)
        (d / "in").mkdir()
        (d / "out").mkdir()
        for i, p in enumerate(pdfs):
            shutil.copy(p, d / "in" / f"{i:06d}.pdf")
        # GROBID writes temp files into the image; cap the heap
        r = subprocess.run([_apptainer(), "exec", "--cleanenv", "--writable-tmpfs", "--pwd", "/opt/grobid",
                            "--bind", f"{d / 'in'}:/mnt/in", "--bind", f"{d / 'out'}:/mnt/out", str(sif),
                            "java", f"-Xmx{heap}", "-cp", "grobid-service/lib/*", *BATCH],
                           capture_output=True, text=True, timeout=timeout)
        out, missing = [], []
        for i, p in enumerate(pdfs):
            f = d / "out" / f"{i:06d}.tei.xml"
            out.append(f.read_text() if f.exists() else None)
            if not f.exists():
                missing.append(str(p))
        if missing:
            raise RuntimeError(f"GROBID gave no TEI for {missing} (exit {r.returncode}):\n{(r.stdout + r.stderr)[-2000:]}")
        return out


def build(out: str | Path | None = None, base: str = BASE_IMAGE) -> Path:
    """Build the image: base image + ./pdfalto (no root needed)."""
    out = Path(out or paths.GROBID_SIF)
    app = _apptainer()
    with tempfile.TemporaryDirectory(prefix="s2rec-build-") as d:
        sbx = Path(d) / "sbx"
        subprocess.run([app, "build", "--sandbox", str(sbx), base], check=True)
        shutil.copy(HERE / "pdfalto", sbx / "opt/grobid/grobid-home/pdfalto/lin-64/pdfalto")
        subprocess.run([app, "build", "--force", str(out), str(sbx)], check=True)
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        print(build(*sys.argv[2:3]))
