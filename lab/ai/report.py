"""(8) Weekly performance PDF (docs/performance_<date>.pdf, served by the lab dashboard /docs).
Rendered by tools/report/make_pdf.py in its own venv (matplotlib + reportlab, Nanum font)."""
from __future__ import annotations

import subprocess

from lab.ai import common

PY = "/opt/v133_lab/tools/report/venv/bin/python"
MAKER = "/opt/v133_lab/repo/lab/ai/make_pdf.py"
FONTS = "/opt/v133_lab/tools/report/font"


def run(dry: bool = False) -> str:
    day = common.now_kst().strftime("%Y%m%d")
    out = common.DOCS / f"performance_{day}.pdf"
    r = subprocess.run([PY, MAKER, FONTS, str(out)], capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-600:])
    common.post("note", f"연구실 주간 성과 보고서(예비) — 대시보드 :8080/docs/{out.name}", dry)
    return str(out)
