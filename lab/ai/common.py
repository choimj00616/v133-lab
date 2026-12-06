"""Shared paths and helpers."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import subprocess
from pathlib import Path

LAB = Path("/opt/v133_lab")
DOCS = LAB / "docs"
STATE = LAB / "logs" / "ai_state.json"
EVO_DB = "/opt/v133_evo/db/mh_v2.sqlite"
EVO_LOG = "/opt/v133_evo/logs/mh_evolve.log"
COMMS = ["/opt/v133_evo/venv/bin/python", "comms.py"]
COMMS_DIR = "/opt/v133_evo/src/comms"
KST = dt.timezone(dt.timedelta(hours=9))


def now_kst() -> dt.datetime:
    return dt.datetime.now(KST)


def ro(path: str = EVO_DB) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def write_doc(name: str, text: str) -> Path:
    """docs/<name>.md (name: [A-Za-z0-9_.-], so the lab dashboard /docs serves it)."""
    p = DOCS / f"{name}.md"
    tmp = p.with_suffix(".md.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)
    return p


def post(kind: str, text: str, dry: bool = False) -> None:
    if dry:
        print(f"[board {kind}] {text}")
        return
    subprocess.run([*COMMS, "post", "--as", "claude", "--kind", kind, text[:1500]], cwd=COMMS_DIR,
                   capture_output=True, text=True, timeout=60)


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(st: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1))
    tmp.replace(STATE)
