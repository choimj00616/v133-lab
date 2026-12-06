"""(7) Problem triage every 30 minutes: collect problems, and for a **new** problem signature ask the
model for a diagnosis.  Read-only: the note goes to the board and docs/; nothing is fixed here."""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import subprocess
import time

from lab.ai import cli, common

MAX_PER_DAY = 6
QUIET_H = 12                       # the same signature is not re-diagnosed within this many hours


def _cycles(n=6):
    out = []
    try:
        with open(common.EVO_LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 3_000_000))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return out, []
    for ln in lines:
        if "cycle done: " in ln:
            try:
                d = ast.literal_eval(ln.split("cycle done: ", 1)[1])
                out.append(d)
            except (ValueError, SyntaxError):
                pass
    tail = [ln for ln in lines[-4000:] if any(w in ln for w in ("ERROR", "Traceback", "fail-open", "Error"))]
    return out[-n:], tail[-60:]


def problems() -> tuple[list[str], dict]:
    probs, ev = [], {}
    try:
        w = json.loads((common.LAB / "logs" / "watchdog_status.json").read_text())
        for p in w.get("problems") or []:
            probs.append("lab:" + str(p.get("key") if isinstance(p, dict) else p)[:80])
        ev["watchdog"] = w.get("problems")
    except (OSError, ValueError):
        pass
    # the pipeline verifier (lab.ops.verify) is the primary source: its open FAILs, and its own heartbeat
    try:
        vs = json.loads((common.LAB / "logs" / "verify" / "status.json").read_text())
        if time.time() - (vs.get("heartbeat") or 0) > 10 * 60:
            probs.append("verify:stale_heartbeat")
        for k, v in (vs.get("checks") or {}).items():
            if v.get("state") == "fail":
                probs.append(f"verify:{k}")
        ev["verify_open"] = {k: v for k, v in (vs.get("checks") or {}).items() if v.get("state") in ("fail", "warn")}
    except (OSError, ValueError):
        probs.append("verify:status_missing")
    cy, tail = _cycles()
    for d in cy:
        if d.get("errors"):
            probs.append(f"evo:cycle_errors")
        if (d.get("novelty") or {}).get("frozen"):
            probs.append("evo:elite_frozen")
        d2 = d.get("div2") or {}
        if isinstance(d2.get("llm_launch"), dict) and d2["llm_launch"].get("error"):
            probs.append("evo:div2_llm_launch_error")
        for k, v in (d2.get("extra") or {}).items():
            if isinstance(v, dict) and v.get("error"):
                probs.append(f"evo:div2_{k}_error")
        for k in ("prepare_error", "extra_error"):
            if d2.get(k):
                probs.append(f"evo:div2_{k}")
    if cy and time.time() - (cy[-1].get("ts") or 0) > 3 * 3600:
        probs.append("evo:no_cycle_3h")
    ev["cycles"] = [{k: d.get(k) for k in ("gen", "ts", "errors", "duration_s", "n_cut", "eval1", "eval2")} for d in cy]
    ev["log_errors"] = tail
    r = subprocess.run(["systemctl", "list-units", "--failed", "--no-legend", "--plain", "v133-*"],
                       capture_output=True, text=True)
    failed = [ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()]
    probs += [f"unit:{u}" for u in failed]
    ev["failed_units"] = failed
    du = shutil.disk_usage("/")
    if du.free < 10e9:
        probs.append("host:disk_low")
    try:
        mem = {ln.split(":")[0]: int(ln.split()[1]) for ln in open("/proc/meminfo")}
        if mem.get("MemAvailable", 1e9) < 2e6:
            probs.append("host:mem_low")
        ev["mem_avail_gb"] = round(mem.get("MemAvailable", 0) / 1e6, 1)
    except OSError:
        pass
    ev["disk_free_gb"] = round(du.free / 1e9, 1)
    return sorted(set(probs)), ev


PROMPT = """You are the on-call engineer of a paper-trading research server (no real orders). Problems were
detected automatically. Diagnose in Korean, concisely: 1) 무엇이 문제인가 2) 가장 그럴듯한 원인 (evidence
lines) 3) 확인할 명령 (read-only) 4) 고치는 방법 제안 (who should apply it; never restart the arena/collector
services, never delete data, never loosen trading costs or gates) 5) 긴급도 (낮음/중간/높음).

PROBLEMS: {probs}
EVIDENCE: {ev}
"""


def run(dry: bool = False) -> str:
    probs, ev = problems()
    st = common.load_state()
    d = st.setdefault("diagnose", {"seen": {}, "day": "", "n": 0})
    today = common.now_kst().strftime("%Y%m%d")
    if d.get("day") != today:
        d.update(day=today, n=0)
    if not probs:
        d["last_clear"] = time.time()
        common.save_state(st)
        return "no problems"
    sig = hashlib.sha1("|".join(probs).encode()).hexdigest()[:12]
    if time.time() - d["seen"].get(sig, 0) < QUIET_H * 3600:
        return f"known {sig}"
    if d["n"] >= MAX_PER_DAY:
        return "daily limit"
    d["n"] += 1                                  # an attempt counts even if the CLI fails (no endless retry)
    d["seen"][sig] = time.time()
    common.save_state(st)
    txt = cli.ask(PROMPT.format(probs=probs, ev=json.dumps(ev, ensure_ascii=False, default=str)[:12000]),
                  timeout=600)
    stamp = common.now_kst().strftime("%Y%m%d_%H%M")
    p = common.write_doc(f"AI_diag_{stamp}", f"# AI 문제 진단 {stamp}\n\n문제: {', '.join(probs)}\n\n{txt}\n\n"
                                            f"## 근거\n\n```json\n{json.dumps(ev, ensure_ascii=False, indent=1, default=str)[:8000]}\n```\n")
    common.post("alert", f"연구실 AI 진단: {', '.join(probs)[:300]} — 문서 docs/{p.name} (자동 적용 없음)", dry)
    return str(p)
