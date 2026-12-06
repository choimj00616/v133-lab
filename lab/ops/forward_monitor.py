"""Weekly watch of the crypto forward record (owner decision 2026-11-28: weekly, recorded, never a judgment).

    python -m lab.ops.forward_monitor

Builds the forward store panel, asks the ledger for a watch (``Ledger.monitor_slice``: needs the owner's grant for the
list hash, at most one watch per 6 days, the watch row is committed before data is returned, the sealed read budget
is untouched), evaluates every entry of the frozen list on the sealed days so far with the judgment's own code
(``lab.candidates.evaluate``) and writes a Korean report marked "관찰 — 판정 아님". Nothing here can change the list,
its pass rule or its judgment date (all in the list hash); the judgment is the single sealed read after 2027-12-15.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

LISTS = (("CR_C2", "lab.candidates"), ("CR_C3", "lab.candidates4"))   # CR_C3: candidates4 (CANDIDATES.md section 12)
STORE = Path("/opt/v133_lab/lab_data_crypto_fwd/store")
OUT = Path("/opt/v133_lab/lab_data_crypto_fwd/monitor")
FIRST_WATCH = "2026-12-25"     # CANDIDATES.md section 8: weekly watches start once the sealed window (12-16) has data


def too_early(today: str | None = None) -> bool:
    import time
    return (today or time.strftime("%Y-%m-%d", time.gmtime())) < FIRST_WATCH


def main() -> int:
    import importlib
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if too_early():
        log.info("no watch before %s (the sealed window starts 2026-12-16); nothing asked of the ledger", FIRST_WATCH)
        return 0
    os.environ["LAB_CRYPTO_DATA_DIR"] = str(STORE)
    os.environ["LAB_CRYPTO_EXT_DIR"] = str(STORE.parent / "ext")
    from lab.search.market import crypto_ledger
    led = crypto_ledger()
    rc = 0
    for list_id, mod in LISTS:
        C = importlib.import_module(mod)
        try:
            fl = C.verified_list(led, list_id)
        except (C.Refusal, FileNotFoundError) as exc:
            log.info("%s skipped: %s", list_id, exc)
            continue
        try:
            watch(C, led, fl, list_id)
        except Exception as exc:
            log.error("%s watch failed: %s", list_id, exc)
            rc = 1
    return rc


def watch(C, led, fl, LIST_ID: str) -> None:
    from lab import panel_crypto as PC
    full = PC.build_panel("4h")
    a_idx = C.anchor_index(np.asarray(full.dates), fl.doc["anchor"], "crypto")
    ws = led.monitor_slice(full, "crypto", fl.list_hash, f"weekly watch of {LIST_ID} (not a judgment)")
    g0 = int(np.searchsorted(np.asarray(full.dates), ws.panel.dates[0])) - a_idx
    del full
    stat = (str(ws.eval_start), str(ws.eval_end))
    res = C.evaluate(fl, ws.panel, g0, {"stat": stat})
    OUT.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d", time.gmtime())
    rows = []
    lines = [f"# 코인 전진 기록 관찰 {ts} — {LIST_ID}", "",
             "> **관찰일 뿐 판정이 아닙니다.** 판정은 2027-12-16 이후 원장 봉인 읽기 한 번이며, 목록·기준·기간은 "
             "해시로 고정되어 이 관찰로 바뀌지 않습니다.", "",
             f"- 구간: {stat[0]} ~ {stat[1]} (원장 관찰 기록, 읽기 예산 사용 안 함)",
             f"- 판정 기준(참고): t ≥ {fl.t_threshold:.2f}, 비용 2배 Sharpe > 0, 플러스 분기 60% 이상", "",
             "| ID | 누적 수익 | 일수 | t | Sharpe | 비고 |", "|---|---:|---:|---:|---:|---|"]
    for e in fl.entries:
        r = res[e["id"]]
        d = r["_daily"]
        m = (d["days"] >= np.datetime64(stat[0])) & (d["days"] <= np.datetime64(stat[1])) if d["days"].size else []
        net = d["net"][m] if d["days"].size else np.array([])
        cum = float(np.prod(1 + net) - 1) if net.size else float("nan")
        s = r.get("stat") or {}
        note = "자산 소진" if r.get("wiped_out", {}).get("1.0") else ("20일 미만: 통계 없음" if not s else "")
        rows.append({"id": e["id"], "cum_ret": cum, "n_days": int(net.size), "t": s.get("t"), "sharpe": s.get("sharpe")})
        f = lambda v, nd=2: "–" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"
        lines.append(f"| {e['id']} | {f(100 * cum, 1)}% | {net.size} | {f(s.get('t'))} | {f(s.get('sharpe'))} | {note} |")
    lines += ["", f"- 목록 해시: {fl.list_hash}", f"- 자료 스냅샷: {ws.panel.snapshot_id}"]
    md = OUT / f"watch_{LIST_ID}_{ts}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / f"watch_{LIST_ID}_{ts}.json").write_text(json.dumps({"stat": stat, "rows": rows, "list_hash": fl.list_hash},
                                                     indent=1, default=str), encoding="utf-8")
    summary = ", ".join(f"{r['id'][-2:]} {100 * r['cum_ret']:+.1f}%" for r in rows if np.isfinite(r["cum_ret"]))
    subprocess.run(["/opt/v133_evo/venv/bin/python", "comms.py", "post", "--as", "claude", "--kind", "note",
                    f"서버 연구실 세션: 코인 전진 관찰 {LIST_ID}(판정 아님) {stat[0]}~{stat[1]}: {summary}. {md}"],
                   cwd="/opt/v133_evo/src/comms", capture_output=True, text=True, timeout=60)
    print(md)


if __name__ == "__main__":
    raise SystemExit(main())
