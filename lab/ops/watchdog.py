"""Lab watchdog (no language model): health and integrity checks every 15 minutes, alerts to the comms board.

    python -m lab.ops.watchdog [--dry-run]

Checks (each produces ok / warn / alert):
* G3 daemons ``v133-lab-gp@us`` / ``@crypto``: active, restart count, status file fresh (< 30 min), throughput > 0.
* Ledger: opens and audits (``counts``: schema digest, id gaps), validation/sealed reads unchanged since the last run
  (a new read is an alert: reads need the user's approval), G3 trials in the ledger >= evaluated per status.
* Stores: US and crypto manifests verify (no changed/added/removed parquet), selection files end on/before the
  selection end.
* Host: free disk, available memory, load.
* Search events: a growing ``n_screen_pass`` (candidate over the critical t) -> note for Claude's review.

State: ``/opt/v133_lab/logs/watchdog_state.json`` (alert de-duplication: an unchanged problem is re-posted every 6 h).
Summary: ``/opt/v133_lab/logs/watchdog_status.json``; a daily ledger copy goes to the backup directory.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LOGS = Path(os.environ.get("LAB_LOG_DIR", "/opt/v133_lab/logs"))
STATE = LOGS / "watchdog_state.json"
STATUS = LOGS / "watchdog_status.json"
COMMS = ["/opt/v133_evo/venv/bin/python", "comms.py"]
COMMS_DIR = "/opt/v133_evo/src/comms"
REPOST_H = 6
MARKETS = ("crypto", "crypto_wide", "crypto_xwide", "crypto_e2")   # running daemons (us, us_long stopped 2026-11-28; us_wide
# stopped 2026-11-29 by owner decision; crypto_e2 = G3E, unit v133-lab-gp2@crypto_e2)
UNIT = {"crypto_e2": "v133-lab-gp2@crypto_e2.service"}


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()


def stopped_on_purpose(m: str) -> bool:
    """Inactive *and* disabled: an operator stopped the daemon deliberately (not a crash or a stall)."""
    u = UNIT.get(m, f"v133-lab-gp@{m}.service")
    return _sh("systemctl", "is-active", u) != "active" and _sh("systemctl", "is-enabled", u) == "disabled"


def check_units(out: list) -> None:
    for m in MARKETS:
        u = UNIT.get(m, f"v133-lab-gp@{m}.service")
        active = _sh("systemctl", "is-active", u)
        nres = _sh("systemctl", "show", u, "-p", "NRestarts", "--value")
        if stopped_on_purpose(m):
            continue                                    # reported under "stopped" in the status file, no alert
        if active != "active":
            out.append(("alert", f"unit:{m}", f"{u} is {active}"))
        elif nres and int(nres) > 0:
            out.append(("warn", f"restarts:{m}:{nres}", f"{u} restarted {nres} times (see logs/gp_{m}.log)"))


def check_status(out: list, info: dict) -> None:
    from lab import labcfg
    paths = {m: (labcfg.crypto_data_dir() if m.startswith("crypto") else labcfg.data_dir()) / "search" /
             f"status_{m}.json" for m in MARKETS}
    for m, p in paths.items():
        if not p.exists():
            out.append(("alert", f"status-missing:{m}", f"{p} missing"))
            continue
        s = json.loads(p.read_text())
        age = (_now() - _dt.datetime.fromisoformat(s["updated"])).total_seconds() / 60
        info[m] = {k: s.get(k) for k in ("gen", "n_evaluated", "evals_per_hour", "best_t_full", "best_t_full_key",
                                         "critical_t", "n_screen_pass", "population", "rss_mb")}
        info[m]["status_age_min"] = round(age, 1)
        if stopped_on_purpose(m):
            info[m]["stopped"] = "inactive and disabled (operator)"
            continue
        if age > 30:
            out.append(("alert", f"stalled:{m}", f"{m} search status not updated for {age:.0f} min"))
        if (s.get("evals_per_hour") or 0) <= 0:
            out.append(("alert", f"rate:{m}", f"{m} search throughput is zero"))


def check_ledger(out: list, info: dict, prev: dict) -> None:
    from lab import ledger as L
    from lab.search import market as MK
    try:
        led = L.Ledger()
        cu = led.counts("us")
        cc = MK.crypto_ledger().counts("crypto")
    except Exception as exc:                                    # any ledger failure is an alert
        out.append(("alert", "ledger", f"ledger check failed: {type(exc).__name__}: {exc}"))
        return
    reads = {"us": {w: cu["reads"][w]["total"] for w in ("validation", "sealed")},
             "crypto": {w: cc["reads"][w]["total"] for w in ("validation", "sealed")}}
    info["ledger"] = {"reads": reads, "us_trials": cu["trials"]["total_evals"], "crypto_trials": cc["trials"]["total_evals"],
                      "us_remaining": cu["remaining"], "audit_us": cu.get("audit"), "audit_crypto": cc.get("audit")}
    for name, c in (("us", cu), ("crypto", cc)):
        gaps = (c.get("audit") or {}).get("id_gaps") or {}
        if any(int(v) for v in gaps.values()):
            out.append(("alert", f"ledger-gaps:{name}", f"ledger id gaps detected ({name}): {gaps}"))
    if prev.get("reads") and prev["reads"] != reads:
        out.append(("alert", f"ledger-read:{json.dumps(reads, sort_keys=True)}",
                    f"validation/sealed read count changed: {prev['reads']} -> {reads} (reads need approval)"))
    from lab.search import gp2
    from lab.search.gp import FAMILY_BY_MARKET
    gp2.register()                      # crypto_e2 -> G3E (registered at run time, gp.py is unchanged)
    for m in MARKETS:
        c, fam = (cc if m.startswith("crypto") else cu), FAMILY_BY_MARKET[m]
        g3 = c["trials"]["by_track_family"].get("B", {}).get(fam, 0)
        n_eval = (info.get(m) or {}).get("n_evaluated") or 0
        if g3 < n_eval:
            out.append(("alert", f"uncounted:{m}", f"{m}: G3 evaluated {n_eval} > counted {g3}"))
    info["_reads"] = reads


def check_stores(out: list, info: dict) -> None:
    from lab import labcfg, store, store_crypto
    from lab import ledger as L
    for name, fn in (("us", store.verify_manifest), ("crypto", store_crypto.verify_manifest)):
        try:
            ch = fn()
        except Exception as exc:
            out.append(("alert", f"manifest-err:{name}", f"{name} manifest check failed: {exc}"))
            continue
        if ch:
            out.append(("alert", f"manifest:{name}:{len(ch)}", f"{name} store differs from MANIFEST: {ch[:3]}"))
    wd = L.load_windows(labcfg.WINDOWS_PATH)
    for m, d, pat in (("us", labcfg.data_dir() / "search", "sel_us_*.json"),
                      ("crypto", labcfg.crypto_data_dir() / "search", "sel_crypto_*.json")):
        end = str(L.window_bounds(wd, m, "selection")[1])
        for p in d.glob(pat):
            meta = json.loads(p.read_text())
            last = str(meta.get("last_date") or meta.get("last"))[:10]
            if last > end or str(meta.get("eval_end"))[:10] > end:
                out.append(("alert", f"selfile:{p.name}", f"{p.name} extends past the {m} selection end {end}"))


def check_host(out: list, info: dict) -> None:
    du = shutil.disk_usage("/opt/v133_lab")
    free_gb = du.free / 2 ** 30
    mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()[:5]}
    avail_gb = mem.get("MemAvailable", 0) / 2 ** 20
    load = os.getloadavg()
    info["host"] = {"disk_free_gb": round(free_gb, 1), "mem_avail_gb": round(avail_gb, 1), "load": load}
    if free_gb < 20:
        out.append(("alert", "disk", f"disk free {free_gb:.0f} GB"))
    if avail_gb < 3:
        out.append(("alert", "mem", f"available memory {avail_gb:.1f} GB"))


def check_events(out: list, info: dict, prev: dict) -> None:
    for m in MARKETS:
        n = (info.get(m) or {}).get("n_screen_pass") or 0
        if n > (prev.get("screen", {}).get(m) or 0):
            out.append(("note", f"screen:{m}:{n}", f"{m}: {n} candidate(s) currently pass the screen (t >= critical "
                                                    f"{info[m].get('critical_t'):.2f} over all candidates so far); "
                                                    "Claude reviews at the next scheduled check"))


def post(kind: str, text: str, dry: bool) -> None:
    if dry:
        print(f"[{kind}] {text}")
        return
    subprocess.run([*COMMS, "post", "--as", "claude", "--kind", kind, f"연구실 감시: {text}"], cwd=COMMS_DIR,
                   capture_output=True, text=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    prev = json.loads(STATE.read_text()) if STATE.exists() else {}
    out: list = []
    info: dict = {}
    for fn in (check_units,):
        fn(out)
    check_status(out, info)
    check_ledger(out, info, prev)
    check_stores(out, info)
    check_host(out, info)
    check_events(out, info, prev)
    now = _now()
    posted = prev.get("posted", {})
    for level, key, text in out:
        last = posted.get(key)
        if last and (now - _dt.datetime.fromisoformat(last)).total_seconds() < REPOST_H * 3600:
            continue
        post("alert" if level == "alert" else "note", text, a.dry_run)
        posted[key] = now.isoformat(timespec="seconds")
    live = {k for _, k, _ in out}
    posted = {k: v for k, v in posted.items() if k in live}
    today = now.strftime("%Y%m%d")
    if prev.get("backup_day") != today and not a.dry_run:
        from lab import labcfg
        bdir = Path(os.environ.get("LAB_BACKUP_DIR", "/opt/v133_lab/backups"))
        shutil.copy2(labcfg.ledger_path(), bdir / f"lab_ledger.daily_{today}.sqlite")
    reads = info.pop("_reads", prev.get("reads"))
    state = {"posted": posted, "reads": reads, "backup_day": today if not a.dry_run else prev.get("backup_day"),
             "screen": {m: (info.get(m) or {}).get("n_screen_pass") or 0 for m in MARKETS}}
    if not a.dry_run:
        STATE.write_text(json.dumps(state, indent=1))
    summary = {"checked": now.isoformat(timespec="seconds"), "problems": [{"level": l, "key": k, "text": t}
                                                                         for l, k, t in out], **info}
    if not a.dry_run:
        STATUS.write_text(json.dumps(summary, indent=1, default=str))
    else:
        print(json.dumps(summary, indent=1, default=str))
    # 0 also with alerts (they are posted and written above); a crash exits 1 and the unit then shows "failed"
    return 0


if __name__ == "__main__":
    sys.exit(main())
