"""Pipeline verifier (2026-12-06, user request: "every step verified; any error recorded at once").

Read-only towards the old system (/opt/v133_evo): it reads the ``runs`` table (real cycles only —
dry runs roll back), state files, the evolve log tail, systemd results and the dashboards.  It
**never acts**: no restart, no rollback, no flag change.  It records and notifies.

Runs every 2 minutes (``v133-lab-verify.timer``).  Each run:
  * verifies every new 1d cycle (``runs`` rows with gen > last verified) — full record per cycle;
  * runs the periodic checks below;
  * writes ``logs/verify/status.json`` (heartbeat + latest state of every check + open issues) and
    appends to ``logs/verify/events_YYYYMMDD.jsonl`` one summary line per run, the per-cycle
    records and every state change;
  * posts to the comms board on **transitions only**: a new FAIL at once, a recovery once, a new
    WARN at most once per check per 12 h.  Recurring-by-design conditions are METRIC (recorded, never
    posted).

Severity table (ok / METRIC / WARN / FAIL)
  cycle (per gen)
    cyc.errors       notes.n_errors > 0                                    FAIL
    cyc.trials       N bookkeeping: trial_ledger(1d, gen).n1 != n_eval1, or the global n_trials step
                     between two 1d cycles != sum of trial_ledger n1 of all lanes in between  FAIL
    cyc.stage1       n_eval1 == 0 FAIL · eval1 < 50 % of budget WARN · any cut METRIC
    cyc.stage2       n_eval2 == 0                                          FAIL · cut METRIC
    cyc.gate_v3      gate_v3.status != ok                                  FAIL
    cyc.gate         gated < queue (time cut)                              WARN
    cyc.novelty      elite set frozen FAIL · sel_s > 90 s WARN
    cyc.semantic     semantic filter fail-open / sem_errors                WARN
    cyc.div2         any E-6 part error (prepare/extra/surrcorr/quota/launch/marginal)  FAIL
    cyc.llm          no LLM answer for >= 3 consecutive cycles             WARN
    cyc.duration     cycle > 1,100 s                                       WARN
    slot.cycles      a closed slot (start + 30 min past) ran only one 1d cycle — counted once per slot,
                     over the runs rows of the last 3 h                     METRIC
  per cycle, before any runs row exists
    cycle.rc         a roundrobin cycle line `lane X rc=N` with N != 0 (mh_rr_v2.err) — a cycle that
                     died never writes a runs row, so this is the "at once" signal          FAIL
  periodic
    rr.result        last round-robin slot service result / rc not success  FAIL
    cycle.fresh      last 1d cycle older than 45 min WARN · 70 min FAIL
    log.errors       new ERROR / Traceback lines in mh_evolve.log          WARN
    units.timers     a unit triggered by an active v133-* timer: last Result != success  FAIL
    units.services   dashboards / comms / remote-control services not active  FAIL
    units.failed     any v133-* unit in failed state                       FAIL
    paper.1d / 4h    status older than 26 h / 5 h FAIL · refresh failures WARN · stalled (flow) METRIC
    fetch.hist       histfetch state != ok or failed jobs FAIL · older than 26 h FAIL
    fetch.flow       flowhist errors > 0 WARN · older than 26 h WARN
    dash.8080/8081   HTTP != 200 with auth                                 FAIL
    host.disk        free < 10 GB FAIL · < 20 GB WARN;  host.mem  MemAvailable < 1.5 GB WARN
    lab.watchdog     lab watchdog problems present                         WARN
    cli.login        Claude CLI login expires in < 2 days FAIL · < 7 days WARN (checked daily)
"""
from __future__ import annotations

import argparse
import ast
import base64
import datetime as dt
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

EVO = Path("/opt/v133_evo")
DB = EVO / "db" / "mh_v2.sqlite"
LOG = EVO / "logs" / "mh_evolve.log"
RR_LOG = EVO / "logs" / "mh_rr_v2.err"
MIN_TIMERS = 8                       # fewer parsed v133 timers than this = the parser broke (live ~15)
ST2 = EVO / "state" / "mh_v2"
OUT = Path(os.environ.get("LAB_VERIFY_DIR", "/opt/v133_lab/logs/verify"))
STATUS = OUT / "status.json"
COMMS = ["/opt/v133_evo/venv/bin/python", "comms.py"]
COMMS_DIR = "/opt/v133_evo/src/comms"
SECRETS = Path("/opt/v133_lab/secrets/dashboard.env")
KST = dt.timezone(dt.timedelta(hours=9))
BUDGET_1D = 20000
WARN_REPOST_S = 12 * 3600
RETAIN_DAYS = 30
ALWAYS_ON = ("v133-evo-dash2", "v133-lab-dashboard", "v133-evo-comms", "v133-evo-claude-remote",
             "v133-lab-claude-remote")

OK, METRIC, WARN, FAIL = "ok", "metric", "warn", "fail"
RANK = {OK: 0, METRIC: 0, WARN: 1, FAIL: 2}


def kst(ts=None):
    return dt.datetime.fromtimestamp(ts or time.time(), KST).strftime("%m-%d %H:%M:%S")


def _ro():
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=20)
    return con


# ------------------------------------------------------------------ cycle checks
def check_cycle(row, prev, recent_llm, ledger=None):
    """row/prev: (gen, ts, dur, n_gen, n1, n2, n_new, n_gated, n_prom, best, rho, n_trials, notes dict)."""
    gen, ts, dur, n_gen, n1, n2, n_new, n_gated, n_prom, _b, _r, n_trials, nt = row
    out = []

    def add(name, state, detail=""):
        out.append({"check": name, "state": state, "detail": detail})

    ne = nt.get("n_errors") or len(nt.get("errors") or [])
    add("cyc.errors", FAIL if ne else OK, f"{ne} errors: {(nt.get('errors') or [])[:2]}" if ne else "")
    if ledger is not None:
        own, between = ledger
        msg = []
        if own is not None and own != n1:
            msg.append(f"trial_ledger n1 {own} != eval1 {n1}")
        if own is None:
            msg.append("no trial_ledger row")
        if prev is not None and prev[11] is not None and n_trials is not None and between is not None:
            d = n_trials - prev[11]
            if d != between:
                msg.append(f"N +{d} != ledger sum {between}")
        add("cyc.trials", FAIL if msg else OK, "; ".join(msg) or f"N +{n1}")
    cut = nt.get("n_cut") or {}
    c1, c2 = cut.get("stage1") or 0, cut.get("stage2") or 0
    if not n1:
        add("cyc.stage1", FAIL, "eval1 = 0")
    elif n1 < 0.5 * BUDGET_1D:
        add("cyc.stage1", WARN, f"eval1 {n1} < 50% of budget (cut {c1})")
    else:
        add("cyc.stage1", METRIC if c1 else OK, f"eval1 {n1}, cut {c1}")
    add("cyc.stage2", FAIL if not n2 else (METRIC if c2 else OK), f"eval2 {n2}, cut {c2}")
    gv = (nt.get("gate_v3") or {}).get("status")
    add("cyc.gate_v3", OK if gv == "ok" else FAIL, f"gate_v3 {gv}")
    q = len(nt.get("gate_queue") or [])
    add("cyc.gate", WARN if (cut.get("gate") or 0) > 0 or n_gated < q else OK, f"gated {n_gated}/{q}")
    nov = nt.get("novelty") or {}
    if nov.get("frozen"):
        add("cyc.novelty", FAIL, "elite set frozen")
    else:
        s = nov.get("sel_s")
        add("cyc.novelty", WARN if (s or 0) > 90 else OK, f"sel_s {s}")
    dv = nt.get("div") or {}
    sem = dv.get("semantic") or {}
    add("cyc.semantic", WARN if (dv.get("sem_errors") or sem.get("fail_open")) else OK,
        str(sem.get("error", ""))[:120])
    d2 = nt.get("div2")
    if d2:
        errs = []
        for k in ("prepare_error", "extra_error"):
            if d2.get(k):
                errs.append(f"{k}: {d2[k]}")
        for k, v in (d2.get("extra") or {}).items():
            if isinstance(v, dict) and v.get("error"):
                errs.append(f"{k}: {v['error']}")
        for k in ("surrcorr", "llm_quota", "llm_launch"):
            v = d2.get(k)
            if isinstance(v, dict) and v.get("error"):
                errs.append(f"{k}: {v['error']}")
        mg = (nt.get("dedup") or {}).get("marginal") or {}
        if mg.get("error"):
            errs.append(f"marginal: {mg['error']}")
        add("cyc.div2", FAIL if errs else OK, "; ".join(errs)[:300])
        recent_llm.append(bool(((d2.get("extra") or {}).get("llm") or {}).get("answer")))
        if len(recent_llm) >= 3 and not any(recent_llm[-3:]):
            add("cyc.llm", WARN, "no LLM answer for 3 cycles")
        else:
            add("cyc.llm", OK, "")
    add("cyc.duration", WARN if (dur or 0) > 1100 else OK, f"{dur:.0f}s" if dur else "")
    return out


def new_cycles(con, last_gen, limit=200):
    rows = con.execute("SELECT gen, ts, duration_s, n_generated, n_eval1, n_eval2, n_new_elite, n_gated, "
                       "n_promoted, best_fitness, surrogate_rho, n_trials, notes FROM runs WHERE gen >= ? "
                       "ORDER BY gen LIMIT ?", (max(0, last_gen), limit)).fetchall()
    out = []
    for r in rows:
        try:
            nt = json.loads(r[12] or "{}")
        except ValueError:
            nt = {}
        out.append((*r[:12], nt))
    return [r for r in out if r[12].get("lane") in (None, "1d")]


def slot_of(start):
    t = dt.datetime.fromtimestamp(start, KST)
    if t.minute < 10:
        b = (t - dt.timedelta(hours=1)).replace(minute=40, second=0, microsecond=0)
    else:
        b = t.replace(minute=10 if t.minute < 40 else 40, second=0, microsecond=0)
    return b


def closed_single_slots(cycles, now, since=None):
    """Slots (KST 'mm-dd HH:MM') whose window has closed and that held exactly one 1d cycle.
    ``since``: only slots that start at/after it are judged (a window edge must not cut a slot in two)."""
    by = {}
    for r in cycles:
        by.setdefault(slot_of(r[1] - (r[2] or 0)), []).append(r[0])
    return sorted(b.strftime("%m-%d %H:%M") for b, g in by.items()
                  if len(g) == 1 and b.timestamp() + 1800 < now and (since is None or b.timestamp() >= since))


def slot_metric(cycles):
    """Group cycles into 30-min slots (:10/:40 starts) and flag slots with one 1d cycle."""
    by = {}
    for r in cycles:
        start = r[1] - (r[2] or 0)
        t = dt.datetime.fromtimestamp(start, KST)
        base = t.replace(minute=10 if t.minute < 40 and t.minute >= 10 else (40 if t.minute >= 40 else 10),
                         second=0, microsecond=0)
        if t.minute < 10:
            base = (t - dt.timedelta(hours=1)).replace(minute=40, second=0, microsecond=0)
        by.setdefault(base.strftime("%m-%d %H:%M"), []).append(r[0])
    return by


# ------------------------------------------------------------------ periodic checks
def _systemctl_show(unit, props):
    r = subprocess.run(["systemctl", "show", unit, "-p", ",".join(props)], capture_output=True, text=True)
    return dict(ln.split("=", 1) for ln in r.stdout.splitlines() if "=" in ln)


def _timers():
    r = subprocess.run(["systemctl", "list-timers", "--all", "--no-legend", "--plain", "v133-*"],
                       capture_output=True, text=True)
    out = []
    for ln in r.stdout.splitlines():
        parts = ln.split()
        units = [p for p in parts if p.endswith(".timer")]
        if units:
            out.append(units[0])
    return out


def _http(port, path="/"):
    try:
        kv = dict(ln.strip().split("=", 1) for ln in SECRETS.read_text().splitlines() if "=" in ln)
        tok = base64.b64encode(f"{kv['DASH_USER']}:{kv['DASH_PASS']}".encode()).decode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Authorization": f"Basic {tok}"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status
    except Exception as e:  # noqa: BLE001
        return getattr(e, "code", None) or str(e)[:80]


def _age(ts):
    return time.time() - ts if ts else 1e12


def _ts_of(s):
    try:
        return dt.datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST).timestamp()
    except (TypeError, ValueError):
        return None


def rr_check(state, now):
    """Read new roundrobin lines (``lane X rc=N``): (state, detail) of the latest cycle exit, or (None, '')."""
    add_ = []

    def add(name, st, detail=""):
        add_.append((st, detail))
    # per-cycle exit codes from roundrobin (a dead cycle leaves no runs row)
    off = state.get("rr_off", 0)
    try:
        size = RR_LOG.stat().st_size
        if off == 0 or off > size:
            off = max(0, size - 50_000)
        with open(RR_LOG, "rb") as f:
            f.seek(off)
            raw = f.read(min(size - off, 5_000_000))
        state["rr_off"] = off + len(raw)
        lines = raw.decode("utf-8", "replace").splitlines()
        for i, ln in enumerate(lines):
            m = re.search(r"INFO lane (\S+) rc=(-?\d+) ([\d.]+)s", ln)
            if m:
                rc = int(m.group(2))
                state["rr_last"] = {"lane": m.group(1), "rc": rc, "at": ln[:19],
                                    "err": " ".join(lines[i + 1:i + 3])[:250] if rc else ""}
            elif ("Traceback" in ln or " ERROR " in ln) and "/_stage_" not in ln:
                state["log_bad_recent"] = (state.get("log_bad_recent", []) + ["rr: " + ln[:200]])[-10:]
                state["log_bad_ts"] = now
    except OSError as e:
        state["rr_last"] = {"rc": None, "err": str(e)}
    rl = state.get("rr_last") or {}
    if rl.get("rc") is None and rl:
        add("cycle.rc", WARN, f"rr log unreadable: {rl.get('err')}")
    elif rl:
        add("cycle.rc", FAIL if rl["rc"] != 0 else OK,
            f"lane {rl.get('lane')} rc={rl['rc']} @ {rl.get('at')} {rl.get('err', '')}")
    return add_[-1] if add_ else (None, "")


def periodic(state, now, last_cycle_ts, daily):
    out = []

    def add(name, st, detail=""):
        out.append({"check": name, "state": st, "detail": str(detail)[:300]})

    # round-robin slot result (pickle's rr_watch)
    try:
        rw = json.loads((ST2 / "rr_watch.json").read_text()).get("last") or {}
        good = str(rw.get("rc")) == "0" and rw.get("service_result") == "success"
        add("rr.result", OK if good else FAIL, f"rc {rw.get('rc')} {rw.get('service_result')} {rw.get('why')} @ {rw.get('at')}")
    except (OSError, ValueError) as e:
        add("rr.result", WARN, f"rr_watch unreadable: {e}")
    st_, det = rr_check(state, now)
    if st_:
        add("cycle.rc", st_, det)
    a = _age(last_cycle_ts)
    add("cycle.fresh", FAIL if a > 70 * 60 else (WARN if a > 45 * 60 else OK), f"last 1d cycle {a / 60:.0f} min ago")
    # evolve log: new ERROR / Traceback lines since the saved offset
    off = state.get("log_off", 0)
    try:
        size = LOG.stat().st_size
        if off > size or off == 0:
            off = max(0, size - 200_000) if off == 0 else 0
        with open(LOG, "rb") as f:
            f.seek(off)
            chunk = f.read(min(size - off, 20_000_000)).decode("utf-8", "replace")
        state["log_off"] = off + len(chunk.encode("utf-8", "replace"))
        # lines of staging dry runs (their DB path is under /_stage_) are not live failures
        bad = [ln[:200] for ln in chunk.splitlines()
               if (" ERROR " in ln or "Traceback" in ln) and "/_stage_" not in ln]
        prev_bad = state.get("log_bad_recent", [])
        if bad:
            state["log_bad_recent"] = (prev_bad + bad)[-10:]
            state["log_bad_ts"] = now
        recent = now - state.get("log_bad_ts", 0) < 3600
        add("log.errors", WARN if recent else OK, " | ".join(state.get("log_bad_recent", [])[-3:]) if recent else "")
    except OSError as e:
        add("log.errors", WARN, e)
    # every unit an active v133 timer triggers
    bad = []
    tl = _timers()
    for t in tl:
        p = _systemctl_show(t, ["Unit", "ActiveState", "UnitFileState"])
        if p.get("ActiveState") != "active":
            continue
        u = p.get("Unit")
        q = _systemctl_show(u, ["Result", "ExecMainStatus", "ActiveState", "ExecMainStartTimestampMonotonic"])
        if q.get("ExecMainStartTimestampMonotonic", "0") == "0":
            continue                                      # never ran since boot
        if q.get("Result") not in ("success", None) and q.get("ActiveState") != "activating":
            bad.append(f"{u}: {q.get('Result')} rc {q.get('ExecMainStatus')}")
    if len(tl) < MIN_TIMERS:
        add("units.timers", WARN, f"only {len(tl)} v133 timers parsed — parser or systemd output changed")
    else:
        add("units.timers", FAIL if bad else OK, "; ".join(bad) or f"{len(tl)} timers")
    down = [u for u in ALWAYS_ON if _systemctl_show(u, ["ActiveState"]).get("ActiveState") != "active"]
    add("units.services", FAIL if down else OK, ", ".join(down))
    r = subprocess.run(["systemctl", "list-units", "--failed", "--no-legend", "--plain", "v133-*"],
                       capture_output=True, text=True)
    failed = [ln.split()[0] for ln in r.stdout.splitlines() if ln.strip()]
    add("units.failed", FAIL if failed else OK, ", ".join(failed))
    # paper runs
    for lane, max_age in (("1d", 26 * 3600), ("4h", 5 * 3600)):
        try:
            ps = json.loads((ST2 / f"mh_paper_status_{lane}.json").read_text())
            ag = _age(ps.get("ts"))
            if ag > max_age:
                add(f"paper.{lane}", FAIL, f"status {ag / 3600:.1f} h old")
            elif ps.get("refresh_failures"):
                add(f"paper.{lane}", WARN, f"refresh_failures {ps['refresh_failures']}")
            elif ps.get("stalled_since") or ps.get("pos_nan"):
                add(f"paper.{lane}", METRIC, f"stalled_since {ps.get('stalled_since')} pos_nan {ps.get('pos_nan')}")
            else:
                add(f"paper.{lane}", OK, f"tracked {ps.get('tracked')} last_bar {ps.get('last_bar')}")
        except (OSError, ValueError) as e:
            add(f"paper.{lane}", FAIL, e)
    try:
        hs = json.loads((EVO / "state" / "histfetch_status.json").read_text())
        ag = _age(_ts_of(hs.get("ts") or hs.get("finished")))
        st_ = FAIL if hs.get("state") != "ok" or hs.get("failed") or ag > 26 * 3600 else OK
        add("fetch.hist", st_, f"state {hs.get('state')} failed {len(hs.get('failed') or [])} age {ag / 3600:.1f} h")
    except (OSError, ValueError) as e:
        add("fetch.hist", FAIL, e)
    try:
        fs = json.loads((EVO / "state" / "flowhist_status.json").read_text())
        ag = _age(_ts_of(fs.get("ts")))
        add("fetch.flow", WARN if fs.get("errors") or ag > 26 * 3600 else OK,
            f"state {fs.get('state')} errors {fs.get('errors')} age {ag / 3600:.1f} h")
    except (OSError, ValueError) as e:
        add("fetch.flow", WARN, e)
    for port in (8080, 8081):
        c = _http(port)
        add(f"dash.{port}", OK if c == 200 else FAIL, f"HTTP {c}")
    du = shutil.disk_usage("/")
    add("host.disk", FAIL if du.free < 10e9 else (WARN if du.free < 20e9 else OK), f"{du.free / 1e9:.1f} GB free")
    try:
        mem = {ln.split(":")[0]: int(ln.split()[1]) for ln in open("/proc/meminfo")}
        av = mem.get("MemAvailable", 0) / 1e6
        add("host.mem", WARN if av < 1.5 else OK, f"{av:.1f} GB available")
    except OSError:
        pass
    try:
        w = json.loads(Path("/opt/v133_lab/logs/watchdog_status.json").read_text())
        p = w.get("problems") or []
        add("lab.watchdog", WARN if p else OK, json.dumps(p, ensure_ascii=False)[:200] if p else "")
    except (OSError, ValueError) as e:
        add("lab.watchdog", WARN, e)
    if daily:
        try:
            r = subprocess.run(["/root/.local/bin/claude", "auth", "status"], capture_output=True, text=True,
                               timeout=60, cwd="/tmp", env=dict(os.environ, HOME="/root"))
            exp = json.loads(r.stdout).get("loginExpiresAt")
            left = (dt.datetime.fromisoformat(exp.replace("Z", "+00:00")).timestamp() - now) / 86400
            add("cli.login", FAIL if left < 2 else (WARN if left < 7 else OK), f"expires {exp} ({left:.1f} d)")
        except Exception as e:  # noqa: BLE001
            add("cli.login", WARN, f"status unavailable: {e}")
    return out


# ------------------------------------------------------------------ state, records, notifications
def load_status():
    try:
        return json.loads(STATUS.read_text())
    except (OSError, ValueError):
        return {}


def write_json(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))
    tmp.replace(p)


REPLAY = {"on": False}


def append(rec):
    if REPLAY["on"]:                       # a dry replay records nothing
        return
    f = OUT / f"events_{dt.datetime.now(KST):%Y%m%d}.jsonl"
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def post(kind, text, enabled):
    if not enabled:
        print(f"[board {kind}] {text}")
        return
    subprocess.run([*COMMS, "post", "--as", "claude", "--kind", kind, text[:1500]], cwd=COMMS_DIR,
                   capture_output=True, text=True, timeout=60)


def merge(status, results, now, post_on, source):
    """Update per-check state; return transitions."""
    checks = status.setdefault("checks", {})
    tr = []
    for r in results:
        name, st = r["check"], r["state"]
        cur = checks.get(name)
        if cur is None or cur["state"] != st:
            tr.append({"check": name, "from": cur["state"] if cur else None, "to": st, "detail": r["detail"],
                       "source": source})
            checks[name] = {"state": st, "since": now, "detail": r["detail"], "last": now,
                            "posted": cur.get("posted") if cur else None}
        else:
            cur.update(detail=r["detail"], last=now)
    for t in tr:
        c = checks[t["check"]]
        if t["to"] == FAIL:
            post("alert", f"검증 실패 [{t['check']}] {t['detail']} ({t['source']}) — 기록 logs/verify, 자동 조치 없음", post_on)
            c["posted"] = now
        elif t["to"] == WARN and (c.get("posted") is None or now - c["posted"] > WARN_REPOST_S):
            post("note", f"검증 경고 [{t['check']}] {t['detail']} ({t['source']})", post_on)
            c["posted"] = now
        elif t["to"] in (OK, METRIC) and t["from"] == FAIL:
            post("note", f"검증 회복 [{t['check']}] {t['detail']}", post_on)
    return tr


def retention():
    cut = time.time() - RETAIN_DAYS * 86400
    for f in OUT.glob("events_*.jsonl"):
        if f.stat().st_mtime < cut:
            f.unlink()


def run(post_on=False, replay_hours=None):
    OUT.mkdir(parents=True, exist_ok=True)
    now = time.time()
    status = {} if replay_hours else load_status()
    con = _ro()
    try:
        last = status.get("last_gen")
        if replay_hours:
            g0 = con.execute("SELECT COALESCE(MIN(gen), 0) FROM runs WHERE ts >= ?",
                             (now - replay_hours * 3600,)).fetchone()[0]
            last = g0 - 1
        if last is None:
            last = (con.execute("SELECT COALESCE(MAX(gen), 0) FROM runs").fetchone()[0] or 0) - 1
        rows = new_cycles(con, last)                 # includes `last` itself as the predecessor
        last_cycle_ts = con.execute("SELECT MAX(ts) FROM runs").fetchone()[0]
        win = [r for r in new_cycles(con, (con.execute("SELECT COALESCE(MIN(gen),0) FROM runs WHERE ts >= ?",
                                                        (now - 3 * 3600,)).fetchone()[0] or 1) - 1)
               if r[1] >= now - 3 * 3600]
    finally:
        con.close()
    recent_llm = status.setdefault("recent_llm", [])
    prev = None
    cyc_results, n_new = [], 0
    for r in rows:
        if r[0] <= last:
            prev = r
            continue
        led = None
        try:
            c2 = _ro()
            own = c2.execute("SELECT n1 FROM trial_ledger WHERE lane='1d' AND gen=?", (r[0],)).fetchone()
            btw = c2.execute("SELECT COALESCE(SUM(n1),0) FROM trial_ledger WHERE gen>? AND gen<=?",
                             (prev[0] if prev else r[0] - 1, r[0])).fetchone()[0] if prev else None
            c2.close()
            led = (own[0] if own else None, btw)
        except sqlite3.Error:
            led = None
        res = check_cycle(r, prev, recent_llm, led)
        prev = r
        n_new += 1
        append({"type": "cycle", "ts": now, "gen": r[0], "end_kst": kst(r[1]), "dur": r[2],
                "checks": res})
        cyc_results = res
        tr = merge(status, res, now, post_on, f"gen {r[0]}")
        for t in tr:
            append({"type": "change", "ts": now, **t})
        status["last_gen"] = r[0]
    status["recent_llm"] = recent_llm[-10:]
    slots = slot_metric([r for r in rows if r[0] > last]) if rows else {}
    single = closed_single_slots(win, now, since=now - 3 * 3600)
    daily = now - status.get("daily_ts", 0) > 86400
    per = [] if replay_hours else periodic(status, now, last_cycle_ts, daily)
    if daily and not replay_hours:
        status["daily_ts"] = now
    tr = merge(status, per, now, post_on, "periodic")
    for t in tr:
        append({"type": "change", "ts": now, **t})
    checks = status.get("checks", {})
    open_ = {k: v for k, v in checks.items() if v["state"] in (WARN, FAIL)}
    status.update(heartbeat=now, heartbeat_kst=kst(now), open=sorted(open_),
                  n_fail=sum(1 for v in open_.values() if v["state"] == FAIL),
                  n_warn=sum(1 for v in open_.values() if v["state"] == WARN),
                  single_cycle_slots=sorted(set(status.get("single_cycle_slots", [])) | set(single))[-20:])
    append({"type": "run", "ts": now, "new_cycles": n_new, "n_fail": status["n_fail"], "n_warn": status["n_warn"],
            "open": status["open"]})
    if replay_hours:
        return status, cyc_results, slots
    write_json(STATUS, status)
    retention()
    return status, cyc_results, slots


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", action="store_true", help="post transitions to the comms board")
    ap.add_argument("--replay-hours", type=float, default=None, help="dry replay of the last N hours (prints)")
    a = ap.parse_args(argv)
    REPLAY["on"] = bool(a.replay_hours)
    st, _c, slots = run(post_on=a.post and not a.replay_hours, replay_hours=a.replay_hours)
    print(json.dumps({"fail": st.get("n_fail"), "warn": st.get("n_warn"), "open": st.get("open"),
                      "single_cycle_slots": [k for k, v in slots.items() if len(v) == 1],
                      "checks": {k: (v["state"], v["detail"][:90]) for k, v in st.get("checks", {}).items()}},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
