"""Single 30-minute round-robin runner for the five lanes (paper only).

Systemd fires this every 30 min (:10, :40 — off the :07 paper and :50 null-benchmark slots).
The slot then stays busy: lane cycles run back to back, each in its own subprocess so
``MH_TF`` is read fresh at import and no global state leaks between lanes, until the slot
budget is used up.  The lane order is a weighted wheel (4h 14, 1h 14, 15m 10, 1d 5, 5m 5
of 48 daily slots), so the daily allocation is the design's even when a cycle ends early.

State: state/mh_lane_rr.json  {"pos", "cycles", "per_lane", "slot", "last"}
Log:   logs/mh_rr.log (via the unit's stdout)
"""
import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time

try:
    import fcntl
except ImportError:                 # Windows dev box: the module must still import (tests)
    fcntl = None

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import mhconfig as C  # noqa: E402

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(C.STATE_DIR, "mh_lane_rr.json")
SKIPS = os.path.join(C.STATE_DIR, "mh_lane_rr_skips.json")   # I12: skipped slots (own file)
LOCK = os.path.join(C.STATE_DIR, "mh_lane_rr.lock")
ORDER = ("4h", "1h", "1d")        # GP 사이클을 돌리는 레인 (15m/5m 는 오버레이)
MIN_CYCLE_S = 700                 # a shorter cycle pays fixed costs it cannot amortise
MIN_OVERLAY_S = 600                 # 오버레이 최대 360s + 여유 (슬롯 넘김 방지)
# G14: the report runs inside the slot.  Reserve, its cap, and the shortest useful report run.
REPORT_RESERVE_S = 180
REPORT_MAX_S = 300
REPORT_MIN_S = 60
KILL_GRACE_S = 60                 # a cycle's own --time cut + DB writes before the hard kill
# I12: exit code of a skipped slot (EX_TEMPFAIL): the unit shows "failed" instead of a silent 0
SKIP_RC = int(os.environ.get("MH_RR_SKIP_RC", "75"))
# WP-E wave 2: a lane cycle that failed (e.g. panel.build failing closed on CELL_BUDGET) is a
# visible lane failure: recorded in STATE["lane_failures"] and the slot exits with this code
FAIL_RC = int(os.environ.get("MH_RR_FAIL_RC", "2"))
_LAST_ERR = {}
log = logging.getLogger("mh.rr")


def wheel():
    """Weighted, interleaved wheel of GP lanes and execution overlays.

    2026-11-16 21:00 Opus 합의안 ②: 15m/5m 는 GP 레인에서 빼고 **오버레이 job**으로 돌린다.
    같은 rung(4h~3d)의 5m/15m GP 는 새 정보 없이 시행 수만 늘렸다.  회수한 슬롯은 4h·1h·1d 로.
    """
    w = {}
    for lane in ORDER:
        n = int(C.LANES[lane]["weight"])
        if n > 0:
            w[("lane", lane)] = n
    for name, d in getattr(C, "OVERLAYS", {}).items():
        n = int(d.get("weight", 0))
        if n > 0:
            w[("ovl", name)] = n
    total = sum(w.values())
    keys = list(w)
    acc = {k: 0 for k in keys}
    out = []
    for _ in range(total):
        for k in keys:
            acc[k] += w[k]
        k = max(keys, key=lambda x: (acc[x], -keys.index(x)))
        acc[k] -= total
        out.append(k)
    return out


def load_state():
    try:
        with open(STATE) as f:
            st = json.load(f)
        st.setdefault("pos", 0)
        st.setdefault("cycles", 0)
        st.setdefault("per_lane", {})
        return st
    except Exception:  # noqa: BLE001
        return {"pos": 0, "cycles": 0, "per_lane": {}, "last": None}


def save_state(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    tmp = STATE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, STATE)


def run_cycle(lane, seconds, hard_s=None):
    """One lane cycle in a subprocess.  ``hard_s`` caps the kill timeout so a cycle can never run
    past the slot end (G14); default keeps the old ``seconds + 120``."""
    env = dict(os.environ, MH_TF=lane, PYTHONUNBUFFERED="1")
    t0 = time.time()
    cmd = [sys.executable, "-W", "ignore", "-m", "mh.evolve", "--time", str(int(seconds)), "--no-report"]
    p = subprocess.Popen(cmd, cwd=SRC, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, start_new_session=True)
    timed_out = False
    kill_at = int(seconds) + 120 if hard_s is None else min(int(seconds) + 120, int(hard_s))
    try:
        out, err = p.communicate(timeout=max(30, kill_at))
    except subprocess.TimeoutExpired:
        timed_out = True
        try:                              # kill the whole process group (workers included)
            os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            p.communicate(timeout=30)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        out, err = "", "timeout"
    dt = round(time.time() - t0, 1)
    rc = 124 if timed_out else p.returncode
    tail = (out or "").strip().splitlines()[-1:] if out else []
    log.info("lane %s rc=%d %.1fs %s", lane, rc, dt, tail[0][:300] if tail else "")
    if rc != 0:
        log.error("lane %s failed: %s", lane, (err or "")[-1500:])
        _LAST_ERR[lane] = (err or "")[-1500:]
    return rc, dt


def run_overlay(name):
    """GPU 없는 짧은 job: 4h 북의 실행 타이밍 오버레이 (탐색·승격 없음)."""
    d = C.OVERLAYS[name]
    env = dict(os.environ, MH_TF="4h", PYTHONUNBUFFERED="1")
    t0 = time.time()
    cmd = [sys.executable, "-W", "ignore", "-m", "mh.overlay", "--lane", d["lane"],
           "--time", str(max(60, int(d.get("time_s", 240))))]
    try:
        r = subprocess.run(cmd, cwd=SRC, env=env, capture_output=True, text=True,
                           timeout=max(120, int(d.get("time_s", 240)) + 120))
        rc, tail = r.returncode, (r.stdout or "").strip().splitlines()[-1:]
        if rc != 0:
            log.error("overlay %s failed: %s", name, (r.stderr or "")[-800:])
    except subprocess.TimeoutExpired:
        rc, tail = 124, ["timeout"]
    dt = round(time.time() - t0, 1)
    log.info("overlay %s rc=%d %.1fs %s", name, rc, dt, tail[0][:300] if tail else "")
    return rc, dt


def _try_lock(lockf):
    """Exclusive non-blocking lock of the slot (one runner at a time, ever)."""
    if fcntl is None:                       # dev box without fcntl (Windows): no cross-process lock
        return True
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def record_skip(reason, now=None):
    """I12: a skipped slot is recorded in its own file (the lock holder rewrites STATE from memory,
    so writing there would be lost) and counted; ``main`` then exits with ``SKIP_RC``."""
    now = int(time.time() if now is None else now)
    try:
        with open(SKIPS) as f:
            st = json.load(f)
    except Exception:  # noqa: BLE001
        st = {"n_skipped": 0, "recent": []}
    st["n_skipped"] = int(st.get("n_skipped", 0)) + 1
    st["last"] = {"ts": now, "reason": reason}
    st["recent"] = (list(st.get("recent", [])) + [{"ts": now, "reason": reason}])[-50:]
    os.makedirs(os.path.dirname(SKIPS), exist_ok=True)
    tmp = SKIPS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, SKIPS)
    return st


def run_report(timeout_s):
    env = dict(os.environ, MH_TF="4h")
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "mh.report"], cwd=SRC, env=env,
                       capture_output=True, text=True, timeout=max(1, int(timeout_s)))
    return r.returncode


def run_slot(slot_s, max_cycles=0, clock=time.time, runner=None, overlay_runner=None,
             report_runner=None, st=None, save=True):
    """One slot: lane cycles / overlays back to back, then the report — **all inside the slot**.

    G14: the old loop gave the last cycle up to ``remain - 45`` seconds and a 120 s kill margin,
    then ran the report for up to 300 s *after* that, so a slot could run ~7 min into the next
    one and the next timer firing found the lock taken (I12).  Now:
      * every cycle leaves ``REPORT_RESERVE_S`` for the report, and its hard kill
        (``run_cycle(..., hard_s)``) never passes the slot end;
      * the report gets ``min(REPORT_MAX_S, slot end - now - 5)`` and is skipped (recorded as
        ``report_pending``) when less than ``REPORT_MIN_S`` remains; a pending report runs first
        in the next slot.
    Returns the slot summary dict (also stored under ``st["slot"]``)."""
    runner = runner or run_cycle
    overlay_runner = overlay_runner or run_overlay
    report_runner = report_runner or run_report
    t0 = clock()
    end = t0 + slot_s
    wheel_ = wheel()
    st = load_state() if st is None else st
    log.info("slot %.0fs start: pos=%d next=%s weights=%s", slot_s, st["pos"] % len(wheel_),
             wheel_[st["pos"] % len(wheel_)],
             {f"{k[0]}:{k[1]}": int(C.LANES[k[1]]["weight"] if k[0] == "lane"
                                   else C.OVERLAYS[k[1]]["weight"]) for k in set(wheel_)})
    summary = {"started": int(t0), "cycles": 0, "report": None}
    if st.get("report_pending"):
        left = end - clock() - 5
        if left >= REPORT_MIN_S:
            try:
                summary["report_carried"] = report_runner(min(REPORT_MAX_S, left))
                st["report_pending"] = False
            except Exception as e:  # noqa: BLE001
                log.warning("carried report failed: %s", e)
    fails, n = 0, 0
    while True:
        remain = end - clock()
        if max_cycles and n >= max_cycles:
            break
        item = wheel_[st["pos"] % len(wheel_)]
        kind, nm = item
        if kind == "ovl":
            need = max(MIN_OVERLAY_S, int(C.OVERLAYS[nm].get("time_s", 240)) + 150) + REPORT_RESERVE_S
            if remain < need:
                break
            rc, dt = overlay_runner(nm)
            label = nm
        else:
            cap = int(min(C.LANES[nm]["time_s"], remain - 45 - REPORT_RESERVE_S - KILL_GRACE_S))
            if cap < MIN_CYCLE_S:
                break
            hard = max(30, int(end - clock() - REPORT_RESERVE_S - 5))
            rc, dt = runner(nm, cap, hard)
            label = nm
        st["pos"] = (st["pos"] + 1) % len(wheel_)
        st["cycles"] = st.get("cycles", 0) + 1
        st["per_lane"][label] = st["per_lane"].get(label, 0) + 1
        st["last"] = {"lane": label, "rc": rc, "seconds": dt, "ts": int(clock())}
        n += 1
        st["slot"] = {"started": int(t0), "cycles": n}
        if save:
            save_state(st)
        if rc != 0:
            err = _LAST_ERR.pop(label, "")
            st.setdefault("lane_failures", {})[label] = {
                "ts": int(clock()), "rc": rc, "err_tail": err[-600:],
                "cell_budget": ("CELL_BUDGET" in err),
                "hint": ("raise MH_CELL_BUDGET (env of the rr unit) to the value the error names"
                         if "CELL_BUDGET" in err else None)}
            summary.setdefault("failed", []).append(label)
        fails = fails + 1 if rc != 0 else 0
        if fails >= 2:
            log.error("two consecutive cycle failures: stopping the slot")
            break
    summary["cycles"] = n
    if n:
        # one report per slot (the 4 h lane's report is the archive summary the board reads)
        left = end - clock() - 5
        if left >= REPORT_MIN_S:
            try:
                summary["report"] = report_runner(min(REPORT_MAX_S, left))
                st["report_pending"] = False
            except Exception as e:  # noqa: BLE001
                log.warning("report failed: %s", e)
                summary["report"] = "error"
        else:
            st["report_pending"] = True
            summary["report"] = "pending"
            log.warning("report deferred to the next slot (%.0fs left)", left)
    summary["ended"] = int(clock())
    summary["overrun_s"] = max(0, int(summary["ended"] - end))
    st["slot"] = dict(st.get("slot") or {}, **summary)
    if save:
        save_state(st)
    log.info("slot done: %d cycles in %.0fs (%.1f%% busy, overrun %ds)", n, clock() - t0,
             100.0 * (clock() - t0) / max(1.0, slot_s), summary["overrun_s"])
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", type=int, default=int(os.environ.get("MH_SLOT_S", "1680")))
    ap.add_argument("--max-cycles", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    lockf = open(LOCK, "w")
    if not _try_lock(lockf):
        st = record_skip("lock held by another slot")
        log.error("another round-robin slot still holds %s: slot SKIPPED (%d skipped so far, %s); "
                  "exit %d", LOCK, st["n_skipped"], SKIPS, SKIP_RC)
        return SKIP_RC
    out = run_slot(a.slot, a.max_cycles)
    if out.get("failed"):
        log.error("lane failures in this slot: %s (see %s lane_failures); exit %d",
                  out["failed"], STATE, FAIL_RC)
        return FAIL_RC
    return 0


if __name__ == "__main__":
    sys.exit(main())
