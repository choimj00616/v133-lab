#!/usr/bin/env python3
"""V133 EVO health check (audit I9 / I12).  Stdlib only.  Paper-trading research box, no orders anywhere.

Checks
  1. freshness of the state JSON files written by collector / arena / feedrec / feeder / l2rec
  2. ActiveState of the always-on units (systemctl show)
  3. failed units matching v133-evo-* (a failed oneshot stays 'failed' until its next success)
  4. round-robin status files (I12): state/mh_lane_rr_skips.json (skipped slots, exit 75) and lane_failures in
     state/mh_lane_rr.json (exit 2, e.g. CELL_BUDGET fail-closed) - V1 and V2 (state/mh_v2/)
  5. new status fields (wave 2): feeder degraded/failing_pairs/clock.skew_ms/dependency.commit_ok/counters.flow_settle_timeout,
     feedrec gaps/down/liq_write_fail/parquet_write_fail, arena feed_stale_batches/unbooked_trades + spill file,
     paper fill_floor_usable, arena_held_symbols.json age.  Counters are judged by their INCREASE since the previous run.
  Keys starting with "warn:" are notices (re-alerted every HC_WARN_REALERT_S, default 6 h); the rest are alerts.
Alerts go through the existing board CLI (src/comms/comms.py post --as <author> --kind alert "<text>"), which the
comms relay forwards to Telegram.  De-duplicated through state/healthcheck_state.json (re-alert every REALERT_S while
the condition persists, one 'recovered' note when it clears).  Always also prints to stdout (-> journald / logs).

Usage
  healthcheck.py                    run all checks, alert on problems
  healthcheck.py --dry-run          run all checks, print what WOULD be alerted, post nothing, write nothing
  healthcheck.py --unit-failed UNIT used by OnFailure=v133-evo-alert@%n.service : alert that UNIT failed
  healthcheck.py --notify "TEXT" [--key K]   post an arbitrary alert (used by ops/verify_hashes.sh); the problem STAYS active (no
                                    automatic "recovered") until `--clear K` is run
  healthcheck.py --clear K          clear an externally notified problem and post one "recovered" note
  Also ingests the agent outbox (comms/agent_outbox/*.json: {"kind": note|plan|question|done, "text": "..."}) and posts "[agent] text".
Env (all optional):  EVO_BASE (/opt/v133_evo)  HC_AUTHOR (claude)  HC_PING_URL (dead-man switch GET on a clean run)
                     HC_REALERT_S (3600)  HC_NO_SYSTEMCTL=1 (skip unit checks; for tests)
Exit code: 0 normally (also when alerts were raised), 2 on internal error.
"""
import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

try:
    import fcntl
except ImportError:   # Windows dev box: no locking (tests only)
    fcntl = None
from datetime import datetime, timezone

BASE = os.environ.get("EVO_BASE", "/opt/v133_evo")
STATE = os.path.join(BASE, "state")
LOGS = os.path.join(BASE, "logs")
AUTHOR = os.environ.get("HC_AUTHOR", "claude")
REALERT_S = int(os.environ.get("HC_REALERT_S", "3600"))
WARN_REALERT_S = int(os.environ.get("HC_WARN_REALERT_S", "21600"))
SKIP_RC = int(os.environ.get("MH_RR_SKIP_RC", "75"))
SKEW_WARN_MS = float(os.environ.get("HC_SKEW_WARN_MS", "1000"))
FLOW_SETTLE_DELTA = int(os.environ.get("HC_FLOW_SETTLE_DELTA", "50"))
HC_STATE = os.path.join(STATE, "healthcheck_state.json")
HC_LOCK = os.path.join(STATE, "healthcheck_state.lock")
OUTBOX = os.path.join(BASE, "comms", "agent_outbox")
OUTBOX_KINDS = ("note", "plan", "question", "done")   # an agent can never post kind=alert/answer/lock

# (label, file, max age seconds).  Writers refresh every 10-60 s; thresholds leave room for GC pauses / restarts.
FRESH = [
    ("collector", "collector_status.json", 120),
    ("arena", "arena_status.json", 300),
    ("feedrec", "feedrec_status.json", 180),
    ("feeder", "v133_feeder_status.json", 300),
    ("l2rec", "l2rec_status.json", 180),
]
ALWAYS_ON = ["collector", "arena", "feedrec", "v133feeder", "l2rec", "dashboard", "comms"]
RR_DIRS = [("V1", STATE), ("V2", os.path.join(STATE, "mh_v2"))]


def now():
    return time.time()


def parse_ts(v):
    """int/float ms or s epoch, or ISO string -> epoch seconds, else None."""
    if isinstance(v, (int, float)):
        return v / 1000.0 if v > 1e11 else float(v)
    if isinstance(v, str):
        try:
            d = datetime.fromisoformat(v.replace("Z", "+00:00"))
            if d.tzinfo is None:
                d = d.replace(tzinfo=timezone.utc)
            return d.timestamp()
        except ValueError:
            return None
    return None


def check_fresh():
    probs = {}
    t = now()
    for label, fn, max_age in FRESH:
        p = os.path.join(STATE, fn)
        if not os.path.exists(p):
            probs["fresh:" + label] = "%s: state file %s missing" % (label, fn)
            continue
        ages = [t - os.path.getmtime(p)]
        try:
            with open(p, encoding="utf-8") as f:
                ts = parse_ts(json.load(f).get("ts"))
            if ts:
                ages.append(t - ts)
        except Exception as e:  # unreadable / half-written: judge by mtime only
            print("warn: cannot parse %s: %r" % (fn, e))
        age = min(ages)   # a live writer refreshes at least one of mtime / embedded ts
        if age > max_age:
            probs["fresh:" + label] = "%s STALLED: %s not updated for %.0f s (limit %d s)" % (label, fn, age, max_age)
    return probs


def sysctl(*args):
    return subprocess.run(["systemctl", *args], capture_output=True, text=True, timeout=20)


def unit_result(unit):
    """-> (ExecMainStatus int|None, Result str).  ExecMainStatus is 0/stale when ExecStartPre/ExecCondition failed, so Result matters."""
    st, res = None, ""
    try:
        out = sysctl("show", "-p", "ExecMainStatus", "-p", "Result", unit).stdout or ""
        for ln in out.splitlines():
            k, _, v = ln.partition("=")
            if k == "ExecMainStatus":
                st = int(v.strip())
            elif k == "Result":
                res = v.strip()
    except Exception:
        pass
    return st, res


def exec_status(unit):
    return unit_result(unit)[0]


def describe_failure(unit):
    st, res = unit_result(unit)
    txt = "Result=%s ExecMainStatus=%s" % (res or "?", st)
    if res in ("exit-code", "exec-condition", "timeout", "start-limit-hit", "protocol", "resources") and (st in (0, None)):
        txt += " (the main process did not run or exited 0: an ExecStartPre / ExecCondition step or the start itself failed - see journalctl -u %s)" % unit
    elif res == "timeout":
        txt += " (TimeoutStartSec hit)"
    return st, txt


def check_units():
    probs = {}
    if os.environ.get("HC_NO_SYSTEMCTL"):
        return probs
    try:
        for u in ALWAYS_ON:
            name = "v133-evo-%s.service" % u
            r = sysctl("show", "-p", "ActiveState", "--value", name)
            st = (r.stdout or "").strip()
            if st not in ("active", "reloading"):
                # 'activating' right after a restart is normal for a short time; 'failed'/'inactive' is not
                if st == "activating":
                    continue
                probs["unit:" + u] = "%s is %s" % (name, st or "unknown")
        r = sysctl("list-units", "--failed", "--plain", "--no-legend", "--no-pager", "v133-evo-*")
        for ln in (r.stdout or "").splitlines():
            parts = ln.split()
            if not parts:
                continue
            rc, why = describe_failure(parts[0])
            if rc == SKIP_RC and "exit-code" in why:   # round-robin slot skipped (lock held): notice only, details come from check_rr()
                probs["warn:skipunit:" + parts[0]] = "%s: last run exited %d = skipped slot (lock held)" % (parts[0], rc)
            else:
                probs["failed:" + parts[0]] = "%s is in FAILED state: %s" % (parts[0], why)
    except Exception as e:
        probs["healthcheck:systemctl"] = "systemctl unavailable: %r" % (e,)
    return probs


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def check_rr(prev):
    """I12 / wave 2: skipped slots (n_skipped increase) and lane failures (recent ts), from the status files."""
    probs, cur = {}, {}
    t = now()
    for tag, d in RR_DIRS:
        sk = read_json(os.path.join(d, "mh_lane_rr_skips.json"))
        if isinstance(sk, dict):
            n = int(sk.get("n_skipped", 0) or 0)
            cur["rr_skips_" + tag] = n
            old = prev.get("rr_skips_" + tag)
            if old is not None and n > old:
                probs["warn:rrskip:" + tag] = "%s round-robin: %d slot(s) skipped (lock held) since last check; last: %s" % (
                    tag, n - old, json.dumps(sk.get("last"))[:160])
        st = read_json(os.path.join(d, "mh_lane_rr.json"))
        for label, lf in ((st or {}).get("lane_failures") or {}).items():
            ts = lf.get("ts") or 0
            if t - ts < 7200:
                hint = lf.get("hint") or ""
                probs["lanefail:%s:%s" % (tag, label)] = "%s lane %s FAILED rc=%s%s %s | %s" % (
                    tag, label, lf.get("rc"), " (CELL_BUDGET fail-closed)" if lf.get("cell_budget") else "", hint,
                    (lf.get("err_tail") or "")[-200:].replace("\n", " "))
    return probs, cur


def _delta(prev, cur, key, val):
    cur[key] = val
    old = prev.get(key)
    return None if old is None else val - old


def check_fields(prev):
    """Wave-2 status fields. Returns (problems, counter snapshot)."""
    probs, cur = {}, {}
    t = now()
    f = read_json(os.path.join(STATE, "v133_feeder_status.json"))
    if isinstance(f, dict):
        if f.get("degraded"):
            probs["warn:feeder:degraded"] = "feeder DEGRADED: %s" % json.dumps(f.get("degraded"), ensure_ascii=False)[:200]
        if f.get("failing_pairs"):
            probs["warn:feeder:pairs"] = "feeder failing_pairs: %s" % json.dumps(f.get("failing_pairs"), ensure_ascii=False)[:200]
        sk = (f.get("clock") or {}).get("skew_ms")
        if isinstance(sk, (int, float)) and abs(sk) > SKEW_WARN_MS:
            probs["warn:feeder:skew"] = "local clock skew vs exchange %.0f ms (limit %.0f)" % (sk, SKEW_WARN_MS)
        dep = f.get("dependency")
        if isinstance(dep, dict) and dep.get("commit_ok") is False:
            probs["feeder:commit"] = "feeder dependency commit mismatch (commit=%s, commit_ok=false): ind_local repo changed?" % dep.get("commit")
        c = (f.get("counters") or {}).get("flow_settle_timeout")
        if isinstance(c, (int, float)):
            d = _delta(prev, cur, "feeder_flow_settle_timeout", c)
            if d is not None and d >= FLOW_SETTLE_DELTA:
                probs["warn:feeder:flowsettle"] = "feeder flow_settle_timeout +%d since last check (flow data late)" % d
    r = read_json(os.path.join(STATE, "feedrec_status.json"))
    if isinstance(r, dict):
        if r.get("down"):
            probs["feedrec:down"] = "feedrec websocket DOWN: %s" % json.dumps(r.get("down"))[:200]
        g = sum(v for v in r["gaps"].values() if isinstance(v, (int, float))) if isinstance(r.get("gaps"), dict) else None
        if g is not None:
            d = _delta(prev, cur, "feedrec_gaps", g)
            if d and d > 0:
                probs["warn:feedrec:gaps"] = "feedrec recorded %d new ws gap(s) (engine/flow/rec_gaps.jsonl)" % d
        for k in ("liq_write_fail", "parquet_write_fail"):
            v = r.get(k)
            if isinstance(v, (int, float)):
                d = _delta(prev, cur, "feedrec_" + k, v)
                if d and d > 0:
                    probs["feedrec:" + k] = "feedrec %s +%d since last check (data NOT being persisted)" % (k, d)
    a = read_json(os.path.join(STATE, "arena_status.json"))
    if isinstance(a, dict):
        v = a.get("feed_stale_batches")
        if isinstance(v, (int, float)):
            d = _delta(prev, cur, "arena_feed_stale", v)
            if d and d > 0:
                probs["warn:arena:feedold"] = "arena dropped %d batch(es) as feed_too_old since last check" % d
        if (a.get("unbooked_trades") or 0) > 0:
            probs["arena:unbooked"] = "arena has %s unbooked trade(s) in memory (ledger write failing?)" % a.get("unbooked_trades")
    sp = os.path.join(STATE, "arena_unbooked.jsonl")
    if os.path.exists(sp) and os.path.getsize(sp) > 0:
        probs["arena:spill"] = "arena spill file %s is non-empty (%d bytes): trades not booked to the ledger - reconcile" % (
            sp, os.path.getsize(sp))
    hp = os.path.join(STATE, "arena_held_symbols.json")
    if os.path.exists(hp):
        age = t - os.path.getmtime(hp)
        if age > 300:
            probs["warn:collector:held"] = "arena_held_symbols.json not refreshed for %.0f s (arena down? collector ignores a stale file)" % age
    for tag, d in RR_DIRS:
        try:
            names = sorted(n for n in os.listdir(d) if n.startswith("mh_paper_status_") and n.endswith(".json"))
        except OSError:
            names = []
        for n in names:
            pth = os.path.join(d, n)
            ps = read_json(pth)
            if isinstance(ps, dict) and ps.get("fill_floor_usable") is False and t - os.path.getmtime(pth) < 86400:
                probs["warn:paper:fill:%s:%s" % (tag, n)] = "%s %s: fill_floor_usable=false (paper uses rank costs, fill floor unavailable)%s" % (
                    tag, n, (" err=" + str(ps.get("fill_floor_error"))[:120]) if ps.get("fill_floor_error") else "")
    return probs, cur


@contextlib.contextmanager
def state_lock():
    """Serialise load->modify->save of healthcheck_state.json between periodic and OnFailure runs."""
    if fcntl is None:
        yield
        return
    try:
        fh = open(HC_LOCK, "a")
    except OSError:
        yield
        return
    try:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh, fcntl.LOCK_UN)
        finally:
            fh.close()


def load_state():
    try:
        with open(HC_STATE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(st):
    tmp = HC_STATE + ".tmp.%d" % os.getpid()
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(st, f)
        os.replace(tmp, HC_STATE)
    except OSError as e:
        print("warn: cannot save state: %r" % (e,))


def post_alert(text, dry):
    return post_alert_kind(text, "alert", dry)


def post_alert_kind(text, kind, dry):
    text = text[:3500]
    print("%s:" % kind.upper(), text)
    if dry:
        return True
    cli = os.path.join(BASE, "src", "comms", "comms.py")
    py = os.path.join(BASE, "venv", "bin", "python")
    if not os.path.exists(py):
        py = sys.executable
    try:
        r = subprocess.run([py, cli, "post", "--as", AUTHOR, "--kind", kind, text],
                           capture_output=True, text=True, timeout=30, cwd=os.path.dirname(cli))
        if r.returncode != 0:
            print("warn: comms post rc=%d %s" % (r.returncode, (r.stderr or r.stdout)[-300:]))
            return False
        return True
    except Exception as e:
        print("warn: comms post failed: %r" % (e,))
        return False


def raise_alerts(probs, dry, label="V133 EVO HEALTH", clear=True, counters=None, external=False):
    with state_lock():
        return _raise_alerts(probs, dry, label, clear, counters, external)


def _raise_alerts(probs, dry, label, clear, counters, external):
    st = load_state()
    t = now()
    active = st.get("active", {})
    out = []
    for k, msg in probs.items():
        last = active.get(k, {}).get("t_alert", 0)
        if t - last >= (WARN_REALERT_S if k.startswith("warn:") else REALERT_S):
            out.append(msg)
            active[k] = {"t_alert": t, "msg": msg}
            if external:
                active[k]["ext"] = True
        else:
            active.setdefault(k, {})["msg"] = msg
    # externally notified problems (--notify) are only cleared by --clear, never by the periodic run
    cleared = [k for k in list(active) if k not in probs and not active[k].get("ext")] if clear else []
    ok = True
    if out:
        ok = post_alert("%s: %d problem(s)\n- %s" % (label, len(out), "\n- ".join(out)), dry)
        if not ok:   # relay down: do not mark as alerted so the next run retries
            for k in probs:
                if k in active:
                    active[k]["t_alert"] = 0
    if cleared:
        post_alert("%s: recovered: %s" % (label, ", ".join(cleared)), dry)
        for k in cleared:
            active.pop(k, None)
    st["active"] = active
    if counters is not None:
        st["counters"] = counters
    st["last_run"] = t
    if not dry:
        save_state(st)
    return ok


def clear_key(key, dry):
    with state_lock():
        st = load_state()
        active = st.get("active", {})
        if key in active:
            active.pop(key)
            st["active"] = active
            if not dry:
                save_state(st)
            post_alert("V133 EVO NOTICE: recovered: %s" % key, dry)
        else:
            print("nothing to clear for", key)


def ingest_outbox(dry):
    """Agent -> board channel: the unprivileged agent cannot write the board; it drops small JSON files in comms/agent_outbox."""
    try:
        names = sorted(n for n in os.listdir(OUTBOX) if n.endswith(".json"))
    except OSError:
        return
    for n in names[:20]:
        p = os.path.join(OUTBOX, n)
        try:
            if os.path.getsize(p) > 8000:
                raise ValueError("file too large")
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            kind, text = d.get("kind"), str(d.get("text", "")).strip()
            if kind not in OUTBOX_KINDS or not text:
                raise ValueError("bad kind/text")
            ok = post_alert_kind("[agent] " + text[:3000], kind, dry)
        except Exception as e:
            print("outbox: rejecting %s: %r" % (n, e))
            ok = True    # unusable file: drop it so it cannot block the queue
        if ok and not dry:
            try:
                os.unlink(p)
            except OSError as e:
                print("outbox: cannot remove %s: %r" % (n, e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--unit-failed")
    ap.add_argument("--notify")
    ap.add_argument("--key", default="notify")
    ap.add_argument("--clear")
    a = ap.parse_args()
    try:
        if a.unit_failed:
            rc, why = (None, "systemctl disabled") if os.environ.get("HC_NO_SYSTEMCTL") else describe_failure(a.unit_failed)
            if rc == SKIP_RC and "exit-code" in why:    # round-robin skipped slot: rate-limited notice, not an alert
                raise_alerts({"warn:skipunit:" + a.unit_failed: "%s skipped its slot (exit %d, lock held)" % (a.unit_failed, rc)},
                             a.dry_run, "V133 EVO NOTICE", clear=False)
            else:
                raise_alerts({"failed:" + a.unit_failed: "%s entered FAILED state: %s" % (a.unit_failed, why)},
                             a.dry_run, "V133 EVO UNIT", clear=False)
            return 0
        if a.notify:
            raise_alerts({a.key: a.notify}, a.dry_run, "V133 EVO NOTICE", clear=False, external=True)
            return 0
        if a.clear:
            clear_key(a.clear, a.dry_run)
            return 0
        probs = {}
        probs.update(check_fresh())
        probs.update(check_units())
        prev = load_state().get("counters", {})
        p2, c2 = check_rr(prev)
        p3, c3 = check_fields(prev)
        probs.update(p2)
        probs.update(p3)
        counters = dict(prev)
        counters.update(c2)
        counters.update(c3)
        print("%s healthcheck: %d problem(s)" % (datetime.now(timezone.utc).isoformat(timespec="seconds"), len(probs)))
        for k, v in probs.items():
            print(" -", k, ":", v)
        raise_alerts(probs, a.dry_run, counters=counters)
        ingest_outbox(a.dry_run)
        ping = os.environ.get("HC_PING_URL")
        if ping and not a.dry_run:   # dead-man switch: an external service alarms when these pings stop
            try:
                urllib.request.urlopen(ping, timeout=10).read()
            except Exception as e:
                print("warn: ping failed: %r" % (e,))
        return 0
    except Exception as e:
        print("healthcheck internal error: %r" % (e,), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
