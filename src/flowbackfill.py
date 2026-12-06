#!/usr/bin/env python3
"""Backfill the official Bybit trade archive into the g3 flow cache.

``feedrec.py`` records *today* from the public WebSocket; this job downloads the
finished UTC days from ``public.bybit.com/trading`` and aggregates them into the
same three per-day parquet files ``g3lib_flow`` reads (per-minute taker flow,
>=50k USDT same-side order clusters, 5m x price volume table).  It also replaces
a day that the live recorder wrote, because the archive is the authoritative
record (recorder restarts can lose seconds).

Only public HTTP downloads, no key, no account.  Run it hourly or after a
restart; ``--days 2`` is enough for bubble (recent clusters) and vp (200-bar
value area), ``--days 10`` for deep history.
"""
import argparse
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import g3_adapter

BASE_DIR = os.environ.get("EVO_BASE", "/opt/v133_evo")
STATUS = os.path.join(BASE_DIR, "state", "flowbackfill_status.json")
# E18: feedrec keeps a recorder day until the archive has it; days the archive
# published late (after they fell out of --days) are picked up from this window
CATCHUP_DAYS = 10


def recorder_days(now, window_days, flow_ws_dir=None):
    """{SYMBOL: {"YYYY-MM-DD", ...}} of live-recorder minute files within the window."""
    import glob
    import re
    if window_days <= 0:
        return {}
    d = flow_ws_dir or g3_adapter.FLOW_WS_DIR
    lo = time.strftime("%Y%m%d", time.gmtime(now - window_days * 86400))
    today = time.strftime("%Y%m%d", time.gmtime(now))
    out = {}
    for f in glob.glob(os.path.join(d, "floww_m_*_*.parquet")):
        m = re.match(r"floww_m_(.+)_(\d{8})\.parquet$", os.path.basename(f))
        if not m or not (lo <= m.group(2) < today):
            continue
        ymd = m.group(2)
        out.setdefault(m.group(1), set()).add("%s-%s-%s" % (ymd[:4], ymd[4:6], ymd[6:]))
    return out


def plan_days(avail, n_days, rec_days, have_day, force=False):
    """Archive days to process: the newest ``n_days`` plus recorder-only days still in ``avail``."""
    want = list(avail[-max(1, n_days):])
    av = set(avail)
    for d in sorted(rec_days):
        if d in av and d not in want:
            want.append(d)
    return sorted(d for d in set(want) if force or not have_day(d))


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"), default=float)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--max-symbols", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="reprocess days already cached")
    ap.add_argument("--time-budget", type=float, default=0, help="stop after N seconds (0 = no limit)")
    ap.add_argument("--catchup-days", type=int, default=CATCHUP_DAYS,
                    help="also fetch any archive day of this window that only the live recorder has "
                         "(0 = off); covers archive outages longer than --days")
    a = ap.parse_args()

    try:
        g3_adapter.install(None)
        from ind_local import g3lib_flow as F
        from ind_local import _common as C
    except ImportError as exc:
        raise SystemExit("flowbackfill: V133 checkout (server/ind_local) not importable from %s: %r"
                         % (os.environ.get("V133_REPO_SERVER", "/opt/v133/v133_repo/server"), exc))
    missing = [n for n in ("list_archive_days", "have_day", "process_day") if not callable(getattr(F, n, None))]
    if missing or not callable(getattr(C, "to_base", None)):
        raise SystemExit("flowbackfill: V133 g3lib_flow lacks %s (checkout changed?)" % (missing or ["to_base"]))

    if a.symbols:
        syms = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    else:
        p = os.path.join(BASE_DIR, "state", "universe.json")
        with open(p, encoding="utf-8") as f:
            syms = json.load(f).get("symbols") or []
        # symbols that left the universe but still have un-archived recorder days
        for s in sorted(recorder_days(time.time(), a.catchup_days)):
            if s not in syms:
                syms.append(s)
    syms = [s for s in syms if s.endswith("USDT")]
    if a.max_symbols:
        syms = syms[:a.max_symbols]
    rec_days = recorder_days(time.time(), a.catchup_days)

    t0 = time.time()
    out = {"ts": int(time.time() * 1000), "symbols": len(syms), "days": a.days,
           "force": a.force, "done": {}, "failed": {}, "trades": 0, "flow_dir": F.FLOW_DIR}
    write_json_atomic(STATUS, dict(out, state="running"))

    def work(sym):
        base = C.to_base(sym)
        try:
            avail = F.list_archive_days(base)
        except Exception as exc:                                       # noqa: BLE001
            return sym, "list failed: %r" % exc, 0
        todo = plan_days(avail, a.days, rec_days.get(sym, ()), lambda d: F.have_day(base, d), a.force)
        n = 0
        for d in reversed(todo):
            if a.time_budget and time.time() - t0 > a.time_budget:
                return sym, "time budget", n
            try:
                t1 = time.time()
                k = F.process_day(base, d)
                n += 1
                print("%-14s %s %8d trades %5.1fs" % (sym, d, k, time.time() - t1), flush=True)
            except Exception as exc:                                    # noqa: BLE001
                print("%-14s %s FAILED %r" % (sym, d, exc), flush=True)
                traceback.print_exc()
                return sym, "%s: %r" % (d, exc), n
        return sym, None, n

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for sym, err, n in ex.map(work, syms):
            if err:
                out["failed"][sym] = err
            elif n:
                out["done"][sym] = n
            out["trades"] += n
            write_json_atomic(STATUS, dict(out, state="running", elapsed_s=round(time.time() - t0, 1)))

    out["elapsed_s"] = round(time.time() - t0, 1)
    out["state"] = "ok" if not out["failed"] else "partial"
    write_json_atomic(STATUS, out)
    print("done: %d symbols, %d days processed, %d failed, %.0fs"
          % (len(out["done"]), out["trades"], len(out["failed"]), out["elapsed_s"]), flush=True)


if __name__ == "__main__":
    main()
