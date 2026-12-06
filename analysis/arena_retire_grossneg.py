"""Retire the arena books whose **pre-cost** (gross) edge is negative — 2026-11-17 09:00 Opus (e).

Why by name and not by the shrink script: ``analysis/arena_panel_shrink.py --apply`` picks its
targets from its own seat logic, so running it again would re-cut the panel the 21:00 round just
set at 100 seats.  This script only touches the three candidates the 09:00 round agreed on.

Criterion (fixed before looking at today's numbers):
  * ``pair_arb`` and ``v133_ext_src`` are never touched — the pair book is the only one that can
    still be settled before 12-15 and ext_src is the control arm.
  ≫ a named book is retired when its 72 h gross is negative.  The 09:00 pre-registered floor was
    ``72h gross<0 · n>=300``; ``revert_z_d_g8_4`` has only 228 trades in its whole life and is
    retired by the same explicit list, with that exception recorded in the report.

Safety (audit I14, same pattern as arena_retire64_20261121.py):
  * dry run by default; ``--apply`` is required to write anything
  * online sqlite3 backup first, then ``BEGIN IMMEDIATE``; status/family are re-checked inside
    the lock; the UPDATE rowcount must equal the planned count (else ROLLBACK)
  * the restore file (original status AND note of every row) is written and fsynced BEFORE the
    commit with exclusive create — a second run the same day never overwrites it
  * ``--restore`` puts back the ORIGINAL status and note (not a hard-coded 'candidate')

  python analysis/arena_retire_grossneg.py                  # dry run (prints the table)
  python analysis/arena_retire_grossneg.py --apply          # backup -> retire -> restore JSON
  python analysis/arena_retire_grossneg.py --restore reports/arena_retire_grossneg_20261117.json

No service restart: the arena reloads its strategy list every 60 s and flattens what left.
"""
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import config  # noqa: E402  (paths)

DB = os.path.join(config.BASE, "db", "arena.sqlite")
TARGETS = ("disc_feedult_posrang_t20", "swing_mtf_a_g18_17", "revert_z_d_g8_4")
PROTECTED_FAMILIES = ("pair_arb", "v133_ext_src")
WINDOW_H = 72
MIN_TRADES = 300          # pre-registered floor for the family test (see docstring)
TAG = "arena_retire_grossneg"


def default_out():
    return os.path.join(config.BASE, "reports", "arena_retire_grossneg_%s.json" % time.strftime("%Y%m%d"))


# ---------------------------------------------------------------- safety helpers (I14)
# Same pattern as analysis/arena_retire64_20261121.py: dry run by default, online backup before
# any write, BEGIN IMMEDIATE, re-check inside the lock, rowcount assertions, restore file written
# BEFORE the commit (exclusive create: a second run never overwrites it), restore = ORIGINAL values.
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def online_backup(db, tag):
    """WAL 모드 DB 는 파일 복사로 부족하다 — sqlite3 online backup + integrity_check."""
    bak = "%s.bak_%s_%s_%d" % (db, tag, time.strftime("%Y%m%d_%H%M%S"), os.getpid())
    src = sqlite3.connect(db, timeout=60)
    dst = sqlite3.connect(bak)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    chk = sqlite3.connect(bak)
    try:
        ok = chk.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        chk.close()
    if ok != "ok":
        raise SystemExit("ABORT: backup %s failed integrity_check (%s)" % (bak, ok))
    print("backup ->", bak)
    return bak


def write_restore_file(path, rep):
    """Exclusive create + fsync + sha256 sidecar. Refuses to overwrite a previous restore file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        f = open(path, "x", encoding="utf-8")
    except FileExistsError:
        raise SystemExit("ABORT: %s already exists — an earlier run wrote it; move it aside "
                         "(never overwritten)" % path)
    with f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
        f.flush()
        os.fsync(f.fileno())
    digest = sha256_file(path)
    with open(path + ".sha256", "w", encoding="utf-8") as f:
        f.write("%s  %s\n" % (digest, os.path.basename(path)))
    return digest


def discard_restore_file(path):
    """ROLLBACK 뒤에는 복원 파일도 '일어나지 않은 변경'의 기록이므로 옆으로 치운다."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for p in (path, path + ".sha256"):
        if os.path.exists(p):
            os.replace(p, "%s.rolledback_%s" % (p, stamp))


def load_verified(path):
    sha_path = path + ".sha256"
    if not os.path.exists(sha_path):
        raise SystemExit("ABORT: %s missing — refuse to restore without verifying the file" % sha_path)
    want = open(sha_path).read().split()[0]
    got = sha256_file(path)
    if want != got:
        raise SystemExit("ABORT: sha256 mismatch for %s (%s != %s)" % (path, got, want))
    return json.load(open(path, encoding="utf-8"))


def restore_strategies(db, path, tag):
    """Put back the ORIGINAL status and note of every row the report retired."""
    rep = load_verified(path)
    prev = rep.get("prev")
    if not prev:
        raise SystemExit("ABORT: %s has no 'prev' (original status/note) — a legacy report cannot be "
                         "restored faithfully; restore from the online backup instead" % path)
    online_backup(db, tag + "_restore")
    con = sqlite3.connect(db, timeout=60, isolation_level=None)
    con.execute("BEGIN IMMEDIATE")
    try:
        n = 0
        for p in prev:
            if p.get("new_note") is not None:
                cur = con.execute("UPDATE strategies SET status=?, note=? WHERE name=? "
                                  "AND status='retired' AND note=?",
                                  (p["status"], p["note"], p["name"], p["new_note"]))
            else:
                cur = con.execute("UPDATE strategies SET status=?, note=? WHERE name=? "
                                  "AND status='retired'", (p["status"], p["note"], p["name"]))
            n += cur.rowcount
        if n != len(prev):
            raise RuntimeError("restored %d of %d rows (already restored or status changed?)"
                               % (n, len(prev)))
        con.execute("INSERT INTO events (ts, kind, who, msg) VALUES (?,?,?,?)",
                    (int(time.time() * 1000), "restore", "system",
                     "%s: restored %d books from %s" % (tag, n, os.path.basename(path))))
        con.execute("COMMIT")
    except Exception as e:  # noqa: BLE001
        con.execute("ROLLBACK")
        raise SystemExit("ABORT: %s — rolled back" % e)
    finally:
        con.close()
    print("restored", n, "of", len(prev), "books (original status+note) from", path)



def stats(con, name, since_ms=None):
    q = ("SELECT COUNT(*), AVG(gross_bps), AVG(net_bps), MIN(ts_close), MAX(ts_close) "
         "FROM trades WHERE strategy=?")
    args = [name]
    if since_ms is not None:
        q += " AND ts_close > ?"
        args.append(since_ms)
    n, g, net, t0, t1 = con.execute(q, args).fetchone()
    return {"trades": int(n or 0), "gross_bps": None if g is None else round(float(g), 2),
            "net_bps": None if net is None else round(float(net), 2),
            "from": None if t0 is None else time.strftime("%Y-%m-%d %H:%M", time.gmtime(t0 / 1000)),
            "to": None if t1 is None else time.strftime("%Y-%m-%d %H:%M", time.gmtime(t1 / 1000))}


def plan(con, names):
    """Read-only selection: returns the report skeleton (``retired`` = names to retire)."""
    since = int((time.time() - WINDOW_H * 3600) * 1000)
    report = {"ts": int(time.time()),
              "reason": "gross<0 retire (2026-11-17 09:00 Opus item e) — measured panel 100 seats kept",
              "criteria": {"window_h": WINDOW_H, "min_trades": MIN_TRADES,
                           "protected_families": list(PROTECTED_FAMILIES),
                           "exception": "revert_z_d_g8_4 has <300 trades; retired by the explicit "
                                        "09:00 list, not by the trade floor"},
              "retired": [], "prev": [], "stats": {}, "warnings": []}
    for name in names:
        row = con.execute("SELECT name, family, status, note FROM strategies WHERE name=?",
                          (name,)).fetchone()
        if row is None:
            report["warnings"].append("%s: not in the ledger, skipped" % name)
            continue
        _n, family, status, note = row
        if family in PROTECTED_FAMILIES:
            report["warnings"].append("%s: family %s is protected, skipped" % (name, family))
            continue
        if status not in ("active", "candidate"):
            report["warnings"].append("%s: status %s, not live, skipped" % (name, status))
            continue
        s72 = stats(con, name, since)
        allx = stats(con, name)
        report["stats"][name] = {"window": s72, "lifetime": allx, "family": family}
        if not s72["trades"] or s72["gross_bps"] is None or s72["gross_bps"] >= 0:
            report["warnings"].append("%s: 72h gross %s is not negative, skipped — re-decide it"
                                      % (name, s72["gross_bps"]))
            continue
        if s72["trades"] < MIN_TRADES:
            report["warnings"].append("%s: 72h n=%d < %d (explicit-list exception)"
                                      % (name, s72["trades"], MIN_TRADES))
        report["retired"].append(name)
        print("%-26s %-14s n=%-4d gross %+6.2f net %+6.2f (lifetime n=%d gross %s)"
              % (name, family, s72["trades"], s72["gross_bps"], s72["net_bps"],
                 allx["trades"], allx["gross_bps"]))
    for w in report["warnings"]:
        print("WARN", w)
    return report


def apply_retire(report, out_path):
    stamp = time.strftime("%Y-%m-%d %H:%M")
    online_backup(DB, "grossneg")
    con = sqlite3.connect(DB, timeout=60, isolation_level=None)
    wrote = False
    n = 0
    try:
        con.execute("BEGIN IMMEDIATE")      # 쓰기 잠금: 아래 재확인이 커밋까지 유지된다
        prev = []
        for name in report["retired"]:      # 잠금 안에서 상태·소속 군을 다시 읽는다
            row = con.execute("SELECT family, status, note FROM strategies WHERE name=?",
                              (name,)).fetchone()
            if row is None or row[0] in PROTECTED_FAMILIES or row[1] not in ("active", "candidate"):
                raise RuntimeError("%s changed between plan and lock (%s) — re-decide" % (name, row))
            s = report["stats"][name]["window"]
            new_note = ("gross<0 retire %s: %dh gross %+.2f / net %+.2f over %d trades (Opus 09:00 e)"
                        % (stamp, WINDOW_H, s["gross_bps"], s["net_bps"], s["trades"]))
            prev.append({"name": name, "family": row[0], "status": row[1], "note": row[2],
                         "new_note": new_note})
        report["prev"] = prev
        report["applied"] = True
        report["applied_at"] = stamp
        write_restore_file(out_path, report)   # 커밋 전에 원본 상태를 디스크에 남긴다
        wrote = True
        for p in prev:
            cur = con.execute("UPDATE strategies SET status='retired', note=? WHERE name=? "
                              "AND status IN ('active','candidate')", (p["new_note"], p["name"]))
            n += cur.rowcount
        if n != len(prev):
            raise RuntimeError("UPDATE touched %d of %d rows" % (n, len(prev)))
        con.execute("INSERT INTO events (ts, kind, who, msg) VALUES (?,?,?,?)",
                    (int(time.time() * 1000), "retire", "system",
                     "arena_retire_grossneg: retired %d gross-negative books (%s); pair_arb and "
                     "v133_ext_src untouched; no restart" % (n, ", ".join(report["retired"]))))
        con.execute("COMMIT")
    except BaseException as e:  # noqa: BLE001
        try:
            con.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        if wrote:
            discard_restore_file(out_path)
        raise SystemExit("ABORT: %s — rolled back, nothing changed" % (e,))
    finally:
        con.close()
    print("applied %d (rowcount); restore ->" % n, out_path)
    print("arena reloads within 60 s (no restart)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--restore", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--names", default=",".join(TARGETS))
    a = ap.parse_args(argv)
    out_path = a.out or default_out()

    if a.restore:
        restore_strategies(DB, a.restore, TAG)
        return

    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True, timeout=60)   # 계획 단계는 쓰기 불가
    try:
        report = plan(con, [x.strip() for x in a.names.split(",") if x.strip()])
    finally:
        con.close()
    if not report["retired"]:
        print("nothing to retire")
        return
    if not a.apply:
        print("dry run: statuses unchanged, no restore file written (use --apply)")
        return
    apply_retire(report, out_path)


if __name__ == "__main__":
    main()
