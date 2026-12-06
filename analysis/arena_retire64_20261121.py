"""Retire the arena's non-pair books — 2026-11-21 (사용자 승인 B′).

What and why
    The 4h/1h/1d GP lanes did not produce a single promotion under V1, and the arena
    keeps trading them at negative net while the pair book is the only one that can
    still be settled before 12-15.  This script retires **every** active/candidate
    strategy whose ``family != 'pair_arb'`` and leaves the 17 pair books alone.

Rules (fixed before looking at today's P&L)
    * Selection is by family only: ``family != 'pair_arb' AND status IN ('active','candidate')``.
      No name list, no P&L threshold — the count is asserted (default 64) and the 17 surviving
      pair books must be exactly the set the pre-registered judge uses, so a silent pool change
      cannot slip through.
    * The pre-state of every selected row is written to ``reports/arena_retire64_20261121.json``
      **before** the status change, and the file's sha256 is written next to it.
      ``--restore`` verifies that sha256 and puts back status+note of the rows this script
      retired (``status='retired' AND note=NOTE``) — the params/created_at are immutable here.
    * One ``BEGIN IMMEDIATE`` transaction: the edited pool cannot move between the count
      check and the UPDATE (rowcount must equal the expected count, else ROLLBACK).
    * No service restart: the arena reloads its pool every 60 s and force-closes what left
      (``exit_reason='retired'`` rows in ``trades``).  ``NRestarts`` must stay 0.

  python analysis/arena_retire64_20261121.py                 # dry run (table, no write)
  python analysis/arena_retire64_20261121.py --apply         # backup -> retire -> report
  python analysis/arena_retire64_20261121.py --restore reports/arena_retire64_20261121.json
"""
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time

BASE = os.environ.get("V133_BASE", "/opt/v133_evo")
DB = os.path.join(BASE, "db", "arena.sqlite")
OUT = os.path.join(BASE, "reports", "arena_retire64_20261121.json")
KEEP_FAMILY = "pair_arb"
NOTE = "non-pair retire 2026-11-21: family!=pair_arb (approved B'); 17 pair_arb books kept"
FIELDS = ("name", "family", "params", "scope", "generation", "status", "parent",
          "created_at", "note")
# 사전등록 판정기(analysis/prereg_pair_gate_20261121.py)와 같은 17개 — 남는 집합이 그것과 같아야 한다.
KEEP_NAMES = (
    "cx_pair_arb_l1_x_pair_arb_l1_g17_11",
    "cx_pair_arb_l1_x_pair_arb_l1_g17_8",
    "cx_pair_arb_l1_x_pair_arb_l1_g18_14",
    "cx_pair_arb_l1_x_pair_arb_l1_g18_2",
    "cx_pair_arb_l1_x_pair_arb_l1_g18_5",
    "cx_pair_arb_l1_x_pair_arb_l1_g18_6",
    "pair_arb_l1_burst_burst_g16_19",
    "pair_arb_l1_burst_burst_g16_6",
    "pair_arb_l1_burst_g15_24",
    "pair_arb_l1_burst_g17_18",
    "pair_arb_l1_burst_g17_19",
    "pair_arb_l1_burst_g17_29",
    "pair_arb_l1_g14_3",
    "pair_arb_l1_g14_7",
    "pair_arb_l1_g15",
    "pair_arb_l1_g18_37",
    "pair_arb_l1_g20_8",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_targets(con):
    q = ("SELECT %s FROM strategies WHERE family != ? AND status IN ('active','candidate') "
         "ORDER BY family, name" % ",".join(FIELDS))
    return [dict(zip(FIELDS, r)) for r in con.execute(q, (KEEP_FAMILY,))]


def live_pair_names(con):
    return {r[0] for r in con.execute(
        "SELECT name FROM strategies WHERE family=? AND status IN ('active','candidate')",
        (KEEP_FAMILY,))}


def counts(con):
    out = {}
    for st, fam, n in con.execute(
            "SELECT status, family, COUNT(*) FROM strategies "
            "WHERE status IN ('active','candidate') GROUP BY status, family"):
        out.setdefault(st, {})[fam] = n
    return out


def discard_backup(path):
    """ROLLBACK 뒤에는 백업도 '일어나지 않은 은퇴'의 기록이므로 동결 대상에서 뺀다."""
    for p in (path, path + ".sha256"):
        if os.path.exists(p):
            os.replace(p, p + ".rolledback")


def show(rows):
    for fam in sorted({r["family"] for r in rows}):
        n = sum(1 for r in rows if r["family"] == fam)
        print("  %-16s %d" % (fam, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--restore", default=None)
    ap.add_argument("--expect", type=int, default=64)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    con = sqlite3.connect(DB, timeout=60, isolation_level=None)
    con.row_factory = sqlite3.Row

    if a.restore:
        sha_path = a.restore + ".sha256"
        if not os.path.exists(sha_path):
            print("ABORT: %s missing — refuse to restore without verifying the backup" % sha_path)
            sys.exit(2)
        want = open(sha_path).read().split()[0]
        got = sha256_file(a.restore)
        if want != got:
            print("ABORT: sha256 mismatch for %s (%s != %s)" % (a.restore, got, want))
            sys.exit(2)
        rep = json.load(open(a.restore))
        rows = rep["rows"]
        con.execute("BEGIN IMMEDIATE")
        n = 0
        for r in rows:
            cur = con.execute("UPDATE strategies SET status=?, note=? WHERE name=? "
                              "AND status='retired' AND note=?", (r["status"], r["note"],
                                                                  r["name"], rep["note"]))
            n += cur.rowcount
        if n != len(rows):
            con.execute("ROLLBACK")
            print("ABORT: restored %d of %d rows — rolled back (already restored or status changed?)"
                  % (n, len(rows)))
            sys.exit(2)
        con.execute("INSERT INTO events (ts, kind, who, msg) VALUES (?,?,?,?)",
                    (int(time.time() * 1000), "restore", "system",
                     "arena_retire64: restored %d books from %s" % (n, a.restore)))
        con.execute("COMMIT")
        print("restored", n, "of", len(rows), "books from", a.restore)
        return

    rows = select_targets(con)
    print("== before ==")
    print(json.dumps(counts(con), ensure_ascii=False, sort_keys=True))
    print("targets: %d rows (expected %d)" % (len(rows), a.expect))
    show(rows)
    n_active = sum(1 for r in rows if r["status"] == "active")
    print("  (active %d / candidate %d)" % (n_active, len(rows) - n_active))
    pre_names = {r["name"] for r in rows}
    kept = live_pair_names(con)
    print("kept pair books: %d (expect %d)" % (len(kept), len(KEEP_NAMES)))
    missing = sorted(set(KEEP_NAMES) - kept)
    extra = sorted(kept - set(KEEP_NAMES))
    if missing or extra:
        print("ABORT: pair set differs from the pre-registered 17 — missing %s extra %s"
              % (missing, extra))
        sys.exit(2)

    if len(rows) != a.expect:
        print("ABORT: %d targets != --expect %d — pool changed, re-decide" % (len(rows), a.expect))
        sys.exit(2)
    if any(r["family"] == KEEP_FAMILY for r in rows):
        print("ABORT: selection leaked a pair_arb row")
        sys.exit(2)

    if not a.apply:
        print("dry run: nothing written, statuses unchanged")
        return

    if os.path.exists(a.out):
        print("ABORT: %s already exists — a previous retire/rollback wrote it; move it aside" % a.out)
        sys.exit(2)
    stamp = time.strftime("%Y-%m-%d %H:%M KST", time.localtime())
    con.execute("BEGIN IMMEDIATE")                 # 쓰기 잠금: 확인한 풀이 그대로 바뀌는 것을 막는다
    rows = select_targets(con)                     # 잠금 안에서 다시 읽는다
    if len(rows) != a.expect or {r["name"] for r in rows} != pre_names:
        con.execute("ROLLBACK")
        discard_backup(a.out)
        print("ABORT: target set changed between the check and the write lock — rolled back")
        sys.exit(2)
    rep = {"kind": "arena_retire64_prestate", "ts": int(time.time()), "stamp": stamp,
           "db": DB, "rule": "family != 'pair_arb' AND status IN ('active','candidate')",
           "kept_family": KEEP_FAMILY, "kept_names": sorted(KEEP_NAMES), "note": NOTE,
           "n": len(rows), "counts_before": counts(con), "applied_at": stamp, "rows": rows}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:  # backup BEFORE the status change
        json.dump(rep, f, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    digest = sha256_file(a.out)
    with open(a.out + ".sha256", "w", encoding="utf-8") as f:
        f.write("%s  %s\n" % (digest, os.path.basename(a.out)))
    print("backup ->", a.out, digest)

    n = 0
    for r in rows:
        cur = con.execute("UPDATE strategies SET status='retired', note=? WHERE name=? "
                          "AND status IN ('active','candidate')", (NOTE, r["name"]))
        n += cur.rowcount
    if n != len(rows):
        con.execute("ROLLBACK")
        discard_backup(a.out)
        print("ABORT: UPDATE touched %d of %d rows — rolled back" % (n, len(rows)))
        sys.exit(2)
    kept_after = live_pair_names(con)
    if kept_after != set(KEEP_NAMES):
        con.execute("ROLLBACK")
        discard_backup(a.out)
        print("ABORT: surviving pair set changed inside the transaction — rolled back")
        sys.exit(2)
    con.execute("INSERT INTO events (ts, kind, who, msg) VALUES (?,?,?,?)",
                (int(time.time() * 1000), "retire", "system",
                 "arena_retire64: retired %d non-pair books, kept 17 pair_arb (no restart)" % n))
    con.execute("COMMIT")
    print("== after ==")
    print(json.dumps(counts(con), ensure_ascii=False, sort_keys=True))
    print("retired %d (rowcount), kept %d pair books, applied; the arena reloads within 60 s"
          % (n, len(kept_after)))


if __name__ == "__main__":
    main()
