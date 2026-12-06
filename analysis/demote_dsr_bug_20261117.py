"""Demote the two gen 42 (2026-11-17 04:57) 1 h promotions to ``demoted_dsr_bug``.

Why: ``evolve.py`` accumulated ``sum_sr``/``sum_sr2`` over the stage-1 population (n1) but
``db.trial_stats`` divided them by ``SUM(n2)``.  On the 1 h lane that made the variance
negative (mu = 1,629.284/19,359, s2 = 302.447), so ``trial_stats`` returned None, ``validate.gate``
failed closed and the gate was dead for every lane after gen 43 (gate_log 229-254).  gen 42
promoted on a decayed variance (3.105e-05), so its two promotions have no evidence behind them:
with the corrected dispersion (1 h var 7.93e-03) and N = 227,928 their DSR is 0.000000, and
their locked holdout is 121 days at t 0.19 / 0.27.

The status change is a *bookkeeping* correction of a broken trial count, not a re-tuning: the
DSR threshold (0.95) and every other gate condition stay as they are, ``gate_log`` records the
act as ``stage='manual'`` (``dsr_v2`` left NULL - the stored 1.0 is the broken number and is kept
in ``detail``), and ``paper`` stays 1 so the forward record keeps running (evolve.py keeps
``demoted_dsr_bug`` in the shadow-paper set, so the two books can still be re-judged).

Safety (audit I14, same pattern as arena_retire64_20261121.py): dry run by default; ``--apply``
takes an online sqlite3 backup, opens ``BEGIN IMMEDIATE``, re-checks ``status='promoted'`` inside
the lock, asserts the UPDATE rowcount per key, and writes the restore file (ORIGINAL status, paper,
paper_since of every key) BEFORE the commit with exclusive create - a second run the same day never
overwrites it.  ``--restore`` puts the original status/paper back and logs a gate_log row (the
original demotion row stays: the ledger is append-only).  genomes has no note column, so the
"original note" of this ledger is the gate_log trail.

  python analysis/demote_dsr_bug_20261117.py            # dry run
  python analysis/demote_dsr_bug_20261117.py --apply    # online backup + status + gate_log
  python analysis/demote_dsr_bug_20261117.py --restore reports/demote_dsr_bug_20261117.json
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
from mh import mhconfig as C  # noqa: E402  (holdout start, same rule version)

DB = os.path.join(config.BASE, "db", "mh.sqlite")
KEYS = ("6fca351a1aeb2fbc", "5ffee1b317943d9f")
LANE = "1h"
REASON = ("gen42 promoted on a broken trial count (db.trial_stats divided the stage-1 ledger "
          "sums by SUM(n2) -> var_sr negative/decayed to 3.1e-05): with the corrected "
          "dispersion and N 227,928 the DSR is 0.000000; holdout SR 0.330/0.463 = 121 d "
          "t 0.19/0.27")


def default_out():
    return os.path.join(config.BASE, "reports", "demote_dsr_bug_%s.json" % time.strftime("%Y%m%d"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def online_backup(db, tag):
    """WAL 모드 DB 는 파일 복사로 부족하다 - sqlite3 online backup + integrity_check."""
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
        raise SystemExit("ABORT: %s already exists - an earlier run wrote it; move it aside "
                         "(never overwritten)" % path)
    with f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=str)
        f.flush()
        os.fsync(f.fileno())
    with open(path + ".sha256", "w", encoding="utf-8") as f:
        f.write("%s  %s\n" % (sha256_file(path), os.path.basename(path)))


def discard_restore_file(path):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for p in (path, path + ".sha256"):
        if os.path.exists(p):
            os.replace(p, "%s.rolledback_%s" % (p, stamp))


def load_verified(path):
    sha_path = path + ".sha256"
    if not os.path.exists(sha_path):
        raise SystemExit("ABORT: %s missing - refuse to restore without verifying the file" % sha_path)
    if open(sha_path).read().split()[0] != sha256_file(path):
        raise SystemExit("ABORT: sha256 mismatch for %s" % path)
    return json.load(open(path, encoding="utf-8"))


def gate_row(con, r, ts):
    con.execute(
        "INSERT INTO gate_log (key, ts, stage, verdict, v1_pass, v2_pass, n_trials_v2, dsr_v2, "
        "null_p, ho_sr, ho_ret, pos_folds, btc_corr, prev_status, new_status, "
        "holdout_start_ms, detail) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (r["key"], ts, "manual", "demoted_dsr_bug", None, 0, None, None, None, r["ho_sr"],
         None, None, None, "promoted", "demoted_dsr_bug", C.HOLDOUT_START_MS,
         json.dumps({"reason": REASON, "rule": "v2_nall_var2",
                     "by": "pickle 2026-11-17 fix batch (d->a->b->c->e)", "lane": LANE,
                     "stored_dsr_broken": r["dsr"], "corrected_dsr": 0.0,
                     "paper_kept": True, "shadow_tracking": "evolve.py top: status IN "
                     "('promoted','demoted_dsr_bug')"}, sort_keys=True)))


def select_todo(con):
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT key, lane, island, kind, status, paper, paper_since, dsr, ho_sr, sr_bar, fitness "
        "FROM genomes WHERE key IN (%s)" % ",".join("?" * len(KEYS)), KEYS)]
    return rows, [r for r in rows if r["status"] == "promoted" and r["lane"] == LANE]


def apply_demote(db, out_path, planned):
    online_backup(db, "demote")
    con = sqlite3.connect(db, timeout=60, isolation_level=None)
    wrote = False
    n = 0
    try:
        con.execute("BEGIN IMMEDIATE")
        _rows, todo = select_todo(con)                 # 잠금 안에서 상태를 다시 확인
        if {r["key"] for r in todo} != planned:
            raise RuntimeError("promoted set changed between the preview and the write lock")
        ts = int(time.time())                          # gate_log.ts is seconds (db.now())
        rep = {"kind": "demote_dsr_bug_prestate", "ts": ts, "db": db, "reason": REASON,
               "rows": [{"key": r["key"], "status": r["status"], "paper": r["paper"],
                         "paper_since": r["paper_since"]} for r in todo]}
        write_restore_file(out_path, rep)              # 커밋 전에 원본 상태를 디스크에 남긴다
        wrote = True
        for r in todo:
            cur = con.execute("UPDATE genomes SET status='demoted_dsr_bug', paper=1 "
                              "WHERE key=? AND status='promoted'", (r["key"],))
            if cur.rowcount != 1:
                raise RuntimeError("UPDATE of %s touched %d rows" % (r["key"], cur.rowcount))
            n += cur.rowcount
            gate_row(con, r, ts)
        con.execute("COMMIT")
    except BaseException as e:  # noqa: BLE001
        try:
            con.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        if wrote:
            discard_restore_file(out_path)
        raise SystemExit("ABORT: %s - rolled back, nothing changed" % (e,))
    left = con.execute("SELECT COUNT(*) FROM genomes WHERE status='promoted'").fetchone()[0]
    con.close()
    print("demoted %d; promoted left in the whole ledger: %d; restore -> %s" % (n, left, out_path))


def restore(db, path):
    rep = load_verified(path)
    online_backup(db, "demote_restore")
    con = sqlite3.connect(db, timeout=60, isolation_level=None)
    con.execute("BEGIN IMMEDIATE")
    try:
        ts = int(time.time())
        for r in rep["rows"]:
            cur = con.execute("UPDATE genomes SET status=?, paper=?, paper_since=? "
                              "WHERE key=? AND status='demoted_dsr_bug'",
                              (r["status"], r["paper"], r["paper_since"], r["key"]))
            if cur.rowcount != 1:
                raise RuntimeError("restore of %s touched %d rows (already restored or changed?)"
                                   % (r["key"], cur.rowcount))
            con.execute("INSERT INTO gate_log (key, ts, stage, verdict, prev_status, new_status, detail) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (r["key"], ts, "manual", "restore_demote_dsr_bug", "demoted_dsr_bug",
                         r["status"], json.dumps({"restored_from": os.path.basename(path)})))
        con.execute("COMMIT")
    except Exception as e:  # noqa: BLE001
        con.execute("ROLLBACK")
        raise SystemExit("ABORT: %s - rolled back" % (e,))
    finally:
        con.close()
    print("restored %d keys (original status/paper) from %s" % (len(rep["rows"]), path))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--db", default=DB)
    ap.add_argument("--out", default=None)
    ap.add_argument("--restore", default=None)
    a = ap.parse_args(argv)
    if a.restore:
        restore(a.db, a.restore)
        return
    con = sqlite3.connect("file:%s?mode=ro" % a.db, uri=True, timeout=60)   # 미리보기는 쓰기 불가
    try:
        rows, todo = select_todo(con)
    finally:
        con.close()
    for r in rows:
        print("%-18s lane=%-3s island=%-6s kind=%-5s status=%-9s paper=%s dsr=%.4f ho_sr=%.3f"
              % (r["key"], r["lane"], r["island"], r["kind"], r["status"], r["paper"],
                 r["dsr"] or 0.0, r["ho_sr"] or 0.0))
    missing = [k for k in KEYS if k not in {r["key"] for r in rows}]
    if missing:
        print("missing keys:", missing)
    if not todo:
        print("nothing to demote (already demoted?)")
        return
    if not a.apply:
        print("dry run: %d key(s) would be demoted (use --apply)" % len(todo))
        return
    apply_demote(a.db, a.out or default_out(), {r["key"] for r in todo})


if __name__ == "__main__":
    main()
