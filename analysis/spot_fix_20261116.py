"""Spot-hedgeable carry accounting (2026-11-16): re-measure the carry books, then demote.

Step 1 (read only)  --measure : runs the NEW gate (PIT spot invariant + random-membership
                                 placebo + sealed H2) on the given carry genomes and writes
                                 reports/spot_fix_20261116.json
Step 2 (--demote)             : gate_log row (stage exec_review_20261116, verdict demoted_exec)
                                 + genomes.status='demoted_exec', paper=0.
                                 The `paper` ledger rows are NOT touched.
Step 3 (--reaccount)          : D2 - re-measure every carry elite under the new accounting,
                                 update fitness/sr/... and reset gated_ts so it is re-gated.

Safety (audit I14, same pattern as arena_retire64_20261121.py).  Steps 2 and 3 are DRY RUNS unless
``--apply`` is also given.  With ``--apply``: online sqlite3 backup -> one ``BEGIN IMMEDIATE``
transaction -> status re-checked inside the lock -> restore file with the ORIGINAL values written
and fsynced BEFORE the commit (exclusive create: a second run the same day never overwrites it)
-> rowcount assertions -> COMMIT.  ``--restore <file>`` puts the original values back.

  python analysis/spot_fix_20261116.py --measure
  python analysis/spot_fix_20261116.py --demote                 # dry run
  python analysis/spot_fix_20261116.py --demote --apply
  python analysis/spot_fix_20261116.py --reaccount --apply
  python analysis/spot_fix_20261116.py --restore reports/spot_fix_demote_YYYYMMDD.json
"""
import argparse
import base64
import hashlib
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402
from mh import db as D  # noqa: E402
from mh import evolve as E  # noqa: E402
from mh import mhconfig as C  # noqa: E402
from mh import validate as V  # noqa: E402

OUT = os.path.join(C.REPORT_DIR, "spot_fix_20261116.json")
KEYS = ("abd5f83e02f03a75", "04c5ce93727918aa", "791c6344f1ff1f0c")
RULE = "carry_spot_hedgeable_v1"
REACCOUNT_COLS = ("fitness", "sr", "sr_bar", "folds", "pos_folds", "turn", "ret", "mdd", "expo",
                  "gross", "fund", "cost", "btc_corr", "gated_ts")


def restore_path(kind):
    return os.path.join(C.REPORT_DIR, "spot_fix_%s_%s.json" % (kind, time.strftime("%Y%m%d")))


# ---------------------------------------------------------------- safety helpers (I14)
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
    print("backup ->", bak, flush=True)
    return bak


def write_restore_file(path, rep):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        f = open(path, "x", encoding="utf-8")
    except FileExistsError:
        raise SystemExit("ABORT: %s already exists - an earlier run wrote it; move it aside "
                         "(never overwritten)" % path)
    with f:
        json.dump(rep, f, indent=1, ensure_ascii=False, default=float)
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


def write_con(db=None):
    """Raw writer connection: explicit transactions only (no implicit BEGIN)."""
    con = sqlite3.connect(db or C.DB_PATH, timeout=60, isolation_level=None)
    con.row_factory = sqlite3.Row
    return con


def _p():
    p = E.prepare()
    s0, sel, T = V.regions(p)
    print(f"panel T={T} N={p.N} sel=[{s0},{sel}) holdout=[{sel},{T}) h2=[{V.h2_index(p)},{T}) "
          f"spot_hedgeable_last={int(p.has_spot[-1].sum())}", flush=True)
    return p


def measure(keys=KEYS, tag="exec_review"):
    con = D.connect(ro=True)
    n_trials, var_sr = D.trial_stats(con)
    p = _p()
    out = {"ts": D.now(), "rule": RULE, "n_trials": n_trials, "var_sr": var_sr,
           "panel": {"T": p.T, "N": p.N, "h2_index": V.h2_index(p),
                     "spot_hedgeable_last": int(p.has_spot[-1].sum()),
                     "spot_meta": os.path.exists(os.path.join(C.HIST_DIR, "spot_meta.parquet"))},
           "items": {}}
    for k in keys:
        r = con.execute("SELECT genome, descr, status, fitness, sr, ho_sr, ho_ret, dsr, null_p "
                        "FROM genomes WHERE key=?", (k,)).fetchone()
        if r is None:
            print("skip (not found)", k, flush=True)
            continue
        g = json.loads(r["genome"])
        t0 = time.time()
        gr = V.gate(g, p, n_trials, var_sr, nodes_=E._nodes(g))
        out["items"][k] = {"descr": r["descr"], "status": r["status"],
                           "old": {x: r[x] for x in ("fitness", "sr", "ho_sr", "ho_ret", "dsr", "null_p")},
                           "new": gr, "elapsed_s": round(time.time() - t0, 1)}
        print(f"{k[:8]} status={r['status']} | OLD ho_sr {r['ho_sr']:.2f} | NEW ho_sr {gr['ho_sr']:.2f} "
              f"sr {gr['sr']:.2f} dsr {gr['dsr']:.3f} null_p {gr['null_p']:.3f} "
              f"spot_share {gr['spot_share']} hedge_ok {gr['hedge_ok']} passed {gr['passed']} "
              f"({time.time() - t0:.1f}s)", flush=True)
    os.makedirs(C.REPORT_DIR, exist_ok=True)
    prev = {}
    if os.path.exists(OUT):
        try:
            prev = json.load(open(OUT))
        except Exception:  # noqa: BLE001
            prev = {}
    prev[tag] = out
    json.dump(prev, open(OUT + ".tmp", "w"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)
    print("->", OUT, flush=True)
    return out


def demote(apply=False, db=None, report=None, out_path=None):
    """Gate first (already patched), then demote all keys in ONE transaction (dry run unless apply)."""
    db = db or C.DB_PATH
    data = (report if report is not None else json.load(open(OUT))["exec_review"])["items"]
    ro = sqlite3.connect("file:%s?mode=ro" % db, uri=True, timeout=30)
    ro.row_factory = sqlite3.Row
    plan = []
    try:
        for k in data:
            row = ro.execute("SELECT status FROM genomes WHERE key=?", (k,)).fetchone()
            if row is None or row["status"] != "promoted":
                print("skip (status changed)", k, row and row["status"], flush=True)
                continue
            plan.append(k)
    finally:
        ro.close()
    print("demote plan: %d key(s): %s" % (len(plan), [k[:8] for k in plan]), flush=True)
    if not apply:
        print("dry run: nothing written (use --demote --apply)", flush=True)
        return plan
    if not plan:
        return plan
    out_path = out_path or restore_path("demote")
    online_backup(db, "spotfix_demote")
    con = write_con(db)
    wrote = False
    try:
        con.execute("BEGIN IMMEDIATE")
        prev = []
        for k in plan:                                    # status re-check inside the write lock
            row = con.execute("SELECT status, paper, paper_since FROM genomes WHERE key=?", (k,)).fetchone()
            if row is None or row["status"] != "promoted":
                raise RuntimeError("%s changed between the preview and the write lock (%s)"
                                   % (k, row and row["status"]))
            prev.append({"key": k, "status": row["status"], "paper": row["paper"],
                         "paper_since": row["paper_since"]})
        write_restore_file(out_path, {"kind": "spot_fix_demote_prestate", "ts": D.now(), "db": db,
                                      "rule": RULE, "new_status": "demoted_exec", "rows": prev})
        wrote = True
        for r in prev:
            k = r["key"]
            it = data[k]
            n_paper = con.execute("SELECT COUNT(*) FROM paper WHERE key=?", (k,)).fetchone()[0]
            g = it["new"]
            detail = {"rule": RULE,
                      "rule_text": "delta-neutral carry requires a Bybit USDT spot pair listed >=7d before "
                                   "each bar (PIT); every held bar must be spot-hedgeable (share>=0.999)",
                      "rule_basis": "feasibility (the hedge leg exists), not performance; applied to all carry genomes",
                      "evidence": "Opus debate 2026-11-16 09:00/18:00; spot list /v5/market/instruments-info"
                                  "?category=spot (Trading USDT), listing = first weekly spot kline",
                      "spot_share": g.get("spot_share"), "hedge_ok": g.get("hedge_ok"),
                      "new_ho_sr": g.get("ho_sr"), "new_ho_ret": g.get("ho_ret"),
                      "new_dsr": g.get("dsr"), "new_null_p": g.get("null_p"),
                      "null_method": "carry_random_membership_v1", "h2_bars": g.get("h2_bars"),
                      "old": it["old"], "paper_rows_kept": n_paper}
            con.execute("INSERT INTO gate_log (key, ts, stage, verdict, v1_pass, v2_pass, n_trials_v2, "
                        "var_sr, dsr_v2, null_p, ho_sr, ho_ret, ho_mdd, pos_folds, btc_corr, dup_of, "
                        "prev_status, new_status, holdout_start_ms, detail) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (k, D.now(), "exec_review_20261116", "demoted_exec", None, int(bool(g.get("passed"))),
                         None, None, g.get("dsr"), g.get("null_p"), g.get("ho_sr"), g.get("ho_ret"),
                         g.get("ho_mdd"), g.get("pos_folds"), g.get("btc_corr"), None,
                         "promoted", "demoted_exec", C.HOLDOUT_START_MS, D.dumps(detail)))
            cur = con.execute("UPDATE genomes SET status='demoted_exec', paper=0 "
                              "WHERE key=? AND status='promoted'", (k,))
            if cur.rowcount != 1:
                raise RuntimeError("UPDATE of %s touched %d rows" % (k, cur.rowcount))
            print(f"demoted_exec {k[:8]} (paper rows kept {n_paper})", flush=True)
        con.execute("COMMIT")
    except BaseException as e:  # noqa: BLE001
        try:
            con.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        if wrote:
            discard_restore_file(out_path)
        raise SystemExit("ABORT: %s - rolled back, nothing changed" % (e,))
    finally:
        con.close()
    print("restore ->", out_path, flush=True)
    return plan


def reaccount(apply=False, db=None, out_path=None, evaluate=None):
    """D2: re-measure every carry elite under the new accounting (no status change).

    ``evaluate(genome) -> (res, s, w, (lo, hi))`` is injectable for tests; default = V.evaluate on the
    real panel.  The long evaluation runs outside any lock; writes are one transaction."""
    db = db or C.DB_PATH
    ro = sqlite3.connect("file:%s?mode=ro" % db, uri=True, timeout=30)
    ro.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in ro.execute(
            "SELECT key, genome, fitness, sr, ho_sr FROM genomes WHERE kind='carry' AND status='elite'")]
    finally:
        ro.close()
    if evaluate is None:
        p = _p()
        evaluate = lambda g: V.evaluate(g, p, nodes_=E._nodes(g))  # noqa: E731
    print(f"re-accounting {len(rows)} carry elites", flush=True)
    upd = []
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        g = json.loads(r["genome"])
        try:
            res, s, w, (lo, hi) = evaluate(g)
        except Exception as e:  # noqa: BLE001
            print("fail", r["key"][:8], e, flush=True)
            continue
        upd.append((r["key"], res, s, lo, hi))
        if i % 10 == 0:
            print(f"  {i}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    if not apply:
        print(f"dry run: would re-account {len(upd)} carry elites (use --reaccount --apply)", flush=True)
        return len(upd)
    if not upd:
        return 0
    out_path = out_path or restore_path("reaccount")
    online_backup(db, "spotfix_reaccount")
    con = write_con(db)
    wrote = False
    try:
        con.execute("BEGIN IMMEDIATE")
        prev = []
        for k, res, s, lo, hi in upd:
            row = con.execute("SELECT %s FROM genomes WHERE key=? AND kind='carry' AND status='elite'"
                              % ",".join(REACCOUNT_COLS), (k,)).fetchone()
            if row is None:                              # status re-check inside the lock
                raise RuntimeError("%s is no longer a carry elite" % k[:8])
            ser = con.execute("SELECT lo, hi, series FROM elite_returns WHERE key=?", (k,)).fetchone()
            prev.append({"key": k, "cols": {c: row[c] for c in REACCOUNT_COLS},
                         "series": None if ser is None else
                         {"lo": ser["lo"], "hi": ser["hi"],
                          "b64": base64.b64encode(ser["series"] or b"").decode("ascii")}})
        write_restore_file(out_path, {"kind": "spot_fix_reaccount_prestate", "ts": D.now(), "db": db,
                                      "rule": RULE, "rows": prev})
        wrote = True
        for k, res, s, lo, hi in upd:
            before = con.execute("SELECT fitness, sr, ho_sr FROM genomes WHERE key=?", (k,)).fetchone()
            cur = con.execute("UPDATE genomes SET fitness=?, sr=?, sr_bar=?, folds=?, pos_folds=?, turn=?, ret=?, "
                              "mdd=?, expo=?, gross=?, fund=?, cost=?, btc_corr=?, gated_ts=NULL "
                              "WHERE key=? AND kind='carry' AND status='elite'",
                              (res["fitness"], res["sr"], res["sr_bar"], D.dumps(res["folds"]), res["pos_folds"],
                               res["turn"], res["ret"], res["mdd"], res["expo"], res["gross"], res["fund"],
                               res["cost"], res["btc_corr"], k))
            if cur.rowcount != 1:
                raise RuntimeError("UPDATE of %s touched %d rows" % (k[:8], cur.rowcount))
            D.put_series(con, k, lo, hi, s["net"][lo:hi].astype(np.float32))
            con.execute("INSERT INTO gate_log (key, ts, stage, verdict, v1_pass, v2_pass, dsr_v2, ho_sr, "
                        "prev_status, new_status, detail) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (k, D.now(), "reaccount_v1", "reaccounted", None, None, None, None,
                         "elite", "elite", D.dumps({"before": dict(before),
                                                    "after": {x: res[x] for x in ("fitness", "sr", "ret")},
                                                    "rule": RULE})))
        con.execute("COMMIT")
    except BaseException as e:  # noqa: BLE001
        try:
            con.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        if wrote:
            discard_restore_file(out_path)
        raise SystemExit("ABORT: %s - rolled back, nothing changed" % (e,))
    finally:
        con.close()
    print(f"re-accounted {len(upd)} carry elites in {time.time() - t0:.0f}s; restore -> {out_path}", flush=True)
    return len(upd)


def restore(path, db=None):
    """Put back the ORIGINAL values recorded in a demote / reaccount restore file."""
    db = db or C.DB_PATH
    rep = load_verified(path)
    kind = rep.get("kind")
    online_backup(db, "spotfix_restore")
    con = write_con(db)
    con.execute("BEGIN IMMEDIATE")
    try:
        for r in rep["rows"]:
            k = r["key"]
            if kind == "spot_fix_demote_prestate":
                cur = con.execute("UPDATE genomes SET status=?, paper=?, paper_since=? "
                                  "WHERE key=? AND status='demoted_exec'",
                                  (r["status"], r["paper"], r["paper_since"], k))
                stage, verdict, prev_s, new_s = "exec_review_restore", "restore_demote", "demoted_exec", r["status"]
            elif kind == "spot_fix_reaccount_prestate":
                cols = r["cols"]
                cur = con.execute("UPDATE genomes SET %s WHERE key=?" % ", ".join("%s=?" % c for c in REACCOUNT_COLS),
                                  [cols[c] for c in REACCOUNT_COLS] + [k])
                ser = r.get("series")
                if ser is None:
                    con.execute("DELETE FROM elite_returns WHERE key=?", (k,))
                else:
                    con.execute("INSERT OR REPLACE INTO elite_returns VALUES (?,?,?,?)",
                                (k, ser["lo"], ser["hi"], base64.b64decode(ser["b64"])))
                stage, verdict, prev_s, new_s = "reaccount_restore", "restore_reaccount", "elite", "elite"
            else:
                raise RuntimeError("unknown restore file kind %r" % (kind,))
            if cur.rowcount != 1:
                raise RuntimeError("restore of %s touched %d rows (already restored or changed?)"
                                   % (k[:8], cur.rowcount))
            con.execute("INSERT INTO gate_log (key, ts, stage, verdict, prev_status, new_status, detail) "
                        "VALUES (?,?,?,?,?,?,?)",
                        (k, D.now(), stage, verdict, prev_s, new_s,
                         D.dumps({"restored_from": os.path.basename(path)})))
        con.execute("COMMIT")
    except BaseException as e:  # noqa: BLE001
        try:
            con.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        raise SystemExit("ABORT: %s - rolled back" % (e,))
    finally:
        con.close()
    print("restored %d rows (original values) from %s" % (len(rep["rows"]), path), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--demote", action="store_true")
    ap.add_argument("--reaccount", action="store_true")
    ap.add_argument("--apply", action="store_true", help="required for --demote/--reaccount to write")
    ap.add_argument("--restore", default=None)
    a = ap.parse_args()
    if a.restore:
        restore(a.restore)
    if a.measure:
        measure()
    if a.demote:
        demote(apply=a.apply)
    if a.reaccount:
        reaccount(apply=a.apply)
