"""Live arena panel shrink (2026-11-16 09:00 batch item 5, then 21:00 Opus item ②).

The measured panel was 3,022 live strategies (tick_avg ~1.1 s).  Keep a small measured panel
that still measures every family and lineage, and (from 2026-11-16 21:00) 100 seats:

  * pair     : **every** live ``pair_arb`` strategy is kept (17) — the pair book is the only
               test that can still be settled before 12-15, so it must not be starved
  * control  : up to 20 % of the panel of family ``v133_ext_src`` (the regime-robust control)
  * panel    : the remaining seats go to the other families in proportion to their live count
               (min 1 seat per family), filled lineage-round-robin so each (family, parent)
               line is represented by its most-measured member first
  * leftovers: status='retired' -- no service restart needed (the arena reloads strategies
               every 60 s and flattens what leaves the panel)

Safety (audit I14, same pattern as arena_retire64_20261121.py): dry run by default (writes
nothing, not even a report); ``--apply`` takes an online sqlite3 backup, opens ``BEGIN IMMEDIATE``,
re-selects inside the lock (the retire set must equal the previewed one), asserts the UPDATE
rowcount, and writes the restore report (original status AND note of every row) BEFORE the commit
with exclusive create - a second run the same day never overwrites it.  ``--restore`` puts back the
ORIGINAL status and note.  A legacy report without ``prev`` cannot be restored faithfully and is
refused (restore from the online backup instead).

  python analysis/arena_panel_shrink.py                   # dry: 400-slot default
  python analysis/arena_panel_shrink.py --panel 100 --apply
  python analysis/arena_panel_shrink.py --restore <report.json>
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import config  # noqa: E402  (paths)
import sqlite3  # noqa: E402

DB = os.path.join(config.BASE, "db", "arena.sqlite")
CONTROL_FAMILY = "v133_ext_src"
KEEP_FAMILIES = ("pair_arb",)          # 전부 유지: 페어 북은 남은 유일한 판정 대상
PANEL = 400
CONTROL_SEATS = 80
TAG = "arena_panel_shrink"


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


def load(con):
    rows = [dict(r) for r in con.execute(
        "SELECT name, family, parent, status, generation, created_at, note FROM strategies "
        "WHERE status IN ('active','candidate')")]
    tr = {}
    for name, n, t in con.execute(
            "SELECT strategy, SUM(trades), MAX(ABS(COALESCE(tstat,0))) FROM strategy_scores GROUP BY strategy"):
        tr[name] = (int(n or 0), float(t or 0))
    for r in rows:
        r["trades"], r["abs_t"] = tr.get(r["name"], (0, 0.0))
    return rows


def largest_remainder(counts, seats):
    tot = sum(counts.values()) or 1
    raw = {k: seats * v / tot for k, v in counts.items()}
    base = {k: max(1, int(v)) for k, v in raw.items()}
    # trim from the largest allocations until the total fits
    while sum(base.values()) > seats:
        k = max(base, key=lambda k: base[k] - raw[k])
        if base[k] <= 1:
            break
        base[k] -= 1
    # hand out the remainder to the biggest fractional parts
    rest = sorted(((raw[k] - int(raw[k]), k) for k in raw), reverse=True)
    i = 0
    while sum(base.values()) < seats and rest:
        frac, k = rest[i % len(rest)]
        base[k] += 1
        i += 1
    return base


def select(rows, panel=PANEL, control_seats=CONTROL_SEATS, keep_families=KEEP_FAMILIES):
    forced = [r for r in rows if r["family"] in keep_families]
    pool = [r for r in rows if r["family"] not in keep_families]
    ctrl = sorted([r for r in pool if r["family"] == CONTROL_FAMILY],
                  key=lambda r: (-r["trades"], -r["abs_t"], r["name"]))
    keep_ctrl = ctrl[:max(0, control_seats)]
    others = [r for r in pool if r["family"] != CONTROL_FAMILY]
    fam_n = {}
    for r in others:
        fam_n[r["family"] or "-"] = fam_n.get(r["family"] or "-", 0) + 1
    seats = max(0, panel - len(keep_ctrl) - len(forced))
    quota = largest_remainder(fam_n, max(1, seats))
    keep = list(keep_ctrl) + list(forced)
    # lineage round-robin inside each family
    for fam, q in sorted(quota.items(), key=lambda x: -fam_n[x[0]]):
        members = [r for r in others if (r["family"] or "-") == fam]
        by_line = {}
        for r in members:
            by_line.setdefault(r["parent"] or r["name"], []).append(r)
        for lst in by_line.values():
            lst.sort(key=lambda r: (-r["trades"], -r["abs_t"], r["name"]))
        order = sorted(by_line, key=lambda k: (-len(by_line[k]), k))
        picked, depth = [], 0
        while len(picked) < q and any(len(by_line[k]) > depth for k in order):
            for k in order:
                if len(picked) >= q:
                    break
                if len(by_line[k]) > depth:
                    picked.append(by_line[k][depth])
            depth += 1
        keep += picked
    # fill any shortfall (families that ran out of lineages) with the most-measured rest
    if len(keep) < panel:
        have = {r["name"] for r in keep}
        rest = sorted([r for r in rows if r["name"] not in have],
                      key=lambda r: (-r["trades"], r["name"]))
        keep += rest[:panel - len(keep)]
    keeps = {r["name"] for r in keep}
    retire = [r for r in rows if r["name"] not in keeps]
    return keep, retire

def summarize(keep, retire):
    def by_fam(lst):
        d = {}
        for r in lst:
            d[r["family"] or "-"] = d.get(r["family"] or "-", 0) + 1
        return dict(sorted(d.items(), key=lambda x: -x[1]))
    return {"keep_total": len(keep), "retire_total": len(retire),
            "keep_by_family": by_fam(keep), "retire_by_family": by_fam(retire)}


def apply_shrink(a, ctrl_seats, out_path, planned_retire, live0, s, tot_tr, keep):
    now = time.strftime("%Y-%m-%d %H:%M")
    new_note = "panel%d %s: out of %d-slot measured panel" % (a.panel, now, a.panel)
    online_backup(DB, "panel%d" % a.panel)
    con = sqlite3.connect(DB, timeout=60, isolation_level=None)
    con.row_factory = sqlite3.Row
    wrote = False
    n = 0
    try:
        con.execute("BEGIN IMMEDIATE")
        rows = load(con)                                   # 잠금 안에서 다시 선택한다
        keep2, retire2 = select(rows, panel=a.panel, control_seats=ctrl_seats)
        if {r["name"] for r in retire2} != planned_retire:
            raise RuntimeError("retire set changed between the preview and the write lock "
                               "(%d vs %d rows) - re-run the dry run" % (len(retire2), len(planned_retire)))
        prev = [{"name": r["name"], "family": r["family"], "status": r["status"],
                 "note": r["note"], "new_note": new_note} for r in retire2]
        out = {"ts": int(time.time()), "panel": a.panel, "control_seats": ctrl_seats,
               "live_before": live0, "keep_total": s["keep_total"],
               "retire_total": s["retire_total"], "keep_by_family": s["keep_by_family"],
               "retire_by_family": s["retire_by_family"],
               "trade_coverage_kept_pct": round(100 * sum(r["trades"] for r in keep) / tot_tr, 1),
               "keep": [r["name"] for r in keep], "retired": [r["name"] for r in retire2],
               "prev": prev, "applied": True, "applied_at": now}
        write_restore_file(out_path, out)                  # 커밋 전에 원본 상태를 디스크에 남긴다
        wrote = True
        for p in prev:
            cur = con.execute("UPDATE strategies SET status='retired', note=? WHERE name=? "
                              "AND status IN ('active','candidate')", (new_note, p["name"]))
            n += cur.rowcount
        if n != len(prev):
            raise RuntimeError("UPDATE touched %d of %d rows" % (n, len(prev)))
        con.execute("INSERT INTO events (ts, kind, who, msg) VALUES (?,?,?,?)",
                    (int(time.time() * 1000), "panel", "system",
                     "arena_panel_shrink: live %d -> keep %d / retired %d (%d-slot measured panel, "
                     "pair kept in full)" % (live0, s["keep_total"], n, a.panel)))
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
    print("applied %d (rowcount); arena will reload within 60 s" % n)
    print("restore ->", out_path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--panel", type=int, default=PANEL)
    ap.add_argument("--control-seats", type=int, default=0,
                    help="0 = panel 의 20 %% (400 이면 80, 100 이면 20)")
    ap.add_argument("--restore", default=None, help="path of a previous report json to undo")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ctrl_seats = a.control_seats or max(5, a.panel // 5)
    out_path = a.out or os.path.join(config.BASE, "reports",
                                     "arena_panel%d_%s.json" % (a.panel, time.strftime("%Y%m%d")))

    if a.restore:
        restore_strategies(DB, a.restore, TAG)
        return

    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True, timeout=60)   # 미리보기는 쓰기 불가
    con.row_factory = sqlite3.Row
    try:
        rows = load(con)
    finally:
        con.close()
    live0 = len(rows)
    keep, retire = select(rows, panel=a.panel, control_seats=ctrl_seats)
    s = summarize(keep, retire)
    print("live before:", live0, "| keep:", s["keep_total"], "| retire:", s["retire_total"],
          "| control seats:", ctrl_seats)
    print("keep by family:", s["keep_by_family"])
    print("retire by family:", s["retire_by_family"])
    tot_tr = sum(r["trades"] for r in rows) or 1
    print("trade coverage kept: %.1f%%" % (100 * sum(r["trades"] for r in keep) / tot_tr))
    if not a.apply:
        print("dry run: nothing written (use --apply)")
        return
    if not retire:
        print("nothing to retire")
        return
    apply_shrink(a, ctrl_seats, out_path, {r["name"] for r in retire}, live0, s, tot_tr, keep)


if __name__ == "__main__":
    main()
