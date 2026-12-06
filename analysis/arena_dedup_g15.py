#!/usr/bin/env python3
"""g15 클론 16개 은퇴 — 백업 → 단일 트랜잭션 retired → 검증 (아레나 무재시작).

대상: 이름 `v133_seq_liq_flip_burst_g15` / `v133_seq_liq_flip_burst_g15_*` 의 `candidate` 17개 중
**접미사 없는 이름 1개만 남기고** 16개를 `retired` 로 바꾼다.  남길 기준은 성과 지표가 아니라
**이름 규칙(접미사 없는 원본)** 이다 — 지표로 고르면 선택 편향이고, 7일 성적 차이는 잡음 안이다.
(17개 모두 parent 는 `v133_seq_liq_flip_g14_5` 이고 접미사 없는 행이 형제 중 원본 이름이다.)

`ledger.set_strategy_status()` 는 호출마다 연결·커밋을 따로 열어(16회) 중간 상태가 노출될 수 있고
note 를 COALESCE 로 덮어쓴다 → 여기서는 **한 트랜잭션**으로 직접 UPDATE 하고, 덮어쓰기 전 값을
백업 JSON 에 먼저 남긴다.

사용(서버 /opt/v133_evo):
  python analysis/arena_dedup_g15.py --backup     [--allow-near NAME ...]   # 읽기 전용
  python analysis/arena_dedup_g15.py --retire --yes                        # 쓰기(T_ret 기록)
  python analysis/arena_dedup_g15.py --verify [--t-ret-ms MS]              # 읽기 전용

아레나는 60초마다 전략 목록을 다시 읽고(reload), 풀에서 빠진 전략의 열린 포지션은 `_force_close()`
가 `exit_reason='retired'` 로 청산한다 → 서비스 재시작 불필요.
"""
import argparse
import datetime
import hashlib
import json
import os
import sqlite3
import sys
import time

BASE = "/opt/v133_evo"
DB = os.path.join(BASE, "db", "arena.sqlite")
OUT = os.path.join(BASE, "reports", "arena_dedup_20261120.json")
T_META = os.path.join(BASE, "reports", "arena_dedup_20261120_tret.json")
KEEP = "v133_seq_liq_flip_burst_g15"
PREFIX = KEEP + "_"
LIKE = KEEP.replace("_", r"\_") + r"\_%"      # `_` 는 LIKE 와일드카드 → ESCAPE 로 막는다
KST = datetime.timezone(datetime.timedelta(hours=9))
DAY_MS = 86_400_000
MIN_ENTRY_OVERLAP = 0.80
MAX_BACKUP_AGE_S = 1800


def connect(ro=False):
    if ro:
        con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True, timeout=30)
    else:
        con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def iso(ms):
    return datetime.datetime.fromtimestamp(ms / 1000, KST).isoformat(timespec="seconds")


def candidates(con):
    return [dict(r) for r in con.execute(
        "SELECT * FROM strategies WHERE (name=? OR name LIKE ? ESCAPE '\\') AND status='candidate' ORDER BY name",
        (KEEP, LIKE))]


def stats(con, name, since_ms, until_ms):
    r = con.execute(
        """SELECT count(*) n, avg(net_bps) net, sum(net_usd) usd, avg(gross_bps) gross,
                  avg(hold_sec) hold, sum(exit_reason='sl') sl
           FROM trades WHERE strategy=? AND ts_open>=? AND ts_open<?""",
        (name, since_ms, until_ms)).fetchone()
    return {k: (None if r[k] is None else (r[k] if k == "n" else round(r[k], 4)))
            for k in ("n", "net", "usd", "gross", "hold", "sl")}


def fills(con, name, since_ms):
    """(symbol, side, ts_open, ts_close, net_bps) 집합 — 체결 단위 비교."""
    return {(r[0], r[1], r[2], r[3], round(r[4], 6)) for r in con.execute(
        """SELECT symbol, side, ts_open, ts_close, net_bps FROM trades
           WHERE strategy=? AND ts_open>=? AND ts_close IS NOT NULL""", (name, since_ms))}


def entry_keys(con, name, since_ms):
    """진입 단위 (symbol, side, ts_open) 집합 — 중복 노출 판정용."""
    return {(r[0], r[1], r[2]) for r in con.execute(
        "SELECT symbol, side, ts_open FROM trades WHERE strategy=? AND ts_open>=?", (name, since_ms))}


def build_backup(con, t0_ms):
    rows = candidates(con)
    if len(rows) != 17:
        print("ABORT: candidate %d개 (17 기대)" % len(rows))
        sys.exit(2)
    names = [r["name"] for r in rows if r["name"] != KEEP]
    if len(names) != 16:
        print("ABORT: 은퇴 대상 %d개 (16 기대)" % len(names))
        sys.exit(2)
    kf = fills(con, KEEP, t0_ms - DAY_MS)
    ke = entry_keys(con, KEEP, t0_ms - DAY_MS)
    out = {"generated_at": iso(t0_ms), "generated_ms": t0_ms, "db": DB, "keep": KEEP,
           "retire_targets": names, "classification": {}, "rows": []}
    for r in rows:
        name = r["name"]
        ent = dict(r)
        ent["stats_24h"] = stats(con, name, t0_ms - DAY_MS, t0_ms)
        ent["stats_7d"] = stats(con, name, t0_ms - 7 * DAY_MS, t0_ms)
        if name != KEEP:
            f = fills(con, name, t0_ms - DAY_MS)
            e = entry_keys(con, name, t0_ms - DAY_MS)
            ent["fill_overlap"] = round(len(f & kf) / len(f), 4) if f else 0.0
            ent["entry_overlap"] = round(len(e & ke) / len(e), 4) if e else 0.0
            ent["dup"] = ("exact" if f and f == kf
                          else "near" if (ent["entry_overlap"] >= MIN_ENTRY_OVERLAP
                                          or ent["fill_overlap"] >= MIN_ENTRY_OVERLAP)
                          else "weak")
            out["classification"][name] = {"dup": ent["dup"],
                                           "entry_overlap": ent["entry_overlap"],
                                           "fill_overlap": ent["fill_overlap"]}
        out["rows"].append(ent)
    blob = json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True)
    with open(OUT, "w") as f:
        f.write(blob)
    sha = hashlib.sha256(blob.encode()).hexdigest()
    with open(OUT + ".sha256", "w") as f:
        f.write("%s  %s\n" % (sha, os.path.basename(OUT)))
    print("backup %s (%d B) sha256=%s" % (OUT, len(blob), sha))
    ex = sum(1 for v in out["classification"].values() if v["dup"] == "exact")
    print("dup: exact %d / near %d / weak %d" % (
        ex, sum(1 for v in out["classification"].values() if v["dup"] == "near"),
        sum(1 for v in out["classification"].values() if v["dup"] == "weak")))
    for n in names:
        c = out["classification"][n]
        e = next(x for x in out["rows"] if x["name"] == n)
        print("  %-38s %-5s entry=%.2f fill=%.2f 24h n=%d net=%s usd=%s" % (
            n, c["dup"], c["entry_overlap"], c["fill_overlap"], e["stats_24h"]["n"],
            e["stats_24h"]["net"], e["stats_24h"]["usd"]))
    return out, sha


def retire(con, backup, sha_file, assume_yes, allow_near):
    targets = backup["retire_targets"]
    weak = [n for n in targets
            if backup["classification"][n]["dup"] == "weak" and n not in allow_near]
    if weak:
        print("ABORT: 진입·체결 겹침 <%.2f 인데 --allow-near 에 없는 대상: %r" % (MIN_ENTRY_OVERLAP, weak))
        sys.exit(2)
    age = time.time() - backup["generated_ms"] / 1000.0
    if age > MAX_BACKUP_AGE_S:
        print("ABORT: 백업이 %.0f초 전(>%d초) — 다시 --backup 하라" % (age, MAX_BACKUP_AGE_S))
        sys.exit(2)
    cur = {r["name"] for r in candidates(con)} - {KEEP}
    if cur != set(targets):
        print("ABORT: 현재 candidate 집합과 백업 대상 불일치: 현재 %r" % sorted(cur ^ set(targets)))
        sys.exit(2)
    with open(OUT, "rb") as f:
        real = hashlib.sha256(f.read()).hexdigest()
    with open(sha_file) as f:
        want = f.read().split()[0]
    if real != want:
        print("ABORT: 백업 sha256 불일치 %s != %s" % (real, want))
        sys.exit(2)
    t_ret_ms = int(time.time() * 1000)
    t_ret_iso = iso(t_ret_ms)
    if not assume_yes:
        print("DRY-RUN: %d개를 retired 로 (T_ret=%s). 실제 실행은 --yes" % (len(targets), t_ret_iso))
        for n in targets:
            c = backup["classification"][n]
            print("   %-38s dup=%-5s entry=%.2f fill=%.2f%s" % (
                n, c["dup"], c["entry_overlap"], c["fill_overlap"],
                " [allow-near]" if n in allow_near else ""))
        return None
    con.isolation_level = None
    cur_ = con.cursor()
    cur_.execute("BEGIN IMMEDIATE")
    try:
        changed = 0
        for n in targets:
            c = backup["classification"][n]
            note = ("dedup %s keep=%s dup=%s entry_overlap=%.2f fill_overlap=%.2f%s ref=reports/arena_dedup_20261120.json"
                    % (t_ret_iso, KEEP, c["dup"], c["entry_overlap"], c["fill_overlap"],
                       " approved_near=user16" if n in allow_near else ""))
            cur_.execute("UPDATE strategies SET status='retired', note=? WHERE name=? AND status='candidate'",
                         (note, n))
            changed += cur_.rowcount
        if changed != len(targets):
            raise RuntimeError("changed %d != %d" % (changed, len(targets)))
        cur_.execute("COMMIT")
    except Exception:
        cur_.execute("ROLLBACK")
        raise
    finally:
        con.isolation_level = ""
    print("RETIRED %d개  T_ret=%s (%d)" % (len(targets), t_ret_iso, t_ret_ms))
    meta = {"t_ret_ms": t_ret_ms, "t_ret_iso": t_ret_iso, "retired": targets, "keep": KEEP,
            "backup_sha256": real, "backup": OUT, "allow_near": list(allow_near),
            "pop_change": "%s arena -16" % t_ret_iso}
    with open(T_META, "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("POP_CHANGE %s arena -16 (g15 dedup)" % t_ret_iso)
    return meta


def verify(con, t_ret_ms=None):
    print("--- status counts (g15 계열)")
    for r in con.execute("SELECT status, count(*) c FROM strategies WHERE name=? OR name LIKE ? ESCAPE '\\' GROUP BY 1",
                         (KEEP, LIKE)):
        print("   ", r["status"], r["c"])
    print("--- 남은 candidate")
    for r in con.execute("SELECT name FROM strategies WHERE (name=? OR name LIKE ? ESCAPE '\\') AND status='candidate'",
                         (KEEP, LIKE)):
        print("   ", r["name"])
    if t_ret_ms:
        lo, hi = t_ret_ms, t_ret_ms + 300_000
        n = con.execute("""SELECT count(*) c FROM trades WHERE exit_reason='retired' AND ts_close>=? AND ts_close<?
                           AND (strategy=? OR strategy LIKE ? ESCAPE '\\')""",
                        (lo, hi, KEEP, LIKE)).fetchone()["c"]
        print("--- 강제청산(retired) [T_ret, T_ret+5m]: %d건" % n)
        for r in con.execute("""SELECT strategy, count(*) c, round(avg(net_bps),2) net, round(sum(net_usd),2) usd
                                FROM trades WHERE exit_reason='retired' AND ts_close>=? AND ts_close<?
                                AND (strategy=? OR strategy LIKE ? ESCAPE '\\') GROUP BY 1 ORDER BY 2 DESC""",
                             (lo, hi, KEEP, LIKE)):
            print("   ", r["strategy"], r["c"], r["net"], r["usd"])
    print("--- 전체 상태")
    for r in con.execute("SELECT status, count(*) c FROM strategies GROUP BY 1"):
        print("   ", r["status"], r["c"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", action="store_true")
    ap.add_argument("--retire", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--allow-near", nargs="*", default=[])
    ap.add_argument("--t-ret-ms", type=int, default=None)
    a = ap.parse_args()
    if a.retire:
        with open(OUT) as f:
            backup = json.loads(f.read())
        con = connect()
        try:
            retire(con, backup, OUT + ".sha256", a.yes, set(a.allow_near))
        finally:
            con.close()
        return
    con = connect(ro=True)
    try:
        if a.backup:
            build_backup(con, int(time.time() * 1000))
        if a.verify:
            verify(con, a.t_ret_ms)
    finally:
        con.close()


if __name__ == "__main__":
    main()
