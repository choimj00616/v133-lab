#!/usr/bin/env python3
"""30m~2h 보유연장 반사실 검증 (읽기 전용).

사전등록 P1~P5 (reports/prereg_hold_cf_20261120.md + 정오표 §C, 2026-11-20 KST):
  P1 모집단: T0 이전 7일(틱 가용 구간) 아레나 단일종목 체결, exit_reason≠'retired', 페어 제외,
     (symbol,side,ts_open 분) 중복 1건만(클론 압축). 보조: 최근 12h 창의 실제 보유 30m~2h 건(752 기대).
  P2 재청산: 진입가=원장 entry_px, 청산=ts_open+H(H∈{30,60,120}분) 이후 첫 2초 스냅샷의 체결측가
     (롱 bid1/숏 ask1, arena._force_close 와 동일), 비용=원장 fee_bps(=원장 net_bps 정의와 동일).
     정오표: fee_bps+slip_bps 차감본을 병기(−2.0 bps 상수 차이, 초과수익에는 영향 없음).
  P3 꼬리: SL 없음 본계산 + -500bps 절단본(평균·CI·p 병기), 절단 도달 건수.
     목표 시각 대비 첫 스냅샷 공백 >10초, 틱 디렉터리·종목 없음은 제외하고 수를 보고.
  P4 귀무: 같은 종목·방향·H, 같은 UTC일 안 무작위 진입 200회/건 → 건별 초과수익;
     일 단위 블록부트스트랩 10,000회, 단측 α=0.05, H 3개 Holm.
  P5 판정: 초과 net>0 이 Holm 통과 AND 실제 청산 대비 개선>0 → "보유연장 엣지 후보".
     MDE = 2.80·SE_boot (블록 의존 반영) 및 2.80·σ_null/√n 병기. `--mde-only` 로 결과 산출 전에 먼저 기록.

읽기 전용: 원장은 mode=ro, 틱은 read_parquet 만. DB·유닛·상태 파일을 바꾸지 않는다.
출력: reports/hold_cf_<YYYYMMDD>.json/.md, --mde-only 는 reports/hold_cf_mde_<YYYYMMDD>.json
"""
import argparse
import datetime
import json
import os
import sqlite3
import sys
import time
import warnings

import numpy as np
import duckdb
import scipy.stats as st

BASE = "/opt/v133_evo"
DB = os.path.join(BASE, "db", "arena.sqlite")
TICKS = os.path.join(BASE, "data", "ticks")
KST = datetime.timezone(datetime.timedelta(hours=9))
MS = 60_000
H_LIST = (30, 60, 120)
N_NULL = 200
N_BOOT = 10_000
GAP_MAX_MS = 10_000
SLIP = 1e-4          # SLIP_BPS_FIXED = 1bp, 진입 가격에 한쪽만 반영 (arena.py:447)
SEED = 20261120
PAIR_FAMILY = "pair_arb"
# 사전등록 정오표 §C: T0 = 2026-11-20 00:00 UTC (= 09:00 KST). 두 실행(--mde-only/본 계산)이 같은 모집단을 쓴다.
FIXED_T0_MS = 1795132800000
MDE_ONLY_SLOT = None
THREADS = 2


def now_ms():
    return int(time.time() * 1000)


def iso(ms):
    return datetime.datetime.fromtimestamp(ms / 1000, KST).isoformat(timespec="seconds")


# ------------------------------------------------------------------ P1 모집단
def is_pair(name, family, symbol):
    return ((family or "") == PAIR_FAMILY or name.startswith("pair_arb")
            or name.startswith("cx_pair_arb") or "|" in (symbol or ""))


def load_trades(t0_ms, days):
    start = t0_ms - int(days * 86_400_000)
    con = sqlite3.connect("file:%s?mode=ro" % DB, uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        """SELECT t.id, t.ts_open, t.ts_close, t.strategy, t.symbol, t.side, t.entry_px,
                  t.fee_bps, t.slip_bps, t.net_bps, t.hold_sec, t.exit_reason, s.family
           FROM trades t LEFT JOIN strategies s ON s.name=t.strategy
           WHERE t.ts_open>=? AND t.ts_open<? AND t.ts_close IS NOT NULL
             AND COALESCE(t.exit_reason,'')<>'retired'
           ORDER BY t.id""", (start, t0_ms)).fetchall()
    con.close()
    kept, seen, n_pair, n_dup = [], set(), 0, 0
    for r in rows:
        if is_pair(r["strategy"], r["family"], r["symbol"]):
            n_pair += 1
            continue
        k = (r["symbol"], r["side"], r["ts_open"] // MS)
        if k in seen:
            n_dup += 1
            continue
        seen.add(k)
        kept.append(dict(r))
    meta = {"window_start_ms": start, "window_start": iso(start), "t0_ms": t0_ms, "t0": iso(t0_ms),
            "raw_closed_rows": len(rows), "pair_rows_excluded": n_pair,
            "cluster_dups_dropped": n_dup, "kept": len(kept),
            "symbols": len({r['symbol'] for r in kept})}
    return kept, meta


# ------------------------------------------------------------------ 틱
def day_dirs(start_ms, end_ms):
    out = []
    for name in sorted(os.listdir(TICKS)):
        p = os.path.join(TICKS, name)
        if not os.path.isdir(p):
            continue
        try:
            d = datetime.datetime.strptime(name, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
        except ValueError:
            continue
        t = int(d.timestamp() * 1000)
        if t + 86_400_000 > start_ms and t <= end_ms:
            out.append((name, t))
    return out


def load_day(duck, dirname, symbols):
    files = os.path.join(TICKS, dirname, "*.parquet")
    slist = ",".join("'%s'" % s.replace("'", "''") for s in sorted(symbols))
    df = duck.execute(
        "SELECT symbol, ts, bid1, ask1 FROM read_parquet(?, union_by_name=true) "
        "WHERE bid1 > 0 AND ask1 > 0 AND symbol IN (%s)" % slist, [files]).df()
    out = {}
    if not len(df):
        return out
    for sym, g in df.groupby("symbol", sort=False):
        ts = g["ts"].to_numpy("int64")
        order = np.argsort(ts, kind="stable")
        out[sym] = (ts[order],
                    g["bid1"].to_numpy("float64")[order],
                    g["ask1"].to_numpy("float64")[order])
    return out


def lookup(ts_arr, bid, ask, targets, side):
    """targets(ms) 이후 첫 스냅샷의 체결측가. 공백>10초·범위 밖은 nan."""
    n = len(ts_arr)
    idx = np.searchsorted(ts_arr, targets, side="left")
    valid = idx < n
    idxc = np.clip(idx, 0, n - 1)
    gap = ts_arr[idxc] - targets
    valid &= gap <= GAP_MAX_MS
    px = np.where(side > 0, bid[idxc], ask[idxc])
    return np.where(valid, px, np.nan), gap


def counterfactual(trades, t0_ms):
    n = len(trades)
    gross = {H: np.full(n, np.nan) for H in H_LIST}
    cost_fee = np.array([t["fee_bps"] or 0.0 for t in trades], dtype=np.float64)
    cost_all = np.array([(t["fee_bps"] or 0.0) + (t["slip_bps"] or 0.0) for t in trades], dtype=np.float64)
    nmn = {H: np.full(n, np.nan) for H in H_LIST}
    gap_drop = {H: 0 for H in H_LIST}
    no_tick = {H: 0 for H in H_LIST}
    nsum = {H: 0.0 for H in H_LIST}
    nsq = {H: 0.0 for H in H_LIST}
    ncnt = {H: 0 for H in H_LIST}

    start = min(t["ts_open"] for t in trades) - 60 * MS
    dirs = day_dirs(start, t0_ms + 10 * MS)
    duck = duckdb.connect()
    duck.execute("PRAGMA threads=%d" % THREADS)
    duck.execute("PRAGMA memory_limit='4GB'")
    rng = np.random.default_rng(SEED)
    syms = {t["symbol"] for t in trades}
    cache = {}

    def arr(i):
        if i not in cache:
            cache[i] = load_day(duck, dirs[i][0], syms) if 0 <= i < len(dirs) else {}
        return cache[i]

    by_day = {}
    for gi, t in enumerate(trades):
        by_day.setdefault(t["ts_open"] // 86_400_000, []).append(gi)
    day_index = {int(t // 86_400_000): i for i, (_, t) in enumerate(dirs)}

    for d, gids in sorted(by_day.items()):
        cur = day_index.get(d)
        for H in H_LIST:
            if cur is None:
                no_tick[H] += len(gids)
        if cur is None:
            continue
        a_cur, a_nxt = arr(cur), arr(cur + 1)
        per_sym = {}
        for gi in gids:
            per_sym.setdefault(trades[gi]["symbol"], []).append(gi)
        for sym, gj in per_sym.items():
            if sym not in a_cur:
                for H in H_LIST:
                    no_tick[H] += len(gj)
                continue
            ts_c, bid_c, ask_c = a_cur[sym]
            if sym in a_nxt:
                ts_all = np.concatenate([ts_c, a_nxt[sym][0]])
                bid_all = np.concatenate([bid_c, a_nxt[sym][1]])
                ask_all = np.concatenate([ask_c, a_nxt[sym][2]])
            else:
                ts_all, bid_all, ask_all = ts_c, bid_c, ask_c
            day_lo, day_hi = d * 86_400_000, (d + 1) * 86_400_000
            in_day = (ts_c >= day_lo) & (ts_c < day_hi)
            cand_ts, cand_bid, cand_ask = ts_c[in_day], bid_c[in_day], ask_c[in_day]
            cand_n = len(cand_bid)
            side = np.array([trades[g]["side"] for g in gj], dtype=np.int64)
            ts_open = np.array([trades[g]["ts_open"] for g in gj], dtype=np.int64)
            entry = np.array([trades[g]["entry_px"] for g in gj], dtype=np.float64)
            cf = cost_fee[gj]
            for H in H_LIST:
                px, _ = lookup(ts_all, bid_all, ask_all, ts_open + H * MS, side)
                ok = np.isfinite(px)
                g_h = (px / entry - 1.0) * 1e4 * side
                gap_drop[H] += int((~ok).sum())
                gross[H][gj] = np.where(ok, g_h, np.nan)
                if cand_n > 10:
                    draws = rng.integers(0, cand_n, size=(len(gj), N_NULL))
                    ent = np.where(side[:, None] > 0,
                                   cand_ask[draws] * (1 + SLIP),
                                   cand_bid[draws] * (1 - SLIP))
                    tgt = cand_ts[draws] + H * MS
                    p_n, _ = lookup(ts_all, bid_all, ask_all, tgt,
                                    np.broadcast_to(side[:, None], tgt.shape))
                    g_n = (p_n / ent - 1.0) * 1e4 * side[:, None]
                    nn = g_n - cf[:, None]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        nmn[H][gj] = np.nanmean(np.where(np.isfinite(nn), nn, np.nan), axis=1)
                    fin = nn[np.isfinite(nn)]
                    if fin.size:
                        nsum[H] += float(fin.sum())
                        nsq[H] += float((fin ** 2).sum())
                        ncnt[H] += int(fin.size)
        # 지난 날짜 캐시 해제(메모리)
        for k in [k for k in cache if k < cur]:
            cache.pop(k, None)
    return {"gross": gross, "null_mean": nmn, "gap_drop": gap_drop, "no_tick": no_tick,
            "cost_fee": cost_fee, "cost_all": cost_all, "tick_days": dirs,
            "null_sum": nsum, "null_sq": nsq, "null_cnt": ncnt}


# ------------------------------------------------------------------ 통계
def day_tests(values, blocks):
    """일 블록 평균에 대한 단측 부호검정(exact)과 t검정(df=일수−1). 보수적 쪽을 Holm 입력으로 쓴다."""
    uniq = np.unique(blocks)
    m = np.array([values[blocks == u].mean() for u in uniq], dtype=np.float64)
    n = len(m)
    if n == 0:
        return {"n_days": 0, "positive": 0, "p_sign": 1.0, "p_t": 1.0, "daily_mean": float("nan")}
    k = int((m > 0).sum())
    p_sign = float(st.binom.sf(k - 1, n, 0.5)) if k > 0 else 1.0
    if n > 1 and np.std(m, ddof=1) > 0:
        t = float(np.mean(m) / (np.std(m, ddof=1) / np.sqrt(n)))
        p_t = float(st.t.sf(t, n - 1))
    else:
        p_t = 1.0 if k < n else float(0.5 ** n)
    return {"n_days": n, "positive": k, "p_sign": p_sign, "p_t": p_t,
            "daily_mean": float(np.mean(m))}


def block_t_stats(values, blocks, power=0.80, alpha2=0.05):
    """H15: 일 블록(약 7개) 수준의 t 기반 SE·CI·MDE.

    블록이 7개면 블록 재표집 percentile 부트스트랩은 가능한 조합이 적고 꼬리가 짧아 CI 가 지나치게 좁다.
    블록 평균의 표본표준편차 / sqrt(블록 수), 자유도 = 블록 수 - 1 의 t 분포로 CI 를 만들고,
    MDE 는 (t_{1-a/2,df} + t_{power,df}) * SE 로 한다(고정 2.80 은 정규 가정 - df=6 에서 약 3.35)."""
    uniq = np.unique(blocks)
    n = len(uniq)
    if n < 2:
        return {"n_blocks": int(n), "se_t": None, "ci95_t": None, "mde_t": None}
    m = np.array([values[blocks == u].mean() for u in uniq], dtype=np.float64)
    se = float(np.std(m, ddof=1) / np.sqrt(n))
    df = n - 1
    tc = float(st.t.ppf(1 - alpha2 / 2, df))
    mean = float(np.mean(m))
    return {"n_blocks": int(n), "se_t": se, "ci95_t": [mean - tc * se, mean + tc * se],
            "mde_t": float((tc + st.t.ppf(power, df)) * se), "block_mean": mean}


def boot_means(values, blocks, pick, uniq):
    sums = np.array([values[blocks == u].sum() for u in uniq])
    cnts = np.array([(blocks == u).sum() for u in uniq], dtype=np.float64)
    return sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)


def p_one(boot):
    return (1 + int((boot <= 0).sum())) / (len(boot) + 1)


def summarize(values, blocks, ref=None, nmn=None, null_sd=None, n_boot=N_BOOT, rng=None,
              prefix=""):
    rng = rng or np.random.default_rng(SEED)
    uniq = np.unique(blocks)
    pick = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    bm = boot_means(values, blocks, pick, uniq)
    o = {prefix + "n": int(len(values)), prefix + "mean": float(np.mean(values)),
         prefix + "median": float(np.median(values)),
         prefix + "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
         prefix + "p_one": p_one(bm),
         prefix + "se_boot": float(np.std(bm, ddof=1))}
    bt = block_t_stats(values, blocks)
    o[prefix + "block_t"] = bt
    if bt["n_blocks"] < 20:
        o[prefix + "few_blocks_warning"] = ("블록 %d개: percentile 부트스트랩 CI/p 는 낙관적이다 - "
                                            "block_t(t 분포) 와 p_day_max 를 기준으로 본다" % bt["n_blocks"])
    if ref is not None:
        diff = values - ref
        bm2 = boot_means(diff, blocks, pick, uniq)
        o[prefix + "vs_actual"] = {"mean": float(np.mean(diff)),
                                   "ci95": [float(np.percentile(bm2, 2.5)), float(np.percentile(bm2, 97.5))],
                                   "p_one": p_one(bm2), "actual_mean": float(np.mean(ref))}
    if nmn is not None:
        mm = np.isfinite(nmn)
        if mm.sum() >= 0.9 * len(values) and mm.sum() > 1:
            ex = values[mm] - nmn[mm]
            u2 = np.unique(blocks[mm])
            pick2 = rng.integers(0, len(u2), size=(n_boot, len(u2)))
            bm3 = boot_means(ex, blocks[mm], pick2, u2)
            o[prefix + "excess"] = {"mean": float(np.mean(ex)), "n": int(mm.sum()),
                                    "ci95": [float(np.percentile(bm3, 2.5)),
                                             float(np.percentile(bm3, 97.5))],
                                    "p_one": p_one(bm3), "se_boot": float(np.std(bm3, ddof=1)),
                                    "mde_boot": float(2.80 * np.std(bm3, ddof=1)),
                                    "block_t": block_t_stats(ex, blocks[mm]),
                                    "mde_conservative": float(max(2.80 * np.std(bm3, ddof=1),
                                                                  (block_t_stats(ex, blocks[mm]).get("mde_t") or 0.0))),
                                    "coverage": float(mm.sum()) / len(values)}
            dt2 = day_tests(ex, blocks[mm])
            o[prefix + "excess_day"] = {"n_days": dt2["n_days"], "positive": dt2["positive"],
                                        "p_sign": dt2["p_sign"], "p_t": dt2["p_t"],
                                        "daily_mean": dt2["daily_mean"]}
            o[prefix + "excess_p_day_max"] = max(dt2["p_sign"], dt2["p_t"])
    if null_sd:
        o[prefix + "null_sd"] = float(null_sd)
        o[prefix + "mde_iid"] = 2.80 * float(null_sd) / np.sqrt(max(1, len(values)))
        o[prefix + "mde_boot"] = 2.80 * o[prefix + "se_boot"]
        o[prefix + "mde_conservative"] = max(o[prefix + "mde_boot"], bt["mde_t"] or 0.0)
    o[prefix + "days"] = int(len(uniq))
    dt = day_tests(values, blocks)
    o[prefix + "day_sign"] = {"n_days": dt["n_days"], "positive": dt["positive"],
                              "p": dt["p_sign"], "daily_mean": dt["daily_mean"]}
    o[prefix + "day_t_p"] = dt["p_t"]
    o[prefix + "p_day_max"] = max(dt["p_sign"], dt["p_t"])
    return o


def holm(pv):
    items = sorted(pv.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        run = max(run, adj)
        out[k] = {"p_raw": p, "p_adj": run, "reject": run <= 0.05}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--t0-ms", type=int, default=None, help="사전등록 T0 (기본: 2026-11-20 00:00 UTC)")
    ap.add_argument("--out", default=os.path.join(BASE, "reports", "hold_cf_20261120"))
    ap.add_argument("--limit", type=int, default=0, help="테스트용 거래 수 제한")
    ap.add_argument("--quick", action="store_true", help="테스트용: 부트스트랩 축소")
    ap.add_argument("--mde-only", action="store_true", help="결과 산출 전 MDE 고정 기록")
    ap.add_argument("--sec-hours", type=float, default=12.0, help="보조 모집단 창(시간)")
    a = ap.parse_args()
    global N_BOOT
    if a.quick:
        N_BOOT = 500
    t0 = int(a.t0_ms) if a.t0_ms else FIXED_T0_MS
    trades, meta = load_trades(t0, a.days)
    if a.limit:
        trades = trades[:a.limit]
    t_start = time.time()
    cf = counterfactual(trades, t0)
    meta["compute_s"] = round(time.time() - t_start, 1)
    meta["tick_days"] = [d[0] for d in cf["tick_days"]]
    meta["tick_data_start"] = iso(cf["tick_days"][0][1]) if cf["tick_days"] else None
    meta["symbols_with_ticks_note"] = "symbols missing from a day's parquet are counted in no_tick"
    print("counterfactual %.1fs n=%d" % (meta["compute_s"], len(trades)), flush=True)

    blocks = np.array([t["ts_open"] // 86_400_000 for t in trades], dtype=np.int64)
    act = np.array([t["net_bps"] for t in trades], dtype=np.float64)
    hold = np.array([t["hold_sec"] or 0.0 for t in trades], dtype=np.float64)
    reason = np.array([t["exit_reason"] or "" for t in trades], dtype=object)
    mid = (hold >= 1800) & (hold < 7200)
    sec_lo = t0 - int(a.sec_hours * 3_600_000)
    in_sec = np.array([t["ts_open"] >= sec_lo for t in trades])

    # H별 배열: gross − 비용
    nets = {H: cf["gross"][H] - cf["cost_fee"] for H in H_LIST}
    nets_all = {H: cf["gross"][H] - cf["cost_all"] for H in H_LIST}

    null_sd = {}
    for H in H_LIST:
        if cf["null_cnt"][H] > 2:
            mu = cf["null_sum"][H] / cf["null_cnt"][H]
            var = max(0.0, cf["null_sq"][H] / cf["null_cnt"][H] - mu * mu)
            null_sd[H] = float(np.sqrt(var))
        else:
            null_sd[H] = None
    mde = {}
    rng = np.random.default_rng(SEED)
    for H in H_LIST:
        v = np.isfinite(nets[H])
        if v.sum() > 10:
            uniq = np.unique(blocks[v])
            pick = rng.integers(0, len(uniq), size=(N_BOOT, len(uniq)))
            bm = boot_means(nets[H][v], blocks[v], pick, uniq)
            mde[str(H)] = {"n": int(v.sum()), "days": int(len(uniq)),
                           "se_boot": float(np.std(bm, ddof=1)),
                           "mde_boot": float(2.80 * np.std(bm, ddof=1)),
                           "mde_t": block_t_stats(nets[H][v], blocks[v]).get("mde_t"),
                           "null_sd": null_sd[H],
                           "mde_iid": (float(2.80 * null_sd[H] / np.sqrt(v.sum()))
                                       if null_sd[H] else None)}
    if a.mde_only:
        blob = json.dumps({"generated_at": iso(now_ms()), "t0_ms": t0, "t0": iso(t0),
                           "meta": meta, "mde": mde, "n_boot": N_BOOT, "null_draws": N_NULL,
                           "note": "결과(초과·net 평균) 산출 전 고정. 대상 H 3개, 단측 α=0.05, Holm."},
                          ensure_ascii=False, indent=1, default=float)
        p = os.path.join(BASE, "reports", "hold_cf_mde_20261120.json")
        with open(p, "w") as f:
            f.write(blob)
        print("wrote", p)
        print(json.dumps(mde, ensure_ascii=False, indent=1))
        return 0

    rep = {"generated_at": iso(now_ms()), "t0_ms": t0, "t0": iso(t0), "meta": meta,
           "H": {}, "null_draws_per_trade": N_NULL, "n_boot": N_BOOT, "seed": SEED,
           "mde_prereg": mde,
           "cost_model": "primary fee_bps only (원장 net 정의); variant fee_bps+slip_bps (+%.2f)" % (
               float(np.mean(cf["cost_all"] - cf["cost_fee"]))),
           "secondary_window_h": a.sec_hours}
    nblocks = int(len(np.unique(blocks)))
    rep["n_blocks"] = nblocks
    pv_abs, pv_exc, pv_exc_boot = {}, {}, {}
    for H in H_LIST:
        v = np.isfinite(nets[H])
        s = summarize(nets[H][v], blocks[v], act[v], cf["null_mean"][H][v], null_sd[H], rng=rng)
        s["no_tick"] = cf["no_tick"][H]
        s["gap_drop"] = cf["gap_drop"][H]
        cut = np.maximum(nets[H][v], -500.0)
        s["cut_hits"] = int((nets[H][v] < -500.0).sum())
        s.update(summarize(cut, blocks[v], None, None, None, rng=rng, prefix="cut_"))
        s["variant_fee_slip"] = summarize(nets_all[H][v], blocks[v], act[v], None, None, rng=rng,
                                          prefix="v2_")
        vm = v & mid
        if vm.sum() > 5:
            s["secondary_all_7d_hold30_120"] = summarize(nets[H][vm], blocks[vm], act[vm], None, None,
                                                         rng=rng, prefix="sec7d_")
        ws = v & mid & in_sec
        if ws.sum() > 5:
            s["secondary_window"] = summarize(nets[H][ws], blocks[ws], act[ws], None, None,
                                              rng=rng, prefix="sec_")
        seg = {}
        for r in ("sl", "tp", "time", "trail", "flip", "z_exit", "stale"):
            m2 = v & (reason == r)
            if m2.sum() >= 20:
                seg[r] = {"n": int(m2.sum()), "net": float(np.mean(nets[H][m2])),
                          "actual": float(np.mean(act[m2]))}
        s["by_exit_reason"] = seg
        rep["H"][str(H)] = s
        pv_abs[str(H)] = s["p_day_max"]                      # 일 단위 보수적 p(부호·t 중 큰 값)
        pv_exc[str(H)] = s.get("excess_p_day_max", 1.0)      # 빠진 H 도 p=1 로 넣어 m=3 고정
        pv_exc_boot[str(H)] = s.get("excess", {}).get("p_one", 1.0)
    rep["holm_abs"] = holm(pv_abs)
    rep["holm_excess"] = holm(pv_exc)
    rep["holm_excess_boot_reference"] = holm(pv_exc_boot)
    rep["holm_input"] = "excess: max(일 단위 exact 부호검정, t검정 df=n_days-1) — 사전등록 정오표 §C"
    verdict = {}
    for H in H_LIST:
        s = rep["H"][str(H)]
        ex = s.get("excess", {})
        va = s.get("vs_actual", {})
        he = rep["holm_excess"].get(str(H), {})
        ok_exc = bool(he.get("reject")) and ex.get("mean", -1) > 0
        ok_imp = va.get("mean", -1) > 0
        if nblocks < 5:
            state = "보류(일 블록 %d개 < 5)" % nblocks
            cand = False
        else:
            cand = bool(ok_exc and ok_imp)
            state = "후보" if cand else "기각"
        verdict[str(H)] = {"excess_positive_holm": ok_exc,
                           "abs_net_positive_holm": bool(rep["holm_abs"][str(H)]["reject"]) and s["mean"] > 0,
                           "improves_on_actual": bool(ok_imp),
                           "edge_candidate": cand,
                           "status": state,
                           "holm_excess_p_adj": he.get("p_adj")}
    rep["verdict"] = verdict
    blob = json.dumps(rep, ensure_ascii=False, indent=1, default=float)
    with open(a.out + ".json", "w") as f:
        f.write(blob)
    print("wrote %s.json (%d B)" % (a.out, len(blob)))

    fee_mean = float(np.mean(cf["cost_fee"]))
    L = ["# 30m~2h 보유연장 반사실 검증 — 2026-11-20", "",
         "생성 %s · T0 %s · 모집단 %d건(원장 %d − 페어 %d − 클론중복 %d) · 종목 %d · 틱 일자 %d개(%s~)" % (
             rep["generated_at"], rep["t0"], meta["kept"], meta["raw_closed_rows"],
             meta["pair_rows_excluded"], meta["cluster_dups_dropped"], meta["symbols"],
             len(cf["tick_days"]), meta["tick_data_start"]), "",
         "비용 = 원장 fee_bps(건당 %.2f bps) — 원장 net 정의와 동일. 귀무 %d회/건, 블록부트스트랩 %d회(일 블록 %d개), Holm 3검정." % (
             fee_mean, N_NULL, N_BOOT, len(np.unique(blocks))), "",
         "MDE(결과 전 고정): " + json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items() if kk != "null_sd"}
                                        for k, v in mde.items()}, ensure_ascii=False), "",
         "| H | n | net 평균 | 95%CI | 부트 p(참고) | 일단위 p(보수) | p_Holm | vs 실제 | 실제평균 | 귀무초과 | 귀무 p(일단위) | 초과 p_Holm | MDE(초과) | 절단평균 | 절단도달 | 결측 | 틱없음 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for H in H_LIST:
        s = rep["H"][str(H)]
        va, ex = s.get("vs_actual", {}), s.get("excess", {})
        L.append("| %d분 | %d | %+.2f | [%+.2f,%+.2f] | %.4f | %.4f | %.4f | %+.2f | %+.2f | %+.2f | %.4f | %.4f | %.2f | %+.2f | %d | %d | %d |" % (
            H, s["n"], s["mean"], s["ci95"][0], s["ci95"][1], s["p_one"], s["p_day_max"],
            rep["holm_abs"][str(H)]["p_adj"], va.get("mean", float("nan")),
            va.get("actual_mean", float("nan")), ex.get("mean", float("nan")),
            s.get("excess_p_day_max", float("nan")),
            rep["holm_excess"].get(str(H), {}).get("p_adj", float("nan")),
            ex.get("mde_boot", float("nan")), s.get("cut_mean", float("nan")), s["cut_hits"],
            s["gap_drop"], s["no_tick"]))
    L += ["", "−500bps 절단본 CI(주 비용=fee): " + json.dumps(
        {str(H): [round(r, 2) for r in rep["H"][str(H)].get("cut_ci95", [])] for H in H_LIST},
        ensure_ascii=False), "판정: " + json.dumps(verdict, ensure_ascii=False), ""]
    for H in H_LIST:
        s = rep["H"][str(H)]
        L.append("## H=%d분" % H)
        sw = s.get("secondary_window") or {}
        s7 = s.get("secondary_all_7d_hold30_120") or {}
        L.append("- 보조(12h 창·보유 30m~2h): n=%s net=%s CI=%s" % (
            sw.get("sec_n"), round(sw.get("sec_mean", float("nan")), 2),
            [round(x, 2) for x in sw.get("sec_ci95", [])]))
        L.append("- 보조(7일 전체·보유 30m~2h): n=%s net=%s" % (
            s7.get("sec7d_n"), round(s7.get("sec7d_mean", float("nan")), 2)))
        L.append("- fee+slip 변형: net=%+.2f CI=[%+.2f,%+.2f]" % (
            s["variant_fee_slip"]["v2_mean"], s["variant_fee_slip"]["v2_ci95"][0],
            s["variant_fee_slip"]["v2_ci95"][1]))
        L.append("- 청산사유별(net vs 실제): " + json.dumps(s["by_exit_reason"], ensure_ascii=False))
        L.append("")
    with open(a.out + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote %s.md" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
