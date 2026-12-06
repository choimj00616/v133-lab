#!/usr/bin/env python3
"""축 2 (2026-11-15): 손익비(TP/SL·트레일링·보유시간) 오프라인 그리드 서치.

문제: 현재 풀의 청산 구성은 손절이 목표익절의 4배 가까이 된다
(2026-11-15 실측 24 h: sl 44,336 / tp 27,029, sl 평균 -96.7 bps). 랜덤워크에서
목표보다 넓은 손절은 기대값을 음수로 만든다.  그래서 최근 데이터에서

    tp 배율 x sl( = tp 의 비율 ) x 보유시간 배율 x 트레일링

을 격자 탐색해, **아레나와 동일한 비용·청산 모델**(strategies.simulate_series)
로 순기대값이 가장 좋고 손절 비중이 상한 이하인 설정을 찾는다.

2026-11-21 (WP-C, 감사 D5): 격자는 창의 앞부분(EXIT_TUNE_TRAIN_FRAC)에서만 고르고,
고른 설정 하나를 뒷부분에서 다시 채점해 둘 다 통과해야 ``passes`` 다.  창은
evolve 의 자식 홀드아웃보다 앞에서 끝나고(EXIT_TUNE_EXCLUDE_RECENT_HOURS),
evolve 와 같은 15 m/1 h/4 h 문맥을 쓰는 evolve.load_history 로 읽는다.  정책 파일에
``data_end_ms`` 를 남기며, evolve 는 이 표식이 없거나 홀드아웃과 겹치는 정책을
적용하지 않는다.  결과는
``state/exit_policy.json`` 에 쓰이고, evolve.py 가 자식 게놈에 이 정책을 적용한
뒤 리플레이하므로 **아레나 풀에 실제로 반영**된다 (별도 승인 경로 없음:
자식은 여전히 리플레이 하한을 통과해야 채택된다).

실행:
    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/exittune.py --hours 6
    ... --dry-run     # 정책 파일을 쓰지 않고 결과만 출력
"""
import argparse
import json
import logging
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("EVO_BASE", "/opt/v133_evo")

import config  # noqa: E402
import ledger  # noqa: E402
import strategies  # noqa: E402
import v133_bridge  # noqa: E402

POLICY = os.path.join(config.STATE, "exit_policy.json")
REPORT = os.path.join(config.REPORTS, "exit_tune_latest.json")
log = logging.getLogger("exittune")
HIST = {}
FEED = {}


def setup_logging():
    os.makedirs(config.LOGS, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    fh = logging.FileHandler(os.path.join(config.LOGS, "exittune.log"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(sh)


def load_history(hours, symbols=None, end_ms=None):
    """Tick rows exactly as evolve.py replays them (2026-11-21 WP-C, D5).

    The old loader read raw parquet rows without the 15 m / 1 h / 4 h context that
    mtf.py adds, so swing genomes were tuned on a different signal than the one
    evolve replays and the arena trades.  evolve.load_history adds that context,
    applies the liquidation-side correction to pre-fv2 rows, and stops at
    ``end_ms`` so the tuning window ends before evolve's child holdout.
    """
    import evolve
    return evolve.load_history(hours, end_ms=end_ms, symbols=symbols)


def _book_info(hist):
    import evolve
    return evolve.history_book_info(hist)


def tune_window(now_ms=None, hours=6.0):
    """(start_ms, split_ms, end_ms) of the tuning data.

    end   = now - EXIT_TUNE_EXCLUDE_RECENT_HOURS (default: evolve's child holdout,
            EVOLVE_HOURS x EVOLVE_HOLDOUT_FRAC, plus 1 h because evolve runs ~1 h
            after this job), so evolve never scores children on tuning data;
    split = start + EXIT_TUNE_TRAIN_FRAC of the window: the grid is searched on
            [start, split) and the chosen config must also pass on [split, end).
    """
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    holdout_h = float(getattr(config, "EVOLVE_HOURS", 12)) * float(
        getattr(config, "EVOLVE_HOLDOUT_FRAC", 1.0 / 3.0))
    excl = float(getattr(config, "EXIT_TUNE_EXCLUDE_RECENT_HOURS", holdout_h + 1.0))
    end = now_ms - int(excl * 3600e3)
    start = end - int(float(hours) * 3600e3)
    frac = float(getattr(config, "EXIT_TUNE_TRAIN_FRAC", 0.6))
    split = start + int(frac * (end - start))
    return start, split, end


def variants(p, family):
    """The exit grid as (name, params) pairs — tp/sl/hold/trail only."""
    g = config.EXIT_TUNE_GRID
    base_tp = float(p.get("tp") or 45.0)
    base_sl = float(p.get("sl") or 40.0)
    base_hold = float(p.get("hold") or 300.0)
    out = []
    for tp_mult in g["tp_mult"]:
        for sl_ratio in g["sl_ratio"]:
            for hold_mult in g["hold_mult"]:
                for trail in g["trail"]:
                    q = dict(p)
                    tp = base_tp * tp_mult
                    q["tp"] = round(tp, 2)
                    q["sl"] = round(tp * sl_ratio, 2)
                    q["hold"] = int(max(60, round(base_hold * hold_mult)))
                    q["trail"] = int(trail)
                    if trail:
                        q["trail_give"] = round(tp * g["trail_frac"][0], 2)
                    out.append(q)
    return out


def score_config(rows_by_sym, family, params, max_syms=8, t_from=None, t_to=None,
                 close_before=None):
    """Aggregate net bps + exit mix of one exit config across a few symbols.

    Only trades that OPEN in [t_from, t_to) count (time split, D5); the replay
    itself runs over all rows so indicator state is warm.  Positions still open at
    the end are marked to the last row when the simulator supports it.
    """
    import evolve
    kw = evolve.series_sim_kwargs()
    nets, reasons = [], []
    for sym, rows in list(rows_by_sym.items())[:max_syms]:
        if not strategies.scope_ok(params.get("scope", "all"), sym):
            continue
        try:
            trades = strategies.simulate_series(rows, family, params, sym, **kw)
        except Exception:
            continue
        for t in trades:
            o = float(t.get("ts_open") or 0)
            if t_from is not None and o < t_from:
                continue
            if t_to is not None and o >= t_to:
                continue
            # review minor 6: purge - a train trade whose exit lies after the split
            # would read validation-period prices
            if close_before is not None and float(t.get("ts_close") or 0) >= close_before:
                continue
            nets.append(t["net_bps"])
            reasons.append(t["exit_reason"])
    if not nets:
        return None
    a = np.asarray(nets, dtype=np.float64)
    n = a.size
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    sl_share = reasons.count("sl") / float(n)
    return {"trades": n, "net_bps": round(mean, 2),
            "median_bps": round(float(np.median(a)), 2),
            "tstat": round(mean / (sd / np.sqrt(n)), 2) if sd > 0 else 0.0,
            "sl_share": round(sl_share, 3),
            "tp_share": round(reasons.count("tp") / float(n), 3),
            "time_share": round(reasons.count("time") / float(n), 3)}


def _passes(m, min_trades):
    return bool(m and m["trades"] >= min_trades
                and m["sl_share"] <= config.EXIT_TUNE_MAX_SL_SHARE
                and m["net_bps"] >= config.EXIT_TUNE_MIN_NET_BPS)


def tune_genome(job):
    """Grid one genome over the exit settings on the TRAIN part of the window, then
    re-score the single chosen config on the later VALIDATION part (D5).

    ``passes`` needs both: the grid winner is a max over 96 configs and its train
    score is optimistic by construction; only the untouched later part can confirm
    it.  job = (name, family, params, syms[, (start, split, end)]).
    """
    name, family, params, syms = job[:4]
    bounds = job[4] if len(job) > 4 else (None, None, None)
    _start, split, end = bounds
    rows_by_sym = {s: HIST[s] for s in syms if s in HIST}
    if not rows_by_sym:
        return None
    base = score_config(rows_by_sym, family, params, t_to=split, close_before=split)
    best = None
    for i, q in enumerate(variants(params, family)):
        m = score_config(rows_by_sym, family, q, t_to=split, close_before=split)
        if not m:
            continue
        if m["trades"] < 10:
            continue
        ok = _passes(m, 10)
        cand = (m["net_bps"] if ok else m["net_bps"] - 50.0, i, q, m, ok)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        return None
    _s, i, q, m, ok_train = best
    val = None
    ok_val = False
    if split is not None:
        val = score_config(rows_by_sym, family, q, t_from=split, t_to=end)
        ok_val = _passes(val, int(getattr(config, "EXIT_TUNE_MIN_VAL_TRADES", 5)))
    return {"name": name, "family": family, "base": base, "variant": i,
            "tp": q["tp"], "sl": q["sl"], "hold": q["hold"], "trail": q["trail"],
            "trail_give": q.get("trail_give"), "metrics": m, "validation": val,
            "passes_train": bool(ok_train), "passes_validation": bool(ok_val),
            "passes": bool(ok_train and ok_val)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--sample", type=int, default=config.EXIT_TUNE_SAMPLE)
    ap.add_argument("--workers", type=int, default=config.DISCOVER_WORKERS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    setup_logging()
    config.ensure_dirs()
    ledger.init()
    strategies.load_plugins()
    t0 = time.time()
    # 2026-11-21 (WP-C, D5): tune on [start, split), validate on [split, end); the
    # window ends before the part of the replay window evolve scores children on.
    w_start, w_split, w_end = tune_window(hours=args.hours)

    # genomes worth tuning: the ones with real 72 h volume, one per family first
    con = ledger.connect()
    cutoff = int(w_end - 72 * 3600 * 1000)
    rows = con.execute(
        """SELECT strategy, COUNT(*) n, AVG(net_bps) e
           FROM trades WHERE ts_close >= ? AND ts_close < ? GROUP BY strategy HAVING n >= 20
           ORDER BY e DESC""", (cutoff, w_end)).fetchall()
    con.close()
    live = {s["name"]: s for s in ledger.load_strategies(("active", "candidate"))}
    picks, by_fam = [], defaultdict(int)
    for r in rows:
        s = live.get(r["strategy"])
        if not s or s["family"] in strategies.PAIR_FAMILIES:
            continue
        if by_fam[s["family"]] >= 3:
            continue
        by_fam[s["family"]] += 1
        picks.append(s)
        if len(picks) >= args.sample:
            break
    if not picks:
        log.warning("no strategy with >= 20 trades in 72 h to tune")
        return 1
    log.info("tuning %d genomes over %.0f h of ticks (%d families)",
             len(picks), args.hours, len(by_fam))

    syms = []
    con = ledger.connect()
    for r in con.execute("SELECT symbol, COUNT(*) n FROM trades WHERE ts_close >= ? "
                         "AND ts_close < ? GROUP BY symbol ORDER BY n DESC LIMIT 10",
                         (cutoff, w_end)):
        syms.append(r["symbol"])
    con.close()
    global HIST
    HIST = load_history(args.hours, symbols=set(syms), end_ms=w_end)
    if not HIST:
        log.warning("no history rows")
        return 1
    log.info("history: %d symbols, %d rows", len(HIST), sum(len(v) for v in HIST.values()))
    feed_hist, feed_info = {}, {}
    try:
        # the tuning window ends EXIT_TUNE_EXCLUDE_RECENT_HOURS ago: read enough feed
        feed_h = (time.time() * 1000 - w_start) / 3600e3 + 0.5
        feed_hist, feed_info = v133_bridge.load_history_index(feed_h)
        strategies.set_feed_history(feed_hist, v133_bridge.resolve)
        log.info("feed history: %d cycles over %.1f h", feed_info.get("cycles", 0),
                 feed_info.get("span_hours", 0.0))
        try:
            import evolve as _evolve
            feed_info = dict(feed_info or {})
            feed_info["vt_mix"] = _evolve.feed_vt_mix(feed_h)
        except Exception:                               # noqa: BLE001
            pass
    except Exception as exc:
        log.warning("feed history unavailable: %r", exc)

    jobs = [(s["name"], s["family"], s["params"], syms, (w_start, w_split, w_end))
            for s in picks]
    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:
        ctx = multiprocessing.get_context()
    results = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=ctx) as ex:
        for r in ex.map(tune_genome, jobs):
            if r:
                results.append(r)
    results.sort(key=lambda r: -(r["metrics"]["net_bps"]))
    for r in results[:10]:
        b = r["base"] or {}
        log.info("  %-28s tp %5.0f sl %5.0f hold %5d | net %+6.2f (base %+6.2f) "
                 "sl %2.0f%% t %+5.2f n %d %s",
                 r["name"], r["tp"], r["sl"], r["hold"], r["metrics"]["net_bps"],
                 b.get("net_bps", 0.0), 100 * r["metrics"]["sl_share"],
                 r["metrics"]["tstat"], r["metrics"]["trades"],
                 "PASS" if r["passes"] else ("train-only" if r.get("passes_train") else ""))

    # ---- policy: median of the passing configs, per family then global
    fam_cfg = defaultdict(list)
    for r in results:
        if r["passes"]:
            fam_cfg[r["family"]].append(r)
    policy = {"at": datetime.now(timezone.utc).isoformat(), "hours": args.hours,
              # data_end_ms: evolve.plan_holdout refuses a policy without it or one
              # whose data reaches into the child holdout
              "split": "time", "mtf_context": True,
              "feed_vt_mix": (feed_info or {}).get("vt_mix"),
              "book": _book_info(HIST),
              "data_start_ms": int(w_start), "split_ms": int(w_split),
              "data_end_ms": int(w_end),
              "grid": config.EXIT_TUNE_GRID,
              "by_family": {}, "global": None,
              "evidence": [{"name": r["name"], "family": r["family"], "tp": r["tp"],
                            "sl": r["sl"], "hold": r["hold"], "trail": r["trail"],
                            "net_bps": r["metrics"]["net_bps"],
                            "sl_share": r["metrics"]["sl_share"],
                            "base_net_bps": (r["base"] or {}).get("net_bps"),
                            "base_sl_share": (r["base"] or {}).get("sl_share"),
                            "val_trades": (r.get("validation") or {}).get("trades"),
                            "val_net_bps": (r.get("validation") or {}).get("net_bps"),
                            "val_sl_share": (r.get("validation") or {}).get("sl_share"),
                            "passes_train": r.get("passes_train"),
                            "passes": r["passes"]} for r in results]}

    def summarise(group):
        if not group:
            return None
        tp = [r["tp"] for r in group]
        sl = [r["sl"] for r in group]
        hold = [r["hold"] for r in group]
        return {"n": len(group), "tp_median": round(float(np.median(tp)), 2),
                "sl_median": round(float(np.median(sl)), 2),
                "hold_median": int(np.median(hold)),
                "sl_to_tp": round(float(np.median(sl)) / max(1e-9, float(np.median(tp))), 3),
                "net_median_bps": round(float(np.median([r["metrics"]["net_bps"]
                                                        for r in group])), 2),
                "sl_share_median": round(float(np.median([r["metrics"]["sl_share"]
                                                         for r in group])), 3)}

    for fam, group in fam_cfg.items():
        policy["by_family"][fam] = summarise(group)
    all_pass = [r for r in results if r["passes"]]
    policy["global"] = summarise(all_pass)
    policy["tuned"] = len(results)
    policy["passing"] = len(all_pass)
    policy["sl_share_pool"] = {
        "before": round(float(np.mean([r["base"]["sl_share"] for r in results
                                       if r["base"]])), 3) if results else None,
        "after": round(float(np.mean([r["metrics"]["sl_share"] for r in results])), 3)
        if results else None,
    }
    log.info("passing configs: %d/%d | pool sl share %.2f -> %.2f | global sl/tp %s",
             len(all_pass), len(results),
             (policy["sl_share_pool"]["before"] or 0.0) * 100,
             (policy["sl_share_pool"]["after"] or 0.0) * 100,
             (policy["global"] or {}).get("sl_to_tp"))
    policy["duration_s"] = round(time.time() - t0, 1)
    os.makedirs(config.STATE, exist_ok=True)
    if not args.dry_run:
        tmp = POLICY + ".tmp"
        with open(tmp, "w") as f:
            json.dump(policy, f, separators=(",", ":"), default=float)
        os.replace(tmp, POLICY)
        with open(REPORT, "w") as f:
            json.dump(policy, f, indent=1, default=float)
        ledger.log_event("exittune", "exit policy written: %d/%d configs pass, "
                         "sl/tp %.2f" % (len(all_pass), len(results),
                                         (policy["global"] or {}).get("sl_to_tp") or 0.0))
    else:
        print(json.dumps(policy["global"], default=float))
    log.info("exittune done in %.1fs", policy["duration_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
