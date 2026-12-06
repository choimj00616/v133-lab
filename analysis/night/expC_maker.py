"""실험 C — 아레나 전략을 '메이커/부분 메이커 체결' 가정에서 재평가 (읽기 전용).

① 아레나 원장(arena.sqlite)에서 전략별 gross/fee/slip/net bps 와 손익분기 비용을 낸다.
   H2(2026-11-16 00:00 UTC) 이후 거래는 라벨 누수를 막기 위해 제외.
② L2가 있는 20종에 한해, 실제 진입 시각에 터치 패시브 주문을 놓았을 때의 체결률·역선택·
   fallback 비용을 1초 호가로 측정(fillmodel._simulate 재사용, 보수적 관통 체결).
③ 4h 결정 → 1시간 실행 창의 5m 체결 타이밍: 시각 고정 규칙(즉시/30분/TWAP 1h)만 실현 가능 알파로 본다
   (최선·최악 체결가는 오라클 참고치로만 표기).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/v133_evo/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mh import fillmodel as FM  # noqa: E402
import harness as H  # noqa: E402

ARENA = "/opt/v133_evo/db/arena.sqlite"
H2_MS = 1794787200000
START_MS = 1794816000000 - 86400000 * 2      # 최근 2일(11-14 09:00 KST)부터


def arena_table():
    import sqlite3
    con = sqlite3.connect(f"file:{ARENA}?mode=ro", uri=True)
    q = ("select strategy, symbol, side, ts_open, ts_close, entry_px, exit_px, gross_bps, fee_bps, "
         "slip_bps, net_bps, net_usd, hold_sec, notional_usd, exit_reason, generation "
         "from trades where ts_close < ? and ts_close > ?")
    df = pd.read_sql(q, con, params=(H2_MS, START_MS))
    con.close()
    return df


def family_of(name):
    n = name.lower()
    for key in ("swing_atr", "v133_swing_mtf", "v133_swing", "v133seq", "v133_seq", "v133swmtf",
                "v133and", "v133q", "v133sum", "cx_", "ext_src", "whale", "liq_fade", "pair"):
        if key in n:
            return key
    return "other"


def part1(df):
    df = df.copy()
    df["family"] = df["strategy"].map(family_of)
    rows = []
    for fam, g in df.groupby("family"):
        if len(g) < 20:
            continue
        fee = g["fee_bps"].astype(float)
        slip = g["slip_bps"].astype(float)
        cost = fee + slip
        gross = g["gross_bps"].astype(float)
        rows.append({"family": fam, "n": int(len(g)),
                     "gross_bps": float(gross.mean()), "cost_bps": float(cost.mean()),
                     "fee_bps": float(fee.mean()), "slip_bps": float(slip.mean()),
                     "net_bps": float(g["net_bps"].astype(float).mean()),
                     "net_usd": float(g["net_usd"].astype(float).sum()),
                     "breakeven_cost_bps": float(gross.mean()),
                     "share_gross_pos": float((gross > 0).mean()),
                     "hold_sec_median": float(g["hold_sec"].median()) if "hold_sec" in g else None})
    rows.sort(key=lambda r: -r["n"])
    tot = {"n": int(len(df)), "gross_bps": float(df["gross_bps"].astype(float).mean()),
           "cost_bps": float((df["fee_bps"].astype(float) + df["slip_bps"].astype(float)).mean()),
           "net_bps": float(df["net_bps"].astype(float).mean()),
           "net_usd": float(df["net_usd"].astype(float).sum()),
           "breakeven_cost_bps": float(df["gross_bps"].astype(float).mean()),
           "share_gross_pos": float((df["gross_bps"].astype(float) > 0).mean())}
    return rows, tot


def part2_maker(df, horizons=(30, 60, 180), max_symbols=20):
    """L2 1초로 실제 진입 시점의 패시브 체결 시뮬레이션 (거래 표본 그대로)."""
    syms = [s for s in FM.symbols()][:max_symbols]
    out = []
    for sym in syms:
        sub = df[df["symbol"] == sym].sort_values("ts_open")
        if len(sub) < 10:
            continue
        try:
            g = FM.grid(FM.load(sym, window_days=7))
            if g is None:
                continue
            t0 = g["t0"]
            idx = ((sub["ts_open"].astype(np.int64) - t0) // 1000).to_numpy()
            ok = (idx >= 0) & (idx < g["n"]) & g["ok"][np.clip(idx, 0, g["n"] - 1)]
            idx = idx[ok]
            raw_side = sub["side"].to_numpy()[ok]
            sides = np.where(pd.to_numeric(pd.Series(raw_side), errors="coerce") > 0, "buy", "sell")
            gross = sub["gross_bps"].astype(float).to_numpy()[ok]
            if len(idx) < 10:
                continue
            for H in horizons:
                res = {}
                for sd in ("buy", "sell"):
                    m = sides == sd if sd in ("buy", "sell") else np.ones(len(idx), bool)
                    if m.sum() < 5:
                        continue
                    frac, adv, dnf, tl, sf = FM._simulate(g, idx[m], 100.0, H, sd)
                    res[sd] = {"n": int(m.sum()), "p_fill": float(frac.mean()),
                               "adverse": float(FM._wmean(adv, frac) or 0.0),
                               "nonfill_drift": float(FM._wmean(dnf, 1 - frac) or 0.0),
                               "taker_fb": float(FM._wmean(tl, 1 - frac) or FM.TAKER_FLOOR_BPS),
                               "shortfall": float(np.nanmean(sf))}
                if not res:
                    continue
                n = sum(v["n"] for v in res.values())
                pf = np.average([v["p_fill"] for v in res.values()], weights=[v["n"] for v in res.values()])
                adv = np.average([v["adverse"] for v in res.values()], weights=[v["n"] for v in res.values()])
                dnf = np.average([v["nonfill_drift"] for v in res.values()], weights=[v["n"] for v in res.values()])
                fb = np.average([v["taker_fb"] for v in res.values()], weights=[v["n"] for v in res.values()])
                short = np.average([v["shortfall"] for v in res.values()], weights=[v["n"] for v in res.values()])
                spec = FM.MAKER_FEE_BPS + max(adv, 0.0) + (1 - pf) * (fb + max(dnf, 0.0))
                out.append({"symbol": sym, "horizon_s": H, "n": int(n), "p_fill": float(pf),
                            "adverse_bps": float(adv), "nonfill_drift_bps": float(dnf),
                            "taker_fallback_bps": float(fb), "cost_spec_bps": float(spec),
                            "cost_shortfall_bps": float(short),
                            "cost_bps": float(max(spec, short, FM.MIN_COST_BPS)),
                            "gross_bps_mean": float(gross.mean())})
        except Exception as e:  # noqa: BLE001
            out.append({"symbol": sym, "error": f"{type(e).__name__}: {e}"})
    return out


def part2_summary(rows, horizons=(30, 60, 180)):
    out = {}
    ok = [r for r in rows if "error" not in r]
    for H in horizons:
        sub = [r for r in ok if r["horizon_s"] == H]
        if not sub:
            continue
        w = np.array([r["n"] for r in sub], float)
        out[str(H)] = {
            "n_obs": int(w.sum()), "n_symbols": len(sub),
            "p_fill": float(np.average([r["p_fill"] for r in sub], weights=w)),
            "cost_bps": float(np.average([r["cost_bps"] for r in sub], weights=w)),
            "cost_spec_bps": float(np.average([r["cost_spec_bps"] for r in sub], weights=w)),
            "adverse_bps": float(np.average([r["adverse_bps"] for r in sub], weights=w)),
            "gross_bps": float(np.average([r["gross_bps_mean"] for r in sub], weights=w))}
    return out


def part3_overlay():
    """4h 결정 → 1시간 실행 창에서 5m 체결 타이밍 비교(실현 가능 규칙만)."""
    p = H.P("5m")
    p4 = H.P("4h")
    xret5 = np.nan_to_num(p.xret)
    bpd5 = p.bpd
    res = {"n_windows": 0, "rules": {}}
    exec_ms = 3_600_000
    ts4 = p4.ts
    # 4h 바 종료시각 + 1h 창 = 5m 12봉
    idx5 = np.searchsorted(p.ts, ts4, "left")
    diffs = {}
    for j, i0 in enumerate(idx5):
        if i0 + 13 >= p.T:
            continue
        win = slice(i0, i0 + 12)                       # 실행 창의 5m 봉 12개(첫 봉 종가가 즉시 체결가)
        px = p.xpx[win]
        if not np.isfinite(px[:, p.btc]).all():
            continue
        base = px[0, p.btc]
        r = px[:, p.btc] / base - 1.0
        diffs.setdefault("immediate_vs_hour_end", []).append(float(r[-1] * 1e4))
        diffs.setdefault("first_half_avg_vs_hour_end", []).append(float((np.nanmean(r[:6]) - r[-1]) * 1e4))
        diffs.setdefault("twap_1h_vs_hour_end", []).append(float((np.nanmean(r) - r[-1]) * 1e4))
        diffs.setdefault("intrahour_range", []).append(float((np.nanmax(r) - np.nanmin(r)) * 1e4))
    for k, v in diffs.items():
        v = np.array(v)
        res["rules"][k] = {"mean_bps": float(v.mean()), "median_bps": float(np.median(v)),
                           "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                           "n": int(len(v))}
    res["n_windows"] = len(diffs.get("immediate_vs_hour_end", []))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/opt/v133_evo/reports")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--skip-maker", action="store_true")
    ap.add_argument("--skip-overlay", action="store_true")
    args = ap.parse_args()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "h2_sealed_after_ms": H2_MS}
    df = arena_table()
    print("trades", len(df), df["ts_close"].min(), df["ts_close"].max(), flush=True)
    fam, tot = part1(df)
    res["arena_families"] = fam
    res["arena_total"] = tot
    print("total gross=%.2f cost=%.2f net=%.2f" % (tot["gross_bps"], tot["cost_bps"], tot["net_bps"]), flush=True)
    if not args.skip_maker:
        m = part2_maker(df)
        res["maker_by_symbol"] = m
        res["maker_summary"] = part2_summary(m)
        print("maker summary", json.dumps(res["maker_summary"], ensure_ascii=False), flush=True)
    if not args.skip_overlay:
        res["overlay"] = part3_overlay()
        print("overlay", json.dumps(res["overlay"]["rules"], ensure_ascii=False)[:400], flush=True)
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expC_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
