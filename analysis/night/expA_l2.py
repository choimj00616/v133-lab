"""실험 A — l2rec 1초 호가로 실제 체결 비용을 실측한다 (읽기 전용, src/ 무변경).

질문: 백테스트/아레나가 쓰는 테이커 6.5 bps/side(왕복 13)와 메이커 가정이 실제와 얼마나 다른가.
측정:
  · 스프레드(중앙·p90·평균) bps, 터치/10단 깊이 USD, 시간대(UTC)별 스프레드
  · 테이커: 명목 100/1k/10k USD의 book-walk 비용(중앙·p90) + 수수료 5.5 bps = 실효 bps
  · 메이커: 패시브 체결확률 p_fill(호라이즌 60/300/900/3600초), 체결 조건부 역선택,
    미체결 fallback, 실효 비용 cost_spec / cost_shortfall
  · 호가 갱신률(초당 터치 가격 변경 비율) — 큐 대기 가정의 타당성
사용: python expA_l2.py [--symbols BTC,ETH] [--out /opt/v133_evo/reports]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/opt/v133_evo/src")
from mh import fillmodel as FM  # noqa: E402

H2_MS = 1794787200000                 # 2026-11-16 00:00 UTC — H2 봉인(비용 측정도 이전만)
MAKER_FEE = FM.MAKER_FEE_BPS          # 2.0
TAKER_FEE = FM.TAKER_FEE_BPS          # 5.5
LEVELS = FM.LEVELS


def _st(x):
    return FM._stats(x)


def spread_block(g, hours=None):
    """스프레드 bps / 터치·10단 깊이 (ok 행만)."""
    m = g["ok"] & np.isfinite(g["bid"]) & np.isfinite(g["ask"]) & (g["ask"] > g["bid"])
    mid = np.where(m, (g["bid"] + g["ask"]) / 2, np.nan)
    sp = np.where(m, (g["ask"] - g["bid"]) / mid * 1e4, np.nan)
    touch = np.where(m, (g["bp0"] * g["bq0"] + g["ap0"] * g["aq0"]) / 2, np.nan)
    d10 = np.zeros_like(mid)
    for i in range(LEVELS):
        d10 += np.nan_to_num(g[f"bp{i}"] * g[f"bq{i}"]) + np.nan_to_num(g[f"ap{i}"] * g[f"aq{i}"])
    d10 = np.where(m, d10 / 2, np.nan)
    tsb = g["t0"] + np.arange(g["n"]) * 1000
    hr_b = ((tsb // 3_600_000))
    sp_mean, sp_ci = block_boot_ci(sp, hr_b)
    out = {"rows_ok": int(m.sum()), "spread_bps_boot": {"mean": sp_mean, "ci95": sp_ci},
           "spread_bps": _st(sp),
           "touch_usd": _st(touch), "depth10_usd": _st(d10)}
    # 시간대별(UTC) 스프레드 중앙값
    ts = g["t0"] + np.arange(g["n"]) * 1000
    hr = ((ts // 3_600_000) % 24)[m]
    if len(hr):
        s = pd.Series(sp[m])
        out["spread_by_hour"] = {int(h): float(v) for h, v in s.groupby(hr).median().items()}
    # 터치 가격 갱신률 (초당)
    prev_bid = np.roll(g["bid"], 1)
    prev_ask = np.roll(g["ask"], 1)
    chg = m & ((g["bid"] != prev_bid) | (g["ask"] != prev_ask))
    out["touch_change_per_s"] = float(chg.sum() / max(1, m.sum()))
    return out


def block_boot_ci(x, hours, n=400, seed=0):
    """1시간 블록 부트스트랩 평균 CI (1초 표본 자기상관 대응)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x": x, "h": hours}).dropna()
    if df.empty:
        return None, None
    g = df.groupby("h")["x"].mean()
    v = g.to_numpy()
    if len(v) < 5:
        return float(np.mean(v)), (None, None)
    means = [float(np.mean(rng.choice(v, size=len(v), replace=True))) for _ in range(n)]
    return float(np.mean(v)), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def taker_block(g, notionals=(100.0, 1_000.0, 10_000.0), stride=5):
    m = g["ok"] & np.isfinite(g["bid"]) & np.isfinite(g["ask"])
    idx = np.nonzero(m)[0][::stride]
    if not len(idx):
        return {}
    mid = (g["bid"][idx] + g["ask"][idx]) / 2
    out = {}
    for side in ("buy", "sell"):
        ts = "buy" if side == "buy" else "sell"
        px, qty = FM._side_arrays(g, ts, rows=idx)
        for N in notionals:
            c, exh = FM.walk_cost(px, qty, mid, float(N), ts)
            out[f"{side}_{int(N)}"] = {**_st(c), "exhausted_frac": float(exh.mean()),
                                       "eff_bps_median": float(np.nanmedian(c) + TAKER_FEE)}
    return out


def maker_block(g, horizons=(60, 300, 900, 3600), notional=100.0):
    out = {}
    for H in horizons:
        stride = max(1, min(400, int(round(200_000 / max(H, 1)))))
        s = FM._valid_starts(g, H, stride)
        if not len(s):
            out[str(H)] = {"n_starts": 0}
            continue
        parts = {sd: FM._simulate(g, s, float(notional), H, sd) for sd in ("buy", "sell")}
        frac = np.concatenate([parts[sd][0] for sd in parts])
        adv = np.concatenate([parts[sd][1] for sd in parts])
        dnf = np.concatenate([parts[sd][2] for sd in parts])
        tl = np.concatenate([parts[sd][3] for sd in parts])
        sf = np.concatenate([parts[sd][4] for sd in parts])
        p = float(frac.mean())
        adverse = FM._wmean(adv, frac)
        drift_nf = FM._wmean(dnf, 1 - frac)
        taker_fb = FM._wmean(tl, 1 - frac) or float(np.nanmean(tl))
        spec = MAKER_FEE + max(adverse or 0.0, 0.0) + (1 - p) * (taker_fb + max(drift_nf or 0.0, 0.0))
        out[str(H)] = {"n_starts": int(len(s)), "p_fill": p,
                       "p_fill_buy": float(parts["buy"][0].mean()),
                       "p_fill_sell": float(parts["sell"][0].mean()),
                       "full_fill_frac": float((frac >= 0.999).mean()),
                       "adverse_bps": adverse, "nonfill_drift_bps": drift_nf,
                       "taker_fallback_bps": taker_fb,
                       "cost_spec_bps": float(spec),
                       "cost_shortfall_bps": float(np.nanmean(sf)),
                       "cost_bps": float(max(spec, float(np.nanmean(sf)), FM.MIN_COST_BPS))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="")
    ap.add_argument("--out", default="/opt/v133_evo/reports")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    args = ap.parse_args()
    syms = [s.strip() for s in args.symbols.split(",") if s.strip()] or FM.symbols()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "n_symbols": len(syms),
           "assumptions": {"taker_fee_bps": TAKER_FEE, "maker_fee_bps": MAKER_FEE,
                           "panel_taker_cost_bps_side": 6.5},
           "symbols": {}}
    for sym in syms:
        t0 = time.time()
        try:
            df = FM.load(sym, window_days=7)
            g = FM.grid(df)
            if g is not None:
                ts_all = g["t0"] + np.arange(g["n"]) * 1000
                g["ok"] = g["ok"] & (ts_all < H2_MS)      # H2 봉인: 비용 측정도 11-16 00:00 UTC 이전만
            if g is None or not g["ok"].any():
                res["symbols"][sym] = {"error": "no data"}
                continue
            days = float(g["ok"].sum()) / 86400.0
            blk = {"days": round(days, 3), "n_rows": int(g["n"]),
                   "price_median": float(np.nanmedian(g["bid"][g["ok"]]))}
            blk["spread"] = spread_block(g)
            blk["taker"] = taker_block(g)
            blk["maker"] = maker_block(g)
            res["symbols"][sym] = blk
            print(f"{sym}: {blk['days']:.2f}d spread={blk['spread']['spread_bps']['median']:.2f}bps "
                  f"maker60={blk['maker'].get('60',{}).get('cost_bps')} "
                  f"({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            res["symbols"][sym] = {"error": f"{type(e).__name__}: {e}"}
            print(f"{sym}: ERROR {e}", flush=True)

    # ---- 집계
    ok = {s: b for s, b in res["symbols"].items() if "error" not in b}
    if ok:
        sp = np.array([b["spread"]["spread_bps"]["median"] for b in ok.values()])
        sp90 = np.array([b["spread"]["spread_bps"]["p90"] for b in ok.values()])
        tk = np.array([b["taker"]["buy_100"]["median"] for b in ok.values()])
        tk_eff = np.array([b["taker"]["buy_100"]["eff_bps_median"] for b in ok.values()])
        m60 = np.array([b["maker"]["60"]["cost_bps"] for b in ok.values()
                        if b["maker"].get("60", {}).get("cost_bps") is not None])
        pf60 = np.array([b["maker"]["60"]["p_fill"] for b in ok.values()
                         if b["maker"].get("60", {}).get("p_fill") is not None])
        m300 = np.array([b["maker"]["300"]["cost_bps"] for b in ok.values()
                         if b["maker"].get("300", {}).get("cost_bps") is not None])
        m3600 = np.array([b["maker"]["3600"]["cost_bps"] for b in ok.values()
                          if b["maker"].get("3600", {}).get("cost_bps") is not None])
        res["summary"] = {
            "spread_bps_median_across_names": {"median": float(np.median(sp)), "p10": float(np.percentile(sp, 10)),
                                              "p90": float(np.percentile(sp, 90))},
            "taker_walk_bps_100usd_vs_mid": {"median": float(np.median(tk)),
                                             "p90": float(np.percentile(sp90, 90))},
            "taker_eff_bps_side_100usd_incl_fee": {"median": float(np.median(tk_eff)),
                                                   "p10": float(np.percentile(tk_eff, 10)),
                                                   "p90": float(np.percentile(tk_eff, 90))},
            "maker_cost_bps_60s": _st(m60), "maker_cost_bps_300s": _st(m300),
            "maker_cost_bps_3600s": _st(m3600), "maker_p_fill_60s": _st(pf60),
            "days_median": float(np.median([b["days"] for b in ok.values()])),
        }
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expA_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js)

    # ---- 마크다운
    md = [f"# 실험 A — L2 실측 체결비용 ({res['generated']})", ""]
    md.append(f"- 표본: {len(ok)}종, 중앙 {res.get('summary',{}).get('days_median',0):.2f}일 (1초 호가 10단)")
    md.append("- 가정: 테이커 수수료 5.5 bps, 메이커 수수료 2.0 bps(편도), 패널 기본 6.5 bps/side")
    md.append("")
    md.append("| 종목 | 일수 | 스프레드 중앙(bps) | 스프레드 p90 | 터치(USD) | 10단(USD) | 테이커100$ 중앙(bps) |有效率 | p_fill60 | maker60 | maker300 | maker3600 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sym, b in ok.items():
        s = b["spread"]
        mk = b["maker"]
        md.append("| {} | {:.2f} | {:.2f} | {:.1f} | {:,.0f} | {:,.0f} | {:.2f} | {:.2f} | {} | {} | {} | {} |".format(
            sym, b["days"], s["spread_bps"]["median"], s["spread_bps"]["p90"],
            s["touch_usd"]["median"] or 0, s["depth10_usd"]["median"] or 0,
            b["taker"]["buy_100"]["median"], b["taker"]["buy_100"]["eff_bps_median"],
            f"{mk['60']['p_fill']:.2f}" if mk.get("60", {}).get("p_fill") is not None else "-",
            f"{mk['60']['cost_bps']:.2f}" if mk.get("60", {}).get("cost_bps") is not None else "-",
            f"{mk['300']['cost_bps']:.2f}" if mk.get("300", {}).get("cost_bps") is not None else "-",
            f"{mk['3600']['cost_bps']:.2f}" if mk.get("3600", {}).get("cost_bps") is not None else "-"))
    if "summary" in res:
        s = res["summary"]
        md += ["", "## 집계", "",
               f"- 스프레드 중앙값(종목별 중앙의 중앙): **{s['spread_bps_median_across_names']['median']:.2f} bps** "
               f"(p10 {s['spread_bps_median_across_names']['p10']:.2f} / p90 {s['spread_bps_median_across_names']['p90']:.2f})",
               f"- 테이커 100 USD book-walk(수수료 전, 중앙): {s['taker_walk_bps_100usd_vs_mid']['median']:.2f} bps "
               f"→ 수수료 포함 실효 **{s['taker_eff_bps_side_100usd_incl_fee']['median']:.2f} bps/side** "
               f"(패널 가정 6.5)",
               f"- 메이커 실효(60s 체결창): 중앙 {s['maker_cost_bps_60s']['median']:.2f} bps/side, "
               f"p_fill {s['maker_p_fill_60s']['median']:.2f}",
               f"- 메이커 실효(300s): {s['maker_cost_bps_300s']['median']:.2f} / (3600s): {s['maker_cost_bps_3600s']['median']:.2f} bps/side"]
    mp = os.path.join(args.out, f"night_expA_{args.tag}.md")
    with open(mp, "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote", mp)


if __name__ == "__main__":
    main()
