"""실험 E1 — 돈치안 집중 배터리: 롱온리/롱숏 × 룰백 × 유니버스 × 비용 × 연도별.

목적: 사용자의 "돈치안이 효과 있었다" 기억이 성립할 수 있는 **조건의 지도**를 만든다.
  · 방향: 롱온리 / 롱숏
  · 룰백 N: 24·72·168·336·720h (청산은 N/2 터틀 채널)
  · 유니버스: PIT 상위 10 / 50 / 150
  · 비용: 6.5(테이커)·4.2(L2 메이커 실측 평균)·13(스트레스) bps/side
  · 보고: IS 전체 SR·알파 t + **연도별 SR** + 롱/숏 기여 + 회전
시행 수: 2 × 5 × 3 = 30 구성/TF (비용은 시나리오, 선택 아님).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import expE_channels as E

OUT = "/opt/v133_evo/reports"
NH = (24, 72, 168, 336, 720)
UNIVS = (10, 50, 150)
COSTS = (6.5, 4.2, 13.0)


def yearly_sr(s, p, lo, hi):
    x = np.asarray(s["net"][lo:hi], float)
    y = H.daily(x, p.bpd, p.ts[lo:hi])
    idx = pd.to_datetime((np.asarray(p.ts[lo:hi])[::max(1, p.bpd)][:len(y)]), unit="ms")
    ser = pd.Series(y, index=idx)
    out = {}
    for yr, g in ser.groupby(ser.index.year):
        if len(g) > 20 and g.std() > 0:
            out[int(yr)] = float(g.mean() / g.std() * np.sqrt(365.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()
    p = H.P(args.tf)
    is0, is1, ho0, ho1 = p.regions(1680.0, min_names=10)
    xr, fd = np.nan_to_num(p.xret), np.nan_to_num(p.fund)
    logc = np.log(np.where(p.close > 0, p.close.astype(np.float64), np.nan))
    rows = []
    cache = {}
    for Nh in NH:
        N = p.bars(Nh)
        if N > p.T // 5:
            continue
        ch = E.build_state(p, "donchian", N, logc, cache)
        st_ls = E.state_machine(ch["entry_L"], ch["entry_S"], ch["turtle_L"], ch["turtle_S"])
        st_lo = np.maximum(st_ls, 0)                       # 롱온리(숏 신호는 관망)
        for mode, st in (("long_only", st_lo), ("long_short", st_ls)):
            for top in UNIVS:
                U = p.univ(top)
                w = H.vt_scale(E.book(st, None, U, 1, "ts"), xr, p.bpd, 0.10)
                for cost in COSTS:
                    s = H.pnl(w, xr, fd, cost)
                    m = H.metrics(s, p, is0, is1, lags=10, univ_top=top)
                    if not m:
                        continue
                    rows.append({"tf": args.tf, "N_h": Nh, "mode": mode, "univ": top, "cost": cost,
                                 "sr": m["sr"], "ret": m["ret"], "alpha_t": m["alpha_t"],
                                 "beta": m["beta"], "turn": m["turn"], "mdd": m["mdd"],
                                 "expo": m["expo"], "gross_bps_day": m["gross_bps_day"],
                                 "cost_bps_day": m["cost_bps_day"],
                                 "breakeven_bps": m["breakeven_bps_side"],
                                 "yearly": yearly_sr(s, p, is0, is1)})
    df = pd.DataFrame(rows)
    # 요약: 비용 6.5 기준 표 + 연도별 양수 구성 비율
    base = df[df.cost == 6.5]
    out = {"tf": args.tf, "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "n_trials": int(len(df)),
           "is0": int(is0), "is1": int(is1),
           "rows": rows,
           "surface_65": base[["N_h", "mode", "univ", "sr", "alpha_t", "turn", "mdd"]].to_dict("records"),
           "share_positive_65": float((base["sr"] > 0).mean()),
           "best_65": base.sort_values("sr", ascending=False).head(5)[
               ["N_h", "mode", "univ", "sr", "alpha_t", "breakeven_bps"]].to_dict("records")}
    by_year = {}
    for r in base.to_dict("records"):
        for y, v in (r["yearly"] or {}).items():
            by_year.setdefault(y, []).append(v)
    out["yearly"] = {y: {"median_sr": float(np.median(v)), "share_pos": float(np.mean(np.array(v) > 0)),
                         "n": len(v)} for y, v in sorted(by_year.items())}
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expE1_{args.tf}_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(f"[{args.tf}] trials={len(df)} share_pos(6.5)={out['share_positive_65']:.2f}", flush=True)
    print(pd.DataFrame(out["best_65"]).to_string(index=False), flush=True)
    print("yearly:", json.dumps(out["yearly"], ensure_ascii=False), flush=True)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
