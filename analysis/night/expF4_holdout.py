"""실험 F4 — F1 생존 후보의 잠금 홀드아웃 1회 확인 (탐색적, 총 2회 이내).

대상: bollinger 720h XS (long 상위 20% / short 하위 20%, 리밸런스 N/2)
조건: 상장 90일 이상 + 상위 50종 + 계층 비용(A 실측 기반)
읽는 구간: HOLDOUT [2026-07-18, 2026-11-16 00:00 UTC) — H2 는 절대 읽지 않음.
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
import expF as F

OUT = "/opt/v133_evo/reports"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": "F1 후보의 홀드아웃 1회 읽기(탐색적). H2 봉인 유지."}
    for tf in ("1d", "4h"):
        p = H.P(tf)
        is0, is1, ho0, ho1 = p.regions(1680.0)
        pos, N = F.bb720(p)
        reb = max(1, min(p.bpd, p.bars(720) // 2))
        U = p.univ(50) & (p.age_bars >= 90 * p.bpd)
        cmap = F.tier_cost_map(p)
        w = F.xs_w(pos, U, reb)
        s = F.pnl_costmap(w, p, cmap)
        m_is = F.metrics_block(s, p, is0, is1)
        m_ho = F.metrics_block(s, p, ho0, ho1)
        # 연도별(IS 전체)
        day = (np.asarray(p.ts, np.int64) // 86_400_000)
        g = pd.Series(np.asarray(s["net"]), index=day).groupby(level=0).sum()
        ser = pd.Series(g.to_numpy(), index=pd.to_datetime(g.index.values * 86_400_000, unit="ms"))
        yr = {int(k): float(v.mean() / v.std() * np.sqrt(365.0)) for k, v in ser.groupby(ser.index.year)
              if len(v) > 20 and v.std() > 0}
        # 홀드아웃 일별 시리즈의 t
        ho = np.asarray(s["net"][ho0:ho1])
        dho = (np.asarray(p.ts[ho0:ho1], np.int64) // 86_400_000)
        gh = pd.Series(ho, index=dho).groupby(level=0).sum()
        t_ho, mu_ho = H.nw_t(gh.to_numpy(), lags=5)
        res[tf] = {"is": m_is, "holdout": m_ho, "holdout_days": len(gh),
                   "holdout_nw_t": t_ho, "yearly_is": yr,
                   "holdout_start": str(pd.to_datetime(p.ts[ho0], unit="ms")),
                   "holdout_end": str(pd.to_datetime(p.ts[ho1 - 1], unit="ms"))}
        print(f"[F4 {tf}] IS SR {m_is.get('sr',0):+.2f}(t {m_is.get('alpha_t',0):+.2f}) → "
              f"HOLDOUT SR {m_ho.get('sr',0):+.2f} alpha_t {m_ho.get('alpha_t',0):+.2f} "
              f"NW t {t_ho:+.2f} ret {m_ho.get('ret',0)*100:+.1f}% ({len(gh)}일) | yearly {yr}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expF4_holdout_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
