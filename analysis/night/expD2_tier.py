"""실험 D2 — 유동성 계층별 비용 민감도 (A의 L2 실측 이용).

가설: E·B의 수익이 유동성 상위 종목에서도 살아남는가.
  · 계층: rank 0-3 (BTC/ETH/BNB/HYPE, L2 메이커 실측 4.1~5.5) / 4-19 (테이커 6.2) / 20-49 (13) / 50-149 (20, 스트레스 30)
  · 대상 구성: E 1d·4h 상위 3 + 돈치안 168h 롱숏 + 변동성 롱숏(vol_24h)
  · 판정: ① 상위 50종 + 21~50위 13 bps에서도 net SR ≥ 0.7, ② gross의 50% 이상이 rank<50에서.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
import expE_channels as E

OUT = "/opt/v133_evo/reports"
TIER_COST = [(4, 4.2), (20, 6.2), (50, 13.0), (150, 20.0), (10**9, 30.0)]


def tier_costs(p, rank):
    """(T,N) 계층별 per-side bps."""
    out = np.full(rank.shape, TIER_COST[-1][1], np.float32)
    prev = 0
    for cut, c in TIER_COST:
        m = (rank >= prev) & (rank < cut)
        out[m] = c
        prev = cut
    return out


def pnl_tiered(w, p, cost_map, lag=0):
    xr = np.nan_to_num(p.xret)
    fd = np.nan_to_num(p.fund)
    T = len(w)
    gross = np.zeros(T)
    fnd = np.zeros(T)
    cost = np.zeros(T)
    gross[1:] = (w[:-1] * xr[1:]).sum(1)
    fnd[1:] = -(w[:-1] * fd[1:]).sum(1)
    prev = np.vstack([np.zeros((1, w.shape[1]), w.dtype), w[:-1]])
    dw = np.abs(w - prev)
    cost = -(dw * cost_map / 1e4).sum(1)
    return {"net": gross + fnd + cost, "gross": gross, "fund": fnd, "cost": cost,
            "turn": dw.sum(1), "expo": np.abs(w).sum(1)}


def bucket_contrib(w, p, rank, lo, hi):
    """계층별 gross 기여(bps/년)."""
    xr = np.nan_to_num(p.xret)
    g = (w[:-1] * xr[1:])
    out = {}
    prev = 0
    for cut, c in TIER_COST:
        m = (rank >= prev) & (rank < cut)
        prev = cut
        gg = (g * m[:-1]).sum(1)
        out[f"rank<{cut if cut < 10**8 else 'inf'}"] = float(np.mean(gg[lo:hi]) * 365 * 1e4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()
    res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "tier_costs_bps_side": TIER_COST,
           "note": "계층1 = L2 실측 메이커(BTC/ETH/BNB/HYPE 4.13~6.19의 보수 평균 4.2), 나머지는 테이커·스트레스"}
    for tf in ("1d", "4h"):
        p = H.P(tf)
        is0, is1, _, _ = p.regions(1680.0)
        rank = p.liq_rank
        U = p.univ(150)
        cm = tier_costs(p, rank)
        cfgs = {}
        # 1) E 상위 구성 재현
        js = os.path.join(OUT, f"night_expE_{tf}_v1.json")
        if os.path.exists(js):
            d = json.load(open(js))
            for r in d["top"][:3]:
                cfgs[r["cfg"]] = r["cfg"]
        # 2) 돈치안 168h 롱숏, 변동성 롱숏
        logc = np.log(np.where(p.close > 0, p.close.astype(np.float64), np.nan))
        ch = E.build_state(p, "donchian", p.bars(168), logc, {})
        st = E.state_machine(ch["entry_L"], ch["entry_S"], ch["turtle_L"], ch["turtle_S"])
        out = {}
        w = H.vt_scale(E.book(st, None, U, 1, "ts"), np.nan_to_num(p.xret), p.bpd, 0.10)
        s = pnl_tiered(w, p, cm)
        m = H.metrics(s, p, is0, is1, lags=10)
        out["donchian_168h_ls"] = {"tiered": m, "contrib": bucket_contrib(w, p, rank, is0, is1)}
        # 변동성 롱숏
        vol = -np.sqrt(H.roll_sum(np.maximum(p.rv.astype(np.float64), 1e-12), p.bars(24)))
        w2 = E.book(np.nan_to_num(vol, nan=0.0).astype(np.float32), {"pos": vol}, U, 1, "xs", q=0.2)
        s2 = pnl_tiered(w2, p, cm)
        out["vol24_ls"] = {"tiered": H.metrics(s2, p, is0, is1, lags=10),
                           "contrib": bucket_contrib(w2, p, rank, is0, is1)}
        # E 상위 구성: 시리즈(npz)에서 계층 분해는 재현 필요 → 설정 문자열 파싱해 재구성
        for cfg in cfgs:
            try:
                fam, Nh, mode, exitk, filt = cfg.split("|")
                N = p.bars(float(Nh))
                chx = E.build_state(p, fam, N, logc, {})
                stx = E.make_state(chx, exitk, N)
                ww = E.book(stx, chx if mode == "xs" else None, U, max(1, min(p.bpd, N // 2)), mode)
                ss = pnl_tiered(ww, p, cm)
                out[cfg] = {"tiered": H.metrics(ss, p, is0, is1, lags=10),
                            "contrib": bucket_contrib(ww, p, rank, is0, is1)}
            except Exception as e:  # noqa: BLE001
                out[cfg] = {"error": f"{type(e).__name__}: {e}"}
        res[tf] = out
        for k, v in out.items():
            t = v.get("tiered", {})
            print(f"[{tf}] {k}: tiered SR {t.get('sr', 0):+.2f} alpha_t {t.get('alpha_t', 0):+.2f} "
                  f"| contrib {v.get('contrib')}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    js = os.path.join(args.out, f"night_expD2_{args.tag}.json")
    with open(js, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", js, flush=True)


if __name__ == "__main__":
    main()
