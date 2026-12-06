"""Track-B survivor rule (``SEARCH_B.md`` sections 4-6) and a Korean report. Selection window only.

    python -m lab.search.confirm --run-id G1_20261128

1. critical value ``c`` from the bootstrap maxima of *every* finished track-B run on the same evaluation days and
   bootstrap spec (``lab_data/search/runs/*``);
2. screen: ``t >= c``, Sharpe at cost x2 > 0, positive-year share >= 0.6;
3. exact re-run with ``lab.backtest.run_backtest`` on the selection panel (untradable names handled) for every
   screened candidate (at most ``MAX_EXACT``, highest t first) -- the exact t must also be ``>= c``;
4. greedy clustering by daily-net correlation (``|rho| >= 0.5``) and at most 5 leaders -> proposed list;
5. ``reports/search_B_<run>.md`` + ``.json``. K_B is read from the ledger (``trials`` rows of track B).
Nothing is written to the ledger and no validation data is read.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from lab import labcfg
from lab.backtest import run_backtest
from lab.search import grammar as GR
from lab.search import mstats as MS
from lab.search import run as R
from lab.search.prepare import load_selection, search_dir
from lab.stats import bonferroni_t, t_stat

log = logging.getLogger(__name__)

MAX_EXACT = 200
FAMILY_ALPHA_US_ENUM = 0.025
CLUSTER_RHO = 0.5
MAX_LEADERS = 5
MIN_POS_YEARS = 0.6


def all_runs_critical(state: dict) -> tuple[float, list[str]]:
    """Combine boot maxima of every finished run with the same eval days and bootstrap spec."""
    maxes, used = [], []
    for st_p in sorted((search_dir() / "runs").glob("*/state.json")):
        st = json.loads(st_p.read_text())
        bm = st_p.parent / "boot_max.npy"
        if not st.get("finished") or not bm.exists() or st.get("grammar") == "G3":
            continue                                   # G3 (adaptive) is its own family, gated on test days
        same = (st.get("boot") == state["boot"] and st.get("eval_first") == state["eval_first"]
                and st.get("eval_last") == state["eval_last"] and st.get("n_eval_days") == state["n_eval_days"])
        if not same:
            raise RuntimeError(f"run {st_p.parent.name} used another bootstrap/eval spec; cannot combine")
        maxes.append(np.load(bm))
        used.append(st_p.parent.name)
    if not maxes:
        raise RuntimeError("no finished track-B run")
    # family alpha: since G3 started (2026-11-28) the US 5% is split between G1/G2 (enumerated) and G3 (adaptive)
    return MS.critical_value(np.max(np.stack(maxes), axis=0), alpha=FAMILY_ALPHA_US_ENUM), used


def ledger_K(market: str = "us") -> int:
    with closing(sqlite3.connect(f"file:{labcfg.ledger_path()}?mode=ro", uri=True)) as con:
        v = con.execute("SELECT COALESCE(SUM(n_evals), 0) FROM trials WHERE market=? AND track='B'",
                        (market,)).fetchone()[0]
    return int(v)


def full_signal(sig: str, ctx: dict, rb: int, panel_T: int, panel_N: int, cols: np.ndarray, dec: np.ndarray,
                members: np.ndarray) -> np.ndarray:
    """(T, N) signal for run_backtest: G1 values on the decision rows of grid ``rb`` (members only), NaN elsewhere."""
    V = GR.signal_values(sig, ctx["raw"][rb], ctx["rank"][rb])
    out = np.full((panel_T, panel_N), np.nan)
    U = cols.size
    for b, t in enumerate(dec):
        m = members[b] < U
        out[t, cols[members[b][m]]] = V[b][m]
    return out


def parse_config(key: str) -> tuple[int, float, str]:
    rb, q, mode = key.split("|")
    return int(rb[2:]), float(q[1:]), mode


def confirm(run_id: str) -> Path:
    run_dir = search_dir() / "runs" / run_id
    state = json.loads((run_dir / "state.json").read_text())
    if not state.get("finished"):
        raise RuntimeError(f"run {run_id} not finished")
    R.set_grammar(state["grammar"])
    c, used = all_runs_critical(state)
    K = ledger_K()
    res = pd.read_feather(run_dir / R.RESULTS_NAME)
    n_cand = len(res)
    scr = res[(res["t"] >= c) & (res["sr_x2"] > 0) & (res["pos_years"] >= MIN_POS_YEARS)].sort_values(
        "t", ascending=False)
    top = res.sort_values("t", ascending=False).head(30)
    sel = load_selection(state["selection_file"])
    p = sel.panel
    ctx = R.build_context(Path(state["selection_file"])) if len(scr) else None
    r0 = int(np.searchsorted(p.dates, p.eval_start))
    exact_rows, nets = [], {}
    cols = np.flatnonzero(sel.universe[min(R.FE.first_decision(r0, x) for x in GR.REBALANCES):].any(axis=0))
    for _, row in scr.head(MAX_EXACT).iterrows():
        rb, q, mode = parse_config(row["config"])
        bl = ctx["blocks"][rb]
        sig = full_signal(row["signal"], ctx, rb, p.T, p.N, cols, bl.dec, bl.members)
        r1 = run_backtest(p, sig, sel.universe, mode=mode, q=q, rebalance=rb, hedge_ret=sel.hedge, trim=True)
        r2 = run_backtest(p, sig, sel.universe, mode=mode, q=q, rebalance=rb, hedge_ret=sel.hedge, trim=True,
                          cost_mult=2.0)
        net = r1.gross - r1.cost
        t_ex = t_stat(net, MS.NW_LAGS)
        sr2 = float(MS.sharpe((r2.gross - r2.cost)[None, :])[0])
        py = float(MS.positive_year_share(net[None, :], MS.year_starts(r1.dates))[0])
        ok = bool(t_ex >= c and sr2 > 0 and py >= MIN_POS_YEARS)
        exact_rows.append({"cand": int(row["cand"]), "signal": row["signal"], "config": row["config"],
                           "t_fast": float(row["t"]), "t_exact": float(t_ex), "sr": float(MS.sharpe(net[None, :])[0]),
                           "sr_x2": sr2, "pos_years": py, "ann_ret": float(net.mean() * 252),
                           "turnover": float(r1.turnover.mean()), "survives": ok})
        if ok:
            nets[int(row["cand"])] = net
    surv = [r for r in exact_rows if r["survives"]]
    leaders: list[dict] = []
    for r in surv:
        x = nets[r["cand"]]
        hit = None
        for ld in leaders:
            rho = float(np.corrcoef(x, nets[ld["cand"]])[0, 1])
            if abs(rho) >= CLUSTER_RHO:
                hit = ld
                break
        if hit is None:
            r["cluster_size"] = 1
            leaders.append(r)
        else:
            hit["cluster_size"] += 1
    proposed = leaders[:MAX_LEADERS]
    rep = {"run_id": run_id, "grammar": state["grammar"], "runs_combined": used, "n_candidates_run": n_cand, "K_B_ledger": K,
           "critical_t_bootstrap": c, "bonferroni_t_K": float(bonferroni_t(0.05, max(K, 1))),
           "n_screened_fast": int(len(scr)), "n_exact_checked": len(exact_rows), "n_survivors": len(surv),
           "n_clusters": len(leaders), "proposed": proposed, "exact": exact_rows,
           "top30_fast": top[["cand", "signal", "config", "t", "sr", "sr_x2", "pos_years", "ann_ret",
                              "turnover"]].to_dict("records"),
           "t_quantiles": {str(qq): float(res["t"].quantile(qq)) for qq in (0.5, 0.9, 0.99, 0.999, 1.0)},
           "data_grade": labcfg.read_data_grade(),
           "snapshot_id": state["snapshot_id"], "grammar_hash": state["grammar_hash"],
           "eval": [state["eval_first"], state["eval_last"]]}
    out = labcfg.data_dir() / "reports" / f"search_B_{run_id}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    out.with_suffix(".md").write_text(render(rep), encoding="utf-8")
    return out.with_suffix(".md")


def render(rep: dict) -> str:
    L = [f"# 갈래 B 탐색 결과 — {rep['run_id']} (예비: survivors_only 자료)", "",
         f"- 평가 구간: 선택 구간 {rep['eval'][0]} ~ {rep['eval'][1]} (검증·봉인 구간 자료 없음)",
         f"- 이번 실행 후보 수: {rep['n_candidates_run']:,} / 원장 누적 갈래 B 시험 수 K_B: {rep['K_B_ledger']:,}",
         f"- 다중검정 기준 t (부트스트랩 최대 t, 5%): **{rep['critical_t_bootstrap']:.2f}** "
         f"(참고: Bonferroni {rep['bonferroni_t_K']:.2f})",
         f"- t 분포: 중앙값 {rep['t_quantiles']['0.5']:.2f}, 상위 1% {rep['t_quantiles']['0.99']:.2f}, "
         f"상위 0.1% {rep['t_quantiles']['0.999']:.2f}, 최대 {rep['t_quantiles']['1.0']:.2f}",
         f"- 빠른 평가 통과 {rep['n_screened_fast']}개 → 정식 백테스트 확인 {rep['n_exact_checked']}개 → "
         f"생존 {rep['n_survivors']}개 → 묶음 {rep['n_clusters']}개", ""]
    if rep["proposed"]:
        L += ["## 검증 구간 후보 (사용자 승인 전에는 읽지 않음)", "",
              "| 신호 | 설정 | t(정식) | Sharpe | 비용2배 Sharpe | 플러스 연도 | 연수익 | 묶음 크기 |", "|---|---|---|---|---|---|---|---|"]
        for r in rep["proposed"]:
            L.append(f"| `{r['signal']}` | {r['config']} | {r['t_exact']:.2f} | {r['sr']:.2f} | {r['sr_x2']:.2f} | "
                     f"{r['pos_years']:.0%} | {r['ann_ret']:.1%} | {r['cluster_size']} |")
    else:
        L += ["## 생존 후보 없음", "", f"다중검정 기준을 넘는 후보가 없다. 이 문법({rep['grammar']})은 다시 손봐 돌리지 않는다."]
    L += ["", "## 빠른 평가 상위 30 (참고, 기준 통과 여부와 무관)", "",
          "| 신호 | 설정 | t | Sharpe | 비용2배 | 플러스 연도 | 연수익 | 일 회전율 |", "|---|---|---|---|---|---|---|---|"]
    for r in rep["top30_fast"]:
        L.append(f"| `{r['signal']}` | {r['config']} | {r['t']:.2f} | {r['sr']:.2f} | {r['sr_x2']:.2f} | "
                 f"{r['pos_years']:.0%} | {r['ann_ret']:.1%} | {r['turnover']:.3f} |")
    L += ["", "모든 수치는 생존 종목만 담긴 무료 자료(survivors_only) 위의 **예비** 결과다. 검증된 것이 아니다."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(confirm(a.run_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
