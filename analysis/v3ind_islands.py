#!/usr/bin/env python3
"""v3ind 섬별 열화비 집계 (읽기 전용, 1일 1회) — 09:00 토론 합의 Q-5.

무엇을 보는가: 격리 레인(`db/mh_v3_ind.sqlite`)의 게놈 2,316개 중 홀드아웃까지 **게이트 평가를 받은** 18개
(gate_log verdict='gated_out' 18 + 'skipped_dup' 2 — 통과는 0)에서 선택구간 SR(sr) 대비 홀드아웃 SR(ho_sr)의
열화비가 얼마나 무너지는가.
"선별창 = GP 적합 구간"이면 이 열화비(ho_sr/sr)가 0 근처로 붕괴한다.

집계(섬별):
  n_genomes, n_gated(게이트 평가), n_holdout_inactive(ho_sr=ho_ret=ho_mdd=0 — 홀드아웃 체결 없음),
  잔여조건 통과(ho_ret>0 & null_p≤0.05) 수, sr/ho_sr 평균·중앙값,
  열화비 ho_sr/sr 중앙값 + 부트스트랩 95% CI, sign test(ho_sr>0 비율 vs 0.5),
  참고용 Spearman(sr, ho_sr).

주의:
  · dsr 임계(thr)는 여기서 다시 계산하지 않는다(스냅샷·N_eff 는 `gate_v3` 몫). dsr·verdict 는 gate_log 우선(없으면 genomes).
  · 홀드아웃 체결이 없어 0 으로 기록된 행(ho_sr=ho_ret=ho_mdd=0)은 '열화 0'이 아니라 '미평가'다 → 비율·부호검정에서 제외.
  · gate_log 에 같은 key 가 여러 번 있으면 **마지막 행**이 이긴다(현재 20행·20키로 중복 없음).
  · `trial_ledger` 는 lane 단위라 섬별 시행 수가 없다 → 섬별 노출은 게놈 수(n_genomes)로 보고한다.
  · 18~20건으로 상관을 판정하지 않는다: n=18 에서 Spearman |ρ|≈0.47(α=0.05), CI 폭 ±0.4. 참고로만 병기.

출력: reports/v3ind_islands_<YYYYMMDD>.json + .md
"""
import argparse
import datetime
import json
import os
import sqlite3
import sys

import numpy as np
import scipy.stats as st

BASE = "/opt/v133_evo"
DB = os.path.join(BASE, "db", "mh_v3_ind.sqlite")
KST = datetime.timezone(datetime.timedelta(hours=9))
SEED = 20261120
N_BOOT = 4000
NULL_P = 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB)
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    day = datetime.datetime.now(KST).strftime("%Y%m%d")
    out = a.out or os.path.join(BASE, "reports", "v3ind_islands_%s" % day)
    con = sqlite3.connect("file:%s?mode=ro" % a.db, uri=True)
    con.row_factory = sqlite3.Row

    rows = [dict(r) for r in con.execute(
        """SELECT island, key, gen, status, fitness, sr, ho_sr, ho_ret, null_p, dsr,
                  pos_folds, btc_corr, turn, ret, mdd, ho_mdd
           FROM genomes""")]
    gl = [dict(r) for r in con.execute(
        "SELECT key, verdict, stage, dsr_v1, dsr_v2, null_p, ho_sr, ho_ret, pos_folds, btc_corr FROM gate_log")]
    con.close()
    verdict = {g["key"]: g for g in gl}
    rng = np.random.default_rng(SEED)

    islands = sorted({r["island"] for r in rows})
    res = {"generated_at": datetime.datetime.now(KST).isoformat(timespec="seconds"),
           "db": a.db, "n_genomes": len(rows), "n_gate_log": len(gl),
           "note": "trial_ledger 는 lane 단위 → 섬별 시행 수 없음(게놈 수로 대체). dsr thr 재계산 안 함.",
           "islands": {}}
    for isl in islands:
        g = [r for r in rows if r["island"] == isl]
        gated_all = [r for r in g if r["ho_sr"] is not None]
        inactive = [r for r in gated_all if (r["ho_sr"] or 0) == 0 and (r["ho_ret"] or 0) == 0
                    and (r["ho_mdd"] or 0) == 0]
        gated = [r for r in gated_all if r not in inactive]
        ok = [r for r in gated if (r["ho_ret"] or 0) > 0 and (r["null_p"] if r["null_p"] is not None else 1) <= NULL_P]
        sr = np.array([r["sr"] for r in g if r["sr"] is not None], dtype=float)
        hs = np.array([r["ho_sr"] for r in gated], dtype=float)
        ratio = np.array([r["ho_sr"] / r["sr"] for r in gated
                          if r["sr"] is not None and r["sr"] > 1e-9 and r["ho_sr"] is not None],
                         dtype=float)       # H15: sr<=0 인 책의 비율은 부호가 뒤집혀 의미가 없다(degradation_report 와 같은 규칙)
        fit = [r["fitness"] for r in g if r["fitness"] is not None]
        d = {"n_genomes": len(g), "n_gated": len(gated), "n_holdout_inactive": len(inactive),
             "n_residual_pass": len(ok),
             "n_elite": sum(1 for r in g if r["status"] == "elite"),
             "sr_mean": float(np.mean(sr)) if len(sr) else None,
             "sr_median": float(np.median(sr)) if len(sr) else None,
             "ho_sr_mean": float(np.mean(hs)) if len(hs) else None,
             "ho_sr_median": float(np.median(hs)) if len(hs) else None,
             "fitness_mean": (float(np.mean(fit)) if fit else None),
             "gated_detail": [{"key": r["key"], "gen": r["gen"], "sr": r["sr"], "ho_sr": r["ho_sr"],
                               "ho_ret": r["ho_ret"], "null_p": r["null_p"], "dsr": r["dsr"],
                               "verdict": (verdict.get(r["key"]) or {}).get("verdict")}
                              for r in sorted(gated, key=lambda x: -(x["ho_sr"] or 0))]}
        if len(ratio):
            med = float(np.median(ratio))
            if len(ratio) < 5:
                d["degradation_ratio"] = {"n": int(len(ratio)), "median": med,
                                          "min": float(np.min(ratio)), "max": float(np.max(ratio)),
                                          "ci95": None, "note": "n<5, CI 생략(min/max)"}
            else:
                boot = np.array([np.median(rng.choice(ratio, size=len(ratio), replace=True))
                                 for _ in range(a.boot)])
                srt = np.sort(ratio)
                k = max(1, int(st.binom.ppf(0.025, len(ratio), 0.5)))
                lo, hi = srt[k - 1], srt[len(ratio) - k]
                d["degradation_ratio"] = {"n": int(len(ratio)), "median": med,
                                          "note": "게놈 단위 재표집: 사본(복제본)이 많으면 n 이 부풀어 CI 가 낙관적이다 - "
                                                  "사본 군집 CI 는 degradation_report.py 를 본다",
                                          "ci95": [float(np.percentile(boot, 2.5)),
                                                   float(np.percentile(boot, 97.5))],
                                          "ci95_order_stat": [float(lo), float(hi)],
                                          "mean": float(np.mean(ratio))}
        if len(hs):
            k = int((hs > 0).sum())
            p = float(st.binomtest(k, len(hs), 0.5, alternative="two-sided").pvalue) if hasattr(st, "binomtest") \
                else float(st.binom_test(k, len(hs), 0.5))
            d["sign_test_ho_sr_positive"] = {"k": k, "n": int(len(hs)), "p_two": p,
                                             "note": ("n<5 — 판정 불가" if len(hs) < 5 else "")}
        if len(hs) >= 5 and len(sr) >= 5:
            pairs = [(r["sr"], r["ho_sr"]) for r in gated if r["sr"] is not None]
            if len(pairs) >= 5:
                rho, pr = st.spearmanr([p[0] for p in pairs], [p[1] for p in pairs])
                d["spearman_reference"] = {"rho": float(rho), "p": float(pr), "n": len(pairs),
                                           "note": "n<20 → 판정에 쓰지 않음(|ρ|≈0.47 임계)"}
        res["islands"][isl] = d

    all_gated = [r for r in rows if r["ho_sr"] is not None]
    act_gated = [r for r in all_gated if not ((r["ho_sr"] or 0) == 0 and (r["ho_ret"] or 0) == 0
                                              and (r["ho_mdd"] or 0) == 0)]
    res["total"] = {"n_gated": sum(d["n_gated"] for d in res["islands"].values()),
                    "n_gated_all": len(all_gated),
                    "n_holdout_inactive": len(all_gated) - len(act_gated),
                    "ho_sr_positive": int(sum(1 for r in act_gated if (r["ho_sr"] or 0) > 0)),
                    "ho_sr_median": float(np.median([r["ho_sr"] for r in act_gated])) if act_gated else None,
                    "n_gate_log_gated_out": sum(1 for g in gl if g["verdict"] == "gated_out"),
                    "n_gate_log_skipped_dup": sum(1 for g in gl if g["verdict"] == "skipped_dup")}
    blob = json.dumps(res, ensure_ascii=False, indent=1, default=float)
    with open(out + ".json", "w") as f:
        f.write(blob)
    L = ["# v3ind 섬별 열화비 — %s" % res["generated_at"], "",
         "게놈 %d · 게이트 평가 %d(홀드아웃 미평가 %d 제외) · gate_log %d(gated_out %d / skipped_dup %d, 통과 0)" % (
             res["n_genomes"], res["total"]["n_gated"], res["total"]["n_holdout_inactive"], res["n_gate_log"],
             res["total"]["n_gate_log_gated_out"], res["total"]["n_gate_log_skipped_dup"]), "",
         "| 섬 | 게놈 | 게이트평가 | 미평가 | 잔여조건통과 | SR 중앙 | ho_sr 중앙 | 열화비 중앙 [95%CI] | ho_sr>0 | sign p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for isl, d in res["islands"].items():
        dr = d.get("degradation_ratio") or {}
        sg = d.get("sign_test_ho_sr_positive") or {}
        L.append("| %s | %d | %d | %d | %d | %s | %s | %s | %d/%d | %s |" % (
            isl, d["n_genomes"], d["n_gated"], d["n_holdout_inactive"], d["n_residual_pass"],
            ("%.2f" % d["sr_median"]) if d["sr_median"] is not None else "-",
            ("%.2f" % d["ho_sr_median"]) if d["ho_sr_median"] is not None else "-",
            (("%.2f [%.2f,%.2f]" % (dr["median"], dr["ci95"][0], dr["ci95"][1])) if dr.get("ci95")
             else ("%.2f (n=%d, CI 생략 %.2f~%.2f)" % (dr["median"], dr["n"], dr["min"], dr["max"])) if dr else "-"),
            sg.get("k", 0), sg.get("n", 0),
            ("%.3f" % sg["p_two"]) if sg else "-"))
    L += ["", "해석 주의: 홀드아웃 게이트 평가는 18건, 그중 미평가(ho_sr=ho_ret=ho_mdd=0) 3건을 뺀 15건이며 섬별 1~7건이다.",
          "열화비 중앙값의 CI 폭이 크고 sign test 는 검정력이 없다(n=5 에서 양측 최소 p=0.0625). carry 는 유효 표본 2건이라 판정 불가.",
          "`trial_ledger` 는 lane 단위라 섬별 시행 수는 없다(게놈 수로 대체). dsr 임계는 여기서 재계산하지 않았다."]
    with open(out + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", out + ".json", "and .md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
