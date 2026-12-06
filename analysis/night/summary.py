"""밤샘 결과 요약 — 모든 night_exp*.json 을 한 번에 표로 뽑는다(보고서 수치 확정용)."""
import glob
import json
import os
import sys

R = "/opt/v133_evo/reports"


def L(fn):
    p = os.path.join(R, fn)
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None


def show_a():
    d = L("night_expA_v1.json")
    if not d:
        return
    s = d["summary"]
    print("== A. L2 실측 비용 (20종, %.2f일)" % s["days_median"])
    print("  스프레드 중앙 %.2f bps | 테이커100$ 실효 %.2f bps/side | maker60 %.2f (p_fill %.2f) | maker300 %.2f | maker3600 %.2f"
          % (s["spread_bps_median_across_names"]["median"], s["taker_eff_bps_side_100usd_incl_fee"]["median"],
             s["maker_cost_bps_60s"]["median"], s["maker_p_fill_60s"]["median"],
             s["maker_cost_bps_300s"]["median"], s["maker_cost_bps_3600s"]["median"]))
    cheap = [(k, round(v["maker"]["60"]["cost_bps"], 2)) for k, v in d["symbols"].items()
             if "error" not in v and (v["maker"].get("60") or {}).get("cost_bps") and v["maker"]["60"]["cost_bps"] < 6.5]
    print("  메이커<테이커(6.5):", sorted(cheap, key=lambda x: x[1]))


def show_c():
    d = L("night_expC_v1.json")
    if not d:
        return
    t = d["arena_total"]
    print("== C. 아레나 재평가: %d건 gross %+.2f / cost %.2f / net %+.2f bps" % (t["n"], t["gross_bps"], t["cost_bps"], t["net_bps"]))
    for r in d.get("arena_families", [])[:8]:
        print("   %-14s n=%6d gross %+6.2f cost %5.2f net %+6.2f 손익분기 %6.2f" %
              (r["family"], r["n"], r["gross_bps"], r["cost_bps"], r["net_bps"], r["breakeven_cost_bps"]))
    ms = d.get("maker_summary", {})
    if ms:
        print("   실제 진입시각 패시브(60s): p_fill %.2f cost %.2f bps/side (역선택 %.2f)"
              % (ms["60"]["p_fill"], ms["60"]["cost_bps"], ms["60"]["adverse_bps"]))
    ov = (d.get("overlay") or {}).get("rules", {})
    if ov:
        print("   4h→1h 실행창(BTC): hour_end vs TWAP %+.1f bps, 즉시 %+.1f bps, 창내 범위 %.1f bps"
              % (ov.get("twap_1h_vs_hour_end", {}).get("mean_bps", 0),
                 ov.get("immediate_vs_hour_end", {}).get("mean_bps", 0),
                 ov.get("intrahour_range", {}).get("median_bps", 0)))


def show_e0():
    d = L("night_expE0_v1.json")
    if not d:
        return
    t1, t3 = d["T1"], d["T3"]
    print("== E0. 돈치안 반증(1d, 상위10종)")
    for k in ("donchian", "tsmom_sign_ret", "buyhold"):
        m = t1[k]
        print("   %-16s SR %+.2f 알파 %+.1f%%/년 t %+.2f beta %+.2f 회전 %.0f" %
              (k, m["sr"], m["alpha_ann"] * 100, m["alpha_t"], m["beta"], m["turn"]))
    print("   차이 t %+.2f | 부트 CI [%+.1f%%, %+.1f%%] | 2021제외 알파 %+.1f%% | 판정 %s"
          % (t1["diff_t"], t1["alpha_boot"]["ci95"][0] * 100, t1["alpha_boot"]["ci95"][1] * 100,
             t1["alpha_ex2021"] * 100 if t1["alpha_ex2021"] else 0, t1["verdict"]["passes"]))
    print("   T3: base %+.2f lag1 %+.2f cost13 %+.2f shift_p %.2f circ_p %.2f pass %s holdout_read %s"
          % (t3["base"]["sr"], t3["lag1"]["sr"], t3["cost13"]["sr"], t3["shift_null_p"],
             t3["circulate_null"]["p_value"], t3["passes"], t3["holdout_read"]))


def show_e(tf):
    d = L(f"night_expE_{tf}_v1.json")
    if not d:
        return
    s = d["summary"]
    print("== E %s: 시행 %d N_eff %d | IS SR 중앙 %+.2f p90 %+.2f 양수 %.0f%% 최고 %+.2f | DSR0.95 통과 %d"
          % (tf, d["n_trials"], d["n_eff_top40"], s["median_is_sr"], s["p90_is_sr"],
             s["share_is_sr_pos"] * 100, s["best_is_sr"],
             sum(1 for r in d["top"] if r["dsr_eff"] >= 0.95)))
    print("   가족 최고:", {k: round(v["best_is_sr"], 2) for k, v in s["by_family"].items()})
    for r in d["top"][:3]:
        print("   best %-28s SR %+.2f 알파t %+.2f DSR %.2f/%.2f" % (r["cfg"], r["is_sr"], r["is_alpha_t"], r["dsr_eff"], r["dsr_raw"]))


def show_b(tf):
    d = L(f"night_expB_{tf}_v1.json")
    if not d:
        return
    print("== B %s: %d 시행, BY p<%.1e" % (tf, d["n_trials"], d["thresholds"]["BY"]))
    print("   " + " | ".join("%s(h%d) %+.3f/t%+.1f" % (r["feature"], r["h"], r["ic"], r["t"]) for r in d["rows"][:6]))


def show_e1(tf):
    d = L(f"night_expE1_{tf}_v1.json")
    if not d:
        return
    print("== E1 돈치안 배터리 %s: %d 시행, 6.5bps SR양수 %.0f%%" % (tf, d["n_trials"], d["share_positive_65"] * 100))
    print("   최고:", [(r["N_h"], r["mode"], r["univ"], round(r["sr"], 2)) for r in d["best_65"][:3]])
    print("   연도별:", {y: (round(v["median_sr"], 2), round(v["share_pos"] * 100)) for y, v in d["yearly"].items()})


def show_f():
    for tf in ("1d", "4h"):
        d = L(f"night_expF_{tf}_v1.json")
        if d and "F1" in d:
            print("== F1 생존검정 %s" % tf)
            for k, v in d["F1"].items():
                if not v:
                    continue
                print("   %-26s SR %+.2f 알파t %+.2f 스패닝t %+.2f 회전 %.0f" %
                      (k, v.get("sr", 0), v.get("alpha_t", 0), v.get("span_alpha_t", 0), v.get("turn", 0)))
        if d and "F2" in d:
            print("== F2 2023 우연검정 %s" % tf)
            for k, v in d["F2"].items():
                print("   %-16s 2023 SR %s | 귀무 p95 %s | p %s | 연도최대 p %s" %
                      (k, v["yearly_sr"].get("2023"), v["null_2023_sr"]["p95"], v["p_2023"],
                       v["p_best_year_ge_actual"]))
        if d and "F3" in d:
            print("== F3 캐리 %s" % tf)
            for k, v in d["F3"].items():
                if k.startswith("short_high"):
                    print("   %-24s SR %+.2f 알파t %+.2f 펀딩 %+.1f 가격 %+.1f bps/day" %
                          (k, v["sr"], v["alpha_t"], v["fund_bps_day"], v["price_bps_day"]))
    d = L("night_expF4_holdout_v1.json")
    if d:
        print("== F4 홀드아웃 1회")
        for tf in ("1d", "4h"):
            if tf in d:
                print("   %s IS SR %+.2f(t %+.2f) → HOLDOUT SR %+.2f(t %+.2f, NW t %+.2f, %d일) yearly %s" %
                      (tf, d[tf]["is"]["sr"], d[tf]["is"]["alpha_t"], d[tf]["holdout"]["sr"],
                       d[tf]["holdout"]["alpha_t"], d[tf]["holdout_nw_t"], d[tf]["holdout_days"],
                       {k: round(v, 2) for k, v in d[tf]["yearly_is"].items()}))


def show_d():
    for fn, title in (("night_expD_v1.json", "D1/D3"), ("night_expD2_v1.json", "D2 계층비용"),
                      ("night_expD4_4h_v1.json", "D4 기간구조/달러"), ("night_expD6_v1.json", "D6 캐리·2023")):
        d = L(fn)
        if d:
            print("==", title, "→", json.dumps(d, ensure_ascii=False)[:700], "\n")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "a"):
        show_a(); show_c()
    if what in ("all", "e0"):
        show_e0()
    if what in ("all", "e"):
        for tf in ("1d", "4h", "1h", "15m", "5m"):
            show_e(tf)
    if what in ("all", "b"):
        for tf in ("4h", "1h", "15m", "5m", "1d"):
            show_b(tf)
    if what in ("all", "e1"):
        for tf in ("1d", "4h"):
            show_e1(tf)
    if what in ("all", "f"):
        show_f()
    if what in ("all", "d"):
        show_d()
