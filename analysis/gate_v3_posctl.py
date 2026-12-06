#!/usr/bin/env python3
"""게이트 V3 양성 대조 A·B — 2026-11-18 10:00 예약 작업 (분석 전용 · 읽기 전용).

목적: 11-20 활성화 예정인 승격 게이트 V3
      (``V = 1/T_eff``, ``ho_sr t >= 1.0``, ``N_eff`` 부호상관 계층군집)의
      양성 대조 A(알려진 드리프트 · 연 SR 0/1/2/3/4 통과율 및 FPR)와
      양성 대조 B(AR(1) φ=0.9 신호 주입 100권)를 실측한다.

읽기 전용 규약
  * ``src/`` · ``db/`` · ``state/`` · ``data/`` · systemd 무변경, 서비스 재시작 0회.
  * 패널은 ``mh.panel.load()`` (np.load) 로 **읽기만** 한다. ``panel.get()``(재빌드·저장 유도)은
    호출하지 않는다 — 캐시가 없으면 그냥 SystemExit.
  * DB 는 ``mode=ro`` 로만 연다.
  * B 의 패널 사본은 ``np.array(..., copy=True)`` 메모리 사본이며 원본 배열은 건드리지 않는다.
  * 출력 json 은 ``--out-dir``(기본 /tmp) 에만 쓴다. 보고서 md 는 이 스크립트가 쓰지 않는다.

V3 사양(2026-11-18 09:00 Opus 토론 §4-3 확정)
  레인 상수
    4h : 4h봉 단위, UPY 2,190, q 6봉, 선택 T 9,821, 홀드아웃 121일(726봉)
    1h · 1d : 일 단위, UPY 365, q 5일, 선택 T 1,637 · 1,636, 홀드아웃 121일
  함수
    t_eff(x, q)  = (T/f, f = max(1, 1 + 2 Σ_{k=1..q} (1 - k/(q+1)) ρ̂_k))        (Newey-West Bartlett)
    n_eff(S, N, ρ=0.5) = complete linkage on sign-corr, cut ρ<0.5 → K,
                        N_eff = clip(K/|S| · N, K, N)
    dsr_v3(x, N_eff, lane) : V = 1/T_eff, sr0_u = √V · E[max |H0| of N_eff],
                             dsr = Φ((sr_u - sr0_u)·√(T_eff-1)/den)
    holdout_t(sr_ho, days=121) = sr_ho · √(days/365)
  판정 : dsr ≥ 0.95 ∧ holdout_t ≥ 1.0
         (V2 잔여 조건 null_p · pos_folds · |btc_corr| · ho_ret>0 · 캐리 헤지는 V3 가 바꾸는
          부분이 아니므로 보지 않는다 → 여기 통과율은 실제 게이트 통과율의 상한이다)

2026-11-18 10:20 Opus 1차 검증(조건부 승인) 반영
  C1 군집 병합 후 합쳐진 군집을 active 에 남긴다 / C2 1h·1d 수익류는 **일 단위** 저장이라
  블록도 일 단위 / C3 B 의 드리프트는 선택창 평균 차감 없이 모집단 SD 로만 / C4 FPR 은
  "N_eff 개 귀무 전략의 최댓값" 분포로 검정 / R1 selftest 기대값은 실제 집계 단위로 /
  R2 시드 = 권 번호 공통난수 / R3 B 북 회계를 backtest.pnl 과 동일하게 / R6 부트스트랩 원천 5개.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

BASE = "/opt/v133_evo"
SRC = os.path.join(BASE, "src")
REPORTS = os.path.join(BASE, "reports")

# 11-18 09:00 토론 실측값(N_eff) — selftest 에서 다시 계산해 대조한다.
MEASURED_NEFF = {"4h": 47777, "1h": 50767, "1d": 55676}
UPY = {"4h": 2190, "1h": 365, "1d": 365}
Q = {"4h": 6, "1h": 5, "1d": 5}
T_SEL = {"4h": 9821, "1h": 1637, "1d": 1636}
HO_DAYS = 121
HO_UNITS = {"4h": 726, "1h": 121, "1d": 121}      # 121일을 레인 수익 단위로 (4h 봉 / 일)
BARS_PER_DAY = {"4h": 6, "1h": 24, "1d": 1}        # 패널 봉 → 일
SERIES_UNITS_PER_DAY = {"4h": 6, "1h": 1, "1d": 1}  # elite_returns 저장 단위 → 일
DSR_MIN = 0.95
HO_T_MIN = 1.0
Z95 = 1.6448536269514722
DEBATE_K = {"4h": 17, "1h": 18, "1d": 20}
SEED = 20261118


# --------------------------------------------------------------------- 수학 유틸
def ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def nppf(p):
    """표준정규 분위수 (Acklam 근사 + 1회 Newton refine)."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError(p)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    elif p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)
    e = ncdf(x) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def expected_max_sr(n_trials, var_sr=1.0):
    """Bailey–López de Prado (2014) 기대 최대 SR (단위 분산 기준)."""
    if n_trials < 2:
        return 0.0
    g = 0.5772156649015329
    return math.sqrt(var_sr) * ((1 - g) * nppf(1 - 1.0 / n_trials)
                                + g * nppf(1 - 1.0 / (n_trials * math.e)))


# --------------------------------------------------------------------- V3 핵심
def acf(x, q):
    """표본 자기상관 ρ̂_1..ρ̂_q (편향 추정: 분모 Σ(x-x̄)²)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    xc = x - x.mean()
    d0 = float(xc @ xc)
    out = np.zeros(q)
    if T < q + 5 or d0 <= 0:
        return out, T
    for k in range(1, q + 1):
        out[k - 1] = float(xc[k:] @ xc[:-k]) / d0
    return out, T


def t_eff(x, q):
    """(T_eff, f, ρ̂) — Newey-West Bartlett 커널(q 랙)."""
    rho, T = acf(x, q)
    f = 1.0
    for k in range(1, q + 1):
        f += 2.0 * (1.0 - k / (q + 1.0)) * rho[k - 1]
    f = max(1.0, float(f))
    return T / f, f, rho


def complete_linkage_K(D, cut=0.5):
    """거리행렬 D 를 complete linkage 로 합치고, 병합 높이 ≤ cut 인 병합만 세어 K 를 반환.

    합쳐진 군집(a)은 active 에 남는다 — 각 개체가 한 번만 병합되는 버그(C1, 2026-11-18 10:20)를
    고친 형태.  이 병합은 "모든 쌍의 거리 ≤ cut" 인 응집만 인정하는 것과 같다.
    """
    n = D.shape[0]
    if n <= 1:
        return max(1, n)
    D = np.array(D, float, copy=True)
    np.fill_diagonal(D, np.inf)
    active = list(range(n))
    K = n
    while len(active) > 1:
        sub = D[np.ix_(active, active)]
        flat = int(np.argmin(sub))
        i, j = divmod(flat, sub.shape[1])
        if i == j:
            break
        if sub[i, j] > cut + 1e-12:
            break
        a, b = active[i], active[j]
        new = np.maximum(D[a], D[b])
        D[a, :] = new
        D[:, a] = new
        D[a, a] = np.inf
        D[b, :] = np.inf
        D[:, b] = np.inf
        active.pop(j)            # b 만 뺀다 (a = 합쳐진 군집은 남는다)
        K -= 1
    return K


def sign_corr_matrix(series):
    """(S,S) 부호상관 = corr(sign(x), sign(y)) (겹치는 구간)."""
    S = len(series)
    P = np.ones((S, S))
    sg = [np.sign(np.nan_to_num(s)) for s in series]
    for i in range(S):
        for j in range(i + 1, S):
            a, b = sg[i], sg[j]
            n = min(len(a), len(b))
            if n < 30:
                continue
            a, b = a[-n:], b[-n:]
            sa, sb = a.std(), b.std()
            if sa <= 0 or sb <= 0:
                continue
            P[i, j] = P[j, i] = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    return P


def n_eff(series, N, rho_thr=0.5, K_override=None):
    """N_eff = clip(K/|S| · N, K, N)."""
    S = len(series)
    K = K_override if K_override is not None else complete_linkage_K(1.0 - sign_corr_matrix(series), rho_thr)
    if S <= 0 or K <= 0:
        return float(N), K, S
    return float(min(max(K / S * N, K), N)), K, S


def dsr_v3(x, n_eff_val, lane):
    """V3 Deflated Sharpe.  x = 선택창의 레인 단위 수익률(1h/1d 는 일)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 30 or np.std(x, ddof=1) <= 0:
        return {"dsr": 0.0, "sr_u": 0.0, "sr0_u": 0.0, "t_eff": float(T), "f": 1.0,
                "sr_ann": 0.0, "skew": 0.0, "kurt": 0.0, "den": 1.0}
    teff, f, _rho = t_eff(x, Q[lane])
    sr = float(np.mean(x) / np.std(x, ddof=1))
    z = (x - x.mean()) / x.std()
    sk = float(np.mean(z ** 3))
    ku = float(np.mean(z ** 4))
    sr0 = math.sqrt(1.0 / teff) * expected_max_sr(n_eff_val, 1.0)
    den = math.sqrt(max(1e-12, 1.0 - sk * sr + (ku - 1.0) / 4.0 * sr * sr))
    d = ncdf((sr - sr0) * math.sqrt(max(teff - 1.0, 1.0)) / den)
    return {"dsr": d, "sr_u": sr, "sr0_u": sr0, "t_eff": teff, "f": f,
            "sr_ann": sr * math.sqrt(UPY[lane]), "skew": sk, "kurt": ku, "den": den}


def holdout_stats(xho, lane, days=HO_DAYS):
    """홀드아웃 연율 SR · t(=sr·√(days/365)) · 같은 q 의 NW 보정 t(참고)."""
    x = np.asarray(xho, float)
    x = x[np.isfinite(x)]
    if len(x) < 10 or np.std(x, ddof=1) <= 0:
        return {"ho_sr": 0.0, "ho_t": 0.0, "ho_t_corr": 0.0, "f_ho": 1.0, "n": len(x)}
    sr_u = float(np.mean(x) / np.std(x, ddof=1))
    ho_sr = sr_u * math.sqrt(UPY[lane])
    ho_t = ho_sr * math.sqrt(days / 365.0)
    _te, f_ho, _r = t_eff(x, Q[lane])
    return {"ho_sr": ho_sr, "ho_t": ho_t, "ho_t_corr": ho_t / math.sqrt(max(1.0, f_ho)),
            "f_ho": f_ho, "n": len(x)}


def v3_decision(xsel, xho, lane, n_eff_val):
    d = dsr_v3(xsel, n_eff_val, lane)
    h = holdout_stats(xho, lane)
    return {"dsr": d["dsr"], "t_eff": d["t_eff"], "f": d["f"], "sr_ann": d["sr_ann"],
            "skew": d["skew"], "kurt": d["kurt"], "den": d["den"], "sr0_u": d["sr0_u"],
            "ho_sr": h["ho_sr"], "ho_t": h["ho_t"], "ho_t_corr": h["ho_t_corr"],
            "f_ho": h["f_ho"], "n_ho": h["n"],
            "pass_dsr": bool(d["dsr"] >= DSR_MIN), "pass_ho": bool(h["ho_t"] >= HO_T_MIN),
            "pass": bool(d["dsr"] >= DSR_MIN and h["ho_t"] >= HO_T_MIN),
            "pass_full": bool(d["dsr"] >= DSR_MIN and h["ho_t"] >= HO_T_MIN
                              and h["ho_t_corr"] >= HO_T_MIN)}


def theory_both(lane, sr_target, ne, t_eff_ratio=1.0):
    """iid 정규 · den=1 근사의 해석적 통과율 = P(DSR≥0.95) · P(ho_t≥1) (독립 표본)."""
    T = T_SEL[lane]
    Teff = T * t_eff_ratio
    sr_u = sr_target / math.sqrt(UPY[lane])
    sr0 = math.sqrt(1.0 / Teff) * expected_max_sr(ne, 1.0)
    thr = sr0 + Z95 / math.sqrt(max(Teff - 1.0, 1.0))
    sd = 1.0 / math.sqrt(T)
    p_dsr = 1.0 - ncdf((thr - sr_u) / sd)
    n_ho = HO_UNITS[lane]
    sd_ho = 1.0 / math.sqrt(n_ho)
    p_ho = 1.0 - ncdf((HO_T_MIN / math.sqrt(n_ho) - sr_u) / sd_ho)
    return {"p_dsr": p_dsr, "p_ho": p_ho, "both": p_dsr * p_ho,
            "thr_ann": thr * math.sqrt(UPY[lane])}


def threshold_table():
    """DSR 0.95 · den=1 · T_eff=T 가정의 연율 SR 문턱(사전등록용 참조값)."""
    out = {}
    for lane in ("4h", "1h", "1d"):
        T = T_SEL[lane]
        out[lane] = {}
        for label, ne in (("neff1000", 1000), ("neff_measured", MEASURED_NEFF[lane])):
            sr0_u = math.sqrt(1.0 / T) * expected_max_sr(ne, 1.0)
            thr_u = sr0_u + Z95 / math.sqrt(T - 1)
            out[lane][label] = {"n_eff": ne, "sr0_ann": sr0_u * math.sqrt(UPY[lane]),
                                "thr_ann": thr_u * math.sqrt(UPY[lane])}
        out[lane]["ho_thr_ann"] = HO_T_MIN / math.sqrt(HO_DAYS / 365.0)
    return out


# --------------------------------------------------------------------- 데이터 로딩
def load_lane_env(lane):
    """mhconfig 를 레인에 맞춰 import (모듈 import 시점에 MH_TF 를 읽는다)."""
    os.environ["MH_TF"] = lane
    for m in [k for k in list(sys.modules) if k == "mh" or k.startswith("mh.")]:
        del sys.modules[m]
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from mh import mhconfig as C
    from mh import backtest as B
    from mh import validate as V
    from mh import panel as P
    from mh import db as D
    return C, B, V, P, D


def elite_series(lane, statuses=("elite",), cap=400):
    """해당 레인의 엘리트 수익류 {key: (lo, hi, series)} + 파라미터 + 전역 N.

    기본은 status='elite' 만(레인당 160개).  전체 elite_returns(2천여 건)를 군집에 넣으면
    complete linkage 가 O(S³) 이라 감당이 안 되고, 11-18 토론의 K=17/18/20 의 모집단도 그쪽이다.
    """
    _C, _B, _V, _P, D = load_lane_env(lane)
    con = D.connect(ro=True)
    rows = con.execute(
        "SELECT key, fitness, island, kind FROM genomes WHERE lane=? AND status IN (%s) "
        "ORDER BY fitness DESC" % ",".join("?" * len(statuses)),
        [lane] + list(statuses)).fetchall()
    keys = [r[0] for r in rows][:cap]
    ser = D.get_series(con, keys)
    meta = {r[0]: {"fitness": r[1], "island": r[2], "kind": r[3]} for r in rows}
    n_global = con.execute("SELECT SUM(n_trials) FROM trial_ledger").fetchone()[0] or 0
    con.close()
    return {k: (v[0], v[1], np.asarray(v[2], float)) for k, v in ser.items()}, meta, int(n_global)


def base_series_list(lane, n=5):
    """A 의 부트스트랩 원천: 그 레인 상위 n 엘리트의 실제 net 수익류 (선택창 길이)."""
    ser, meta, _ng = elite_series(lane)
    if not ser:
        return []
    keys = sorted(ser, key=lambda k: (meta.get(k, {}).get("fitness") or -1e9), reverse=True)[:n]
    out = []
    for k in keys:
        lo, hi, x = ser[k]
        x = x[np.isfinite(x)]
        x = x[-min(len(x), T_SEL[lane]):]
        out.append((k, {"key": k, **{kk: vv for kk, vv in meta[k].items()}, "lo": int(lo),
                        "hi": int(hi), "n": int(len(x)), "std": float(np.std(x, ddof=1)),
                        "mean_ann": float(np.mean(x) * UPY[lane])}, x))
    return out


# --------------------------------------------------------------------- PART A
def block_bootstrap(base, n, rng, block):
    b = np.asarray(base, float)
    b = b - b.mean()
    sd = b.std(ddof=1)
    if sd <= 0:
        raise ValueError("degenerate base series")
    b = b / sd
    L = int(max(2, min(block, len(b))))
    nb = int(math.ceil(n / L))
    starts = rng.integers(0, len(b) - L + 1, size=nb)
    return np.concatenate([b[s:s + L] for s in starts])[:n]


def _acc():
    return {"n": 0, "pdsr": 0, "pho": 0, "pboth": 0, "pfull": 0,
            "dsr": [], "ho_t": [], "teff": [], "f": [], "sr": [], "den": [], "sr0": [],
            "sr_max_draw": []}


def _add(a, r, sr_draw=None):
    a["n"] += 1
    a["pdsr"] += int(r["pass_dsr"])
    a["pho"] += int(r["pass_ho"])
    a["pboth"] += int(r["pass"])
    a["pfull"] += int(r["pass_full"])
    a["dsr"].append(r["dsr"]); a["ho_t"].append(r["ho_t"]); a["teff"].append(r["t_eff"])
    a["f"].append(r["f"]); a["sr"].append(r["sr_ann"]); a["den"].append(r["den"])
    a["sr0"].append(r["sr0_u"])
    if sr_draw is not None:
        a["sr_max_draw"].append(sr_draw)


def _fin(a, lane, ne, lvl, source, n_sel):
    n = max(a["n"], 1)
    p = a["pboth"] / n
    rec = {"source": source, "sr_target": lvl, "neff": ne, "n": a["n"],
           "pass_dsr": a["pdsr"] / n, "pass_ho": a["pho"] / n, "pass_both": p,
           "pass_full": a["pfull"] / n,
           "se_both": math.sqrt(max(p * (1 - p), 1e-12) / n),
           "dsr_mean": float(np.mean(a["dsr"])), "ho_t_mean": float(np.mean(a["ho_t"])),
           "t_eff_ratio": float(np.mean(a["teff"])) / n_sel, "f_mean": float(np.mean(a["f"])),
           "sr_ann_mean": float(np.mean(a["sr"])), "den_mean": float(np.mean(a["den"])),
           "sr0_ann": float(np.mean(a["sr0"])) * math.sqrt(UPY[lane])}
    if a["sr_max_draw"]:
        rec["sr_max_draw_mean_ann"] = float(np.mean(a["sr_max_draw"])) * math.sqrt(UPY[lane])
    return rec


def part_a(lane, books=1000, books_fpr=5000, block_days=20, base_mode="elite", verbose=True):
    """양성 대조 A: iid + 실제수익 블록부트스트랩, 연 SR 0/1/2/3/4 (+ 최댓값 귀무 FPR).

    - 드리프트 수준은 권마다 **같은 잡음**(공통난수, 시드 = 권 번호)에 더해 비교를 짝지운다.
    - ``maxnull``: N_eff 개 귀무 전략 중 최댓값 분포에서 뽑은 드리프트로 판정 →
      DSR 단독 통과율이 ≈5% 여야 N_eff 디플레이션이 보정된 것이다(C4).
    """
    bases = base_series_list(lane, 5) if base_mode == "elite" else []
    if base_mode == "elite" and not bases:
        raise SystemExit("no elite series for lane %s" % lane)
    upy = UPY[lane]
    n_sel, n_ho = T_SEL[lane], HO_UNITS[lane]
    block = max(5, block_days * SERIES_UNITS_PER_DAY[lane])
    sources = ("iid", "boot") if bases else ("iid",)
    ne_list = [("neff1000", 1000), ("neff_measured", MEASURED_NEFF[lane])]
    levels = (0.0, 1.0, 2.0, 3.0, 4.0)
    acc, acc_max = {}, {}
    t0 = time.time()
    for source in sources:
        for b in range(max(books, books_fpr)):
            rng = np.random.default_rng(np.random.SeedSequence(
                [SEED, 1 if source == "boot" else 0, b]))
            if source == "iid":
                noise = rng.standard_normal(n_sel + n_ho)
                noise = noise / noise.std(ddof=1)
            else:
                noise = block_bootstrap(bases[b % len(bases)][2], n_sel + n_ho, rng, block)
            if b < books:
                for lvl in levels:
                    x = noise + lvl / math.sqrt(upy)
                    for ne_label, ne in ne_list:
                        r = v3_decision(x[:n_sel], x[n_sel:], lane, ne)
                        _add(acc.setdefault("%s_sr%g_%s" % (source, lvl, ne_label), _acc()), r)
            if b < books_fpr:
                for ne_label, ne in ne_list:
                    u = rng.random()
                    sr_draw = nppf(u ** (1.0 / ne)) / math.sqrt(n_sel)
                    x = noise + sr_draw
                    # 홀드아웃에는 드리프트를 넣지 않는다(2026-11-18 2차 검증 C7):
                    # "최댓값 귀무 북"의 판정 창에는 탐색 드리프트가 없어야 한다.
                    r = v3_decision(x[:n_sel], noise[n_sel:], lane, ne)
                    _add(acc_max.setdefault("%s_maxnull_%s" % (source, ne_label), _acc()),
                         r, sr_draw)
        if verbose:
            print("[A %s] %s loop done %.1fs" % (lane, source, time.time() - t0), flush=True)
    out = {"lane": lane, "books": books, "books_fpr": books_fpr, "base_mode": base_mode,
           "base": [m for _k, m, _x in bases], "block": block, "n_sel": n_sel, "n_ho": n_ho,
           "results": {}, "maxnull": {}}
    for k, a in acc.items():
        src = k.split("_")[0]
        lvl = float(k.split("_")[1].replace("sr", ""))
        ne = next(v for lab, v in ne_list if k.endswith(lab))
        rec = _fin(a, lane, ne, lvl, src, n_sel)
        if src == "iid":
            rec["theory"] = theory_both(lane, lvl, ne, rec["t_eff_ratio"])
        out["results"][k] = rec
    for k, a in acc_max.items():
        src = k.split("_")[0]
        ne = next(v for lab, v in ne_list if k.endswith(lab))
        rec = _fin(a, lane, ne, None, src, n_sel)
        rec["expected_pass_dsr"] = 0.05
        out["maxnull"][k] = rec
    out["elapsed_s"] = time.time() - t0
    if verbose:
        for k, v in out["results"].items():
            print("[A %s] %-26s both=%.3f (theory %s)" % (lane, k, v["pass_both"],
                  ("%.3f" % v["theory"]["both"]) if "theory" in v else "-"), flush=True)
        for k, v in out["maxnull"].items():
            print("[A %s] %-26s dsr=%.3f (기대 0.05) both=%.3f"
                  % (lane, k, v["pass_dsr"], v["pass_both"]), flush=True)
    return out


# --------------------------------------------------------------------- PART B
def part_b(lane, books=100, phi=0.9, targets=(0.0, 2.0, 3.0), shares=(0.9,),
           book_names=40, seed0=5000, verbose=True):
    """양성 대조 B: 실제 패널 **메모리 사본**에 AR(1) φ=0.9 신호를 주입하고 100권 판정.

      * 패널 사본 ``xr = np.array(p.a['xret'], copy=True)`` (원본 배열 무변경).
      * 고정 가중 북 w (PIT 유니버스 상위 40종목, 롱/숏 각 0.5 gross, 유니버스 밖은 0).
        회계는 ``backtest.pnl`` 과 동일: ``w[t-1]·(xret[t] − fund[t]) − c·Σ|Δw|``.
      * 주입 신호 s: **달력일 단위** AR(1) φ=0.9 (단위분산) 을 그 날의 모든 봉에 동일하게.
        ``share`` = 주입 성분의 분산 비중(0.9 → 실현 ACF1 ≈ 0.81, 1.0 = 순수 AR(1) 참고용).
      * 드리프트는 **모집단 SD** 로만 정한다(A 와 같은 '알려진 드리프트' 구조; 선택창 평균을
        빼지 않는다 — C3).  실현 ACF1·T_eff·f 를 기록해 주입이 의도대로인지 검증한다.
      * 판정 창은 라이브와 같은 ``validate.regions()`` / ``h2_index()``.
    """
    C, B, V, P, D = load_lane_env(lane)
    p = P.load(C.PANEL_CACHE, max_age_h=None)
    if p is None:
        raise SystemExit("panel cache missing: %s" % C.PANEL_CACHE)
    s0, sel_end, T = V.regions(p)
    h2 = V.h2_index(p)
    if h2 <= sel_end:
        h2 = T
    upy = UPY[lane]
    bpd = BARS_PER_DAY[lane]
    U = p.universe(C.UNIVERSE_TOP)
    counts = U[s0:sel_end].sum(0)
    names = [int(i) for i in np.argsort(-counts)[:book_names]]
    xr = np.array(np.nan_to_num(p.a["xret"]), copy=True)     # 메모리 사본 (원본 무변경)
    fd = np.array(np.nan_to_num(p.a["fund"]), copy=True)
    ts = np.asarray(p.ts, np.int64)
    day_idx = (ts // 86_400_000 - int(ts[0] // 86_400_000)).astype(np.int64)
    ndays = int(day_idx[-1]) + 2
    cost_side = float(getattr(C, "PERP_COST_BPS_SIDE", 6.5)) / 1e4
    out = {"lane": lane,
           "panel": {"T": int(T), "N": int(p.N), "s0": int(s0), "sel_end": int(sel_end),
                     "h2": int(h2), "holdout_bars": int(h2 - sel_end),
                     "holdout_days": round((h2 - sel_end) / bpd, 1),
                     "sel_bars": int(sel_end - s0),
                     "sel_days": round((sel_end - s0) / bpd, 1),
                     "cost_bps_side": cost_side * 1e4, "last_ts_ms": int(ts[-1]),
                     "fund_charged": True},
           "phi": phi, "books": books, "names": book_names, "targets": list(targets),
           "shares": list(shares),
           "neff": {"neff1000": 1000, "neff_measured": MEASURED_NEFF[lane]},
           "results": {}, "per_book": []}
    acc = {}
    t0 = time.time()
    for b in range(books):
        rng = np.random.default_rng(np.random.SeedSequence([seed0, b]))
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(names))
        w = np.zeros(p.N)
        w[names] = signs * (0.5 / len(names))
        W = U.astype(np.float32) * w[None, :].astype(np.float32)
        gross = np.zeros(T)
        gross[1:] = (W[:-1] * (xr[1:] - fd[1:])).sum(1)
        dw = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, p.N), np.float32))).sum(1)
        cost = np.zeros(T)
        cost[1:] = -cost_side * dw[:-1]
        base_bar = gross + cost
        eps = rng.standard_normal(ndays)
        s = np.zeros(ndays)
        s[0] = rng.standard_normal() / math.sqrt(1.0 - phi * phi)   # 정상분포 출발
        for t in range(1, ndays):
            s[t] = phi * s[t - 1] + eps[t]
        # 표본평균을 빼지 않는다(2026-11-18 2차 검증 C5: 전체표본 평균 차감은 선택창 저주파를
        # 제거해 실현 SR 분산을 절반으로 줄이고 홀드아웃에 인위적 오프셋을 넣는다). 이론 SD 로만 스케일.
        s = s * math.sqrt(1.0 - phi * phi)
        s_bar = s[day_idx]
        base_sel = B.ret_unit(base_bar[s0:sel_end])
        s_sel = B.ret_unit(s_bar[s0:sel_end])
        vb = float(np.var(base_sel, ddof=1))
        vs = float(np.var(s_sel, ddof=1))
        base_sd = math.sqrt(max(vb, 1e-18))
        for share in shares:
            if share >= 0.999:
                scale = base_sd / math.sqrt(max(vs, 1e-18))
                sd_pop = base_sd
            else:
                scale = math.sqrt(share / (1.0 - share) * vb / max(vs, 1e-18))
                sd_pop = math.sqrt(vb + scale * scale * vs)
            xbar = scale * s_bar if share >= 0.999 else base_bar + scale * s_bar
            for target in targets:
                x_d = xbar + (target / math.sqrt(upy) * sd_pop) / bpd
                xs = B.ret_unit(x_d[s0:sel_end])
                xh = B.ret_unit(x_d[sel_end:h2])
                r1 = float(acf(xs, 1)[0][0])
                rho60, _Tx = acf(xs, 60)
                f_long = max(1.0, 1.0 + sum(2.0 * (1.0 - kk / 61.0) * rho60[kk - 1]
                                            for kk in range(1, 61)))
                row = {"book": b, "share": share, "target": target, "acf1_sel": r1,
                       "acf1_ho": float(acf(xh, 1)[0][0]), "acf2_sel": float(acf(xs, 2)[0][1]),
                       "f_ar1_inf": (1 + r1) / max(1 - r1, 1e-6),
                       "f_long60": f_long,
                       "f_theory_mix": 1.0 + share * ((1 + phi) / (1 - phi) - 1.0),
                       "sr_real_ann": float(np.mean(xs) / np.std(xs, ddof=1) * math.sqrt(upy)),
                       "sd_daily": float(np.std(xs, ddof=1)), "base_sd_daily": base_sd}
                for ne_label, ne in (("neff1000", 1000),
                                     ("neff_measured", MEASURED_NEFF[lane])):
                    r = v3_decision(xs, xh, lane, ne)
                    row[ne_label] = {k: r[k] for k in ("dsr", "t_eff", "f", "ho_sr", "ho_t",
                                                       "ho_t_corr", "pass_dsr", "pass_ho",
                                                       "pass", "pass_full")}
                    _add(acc.setdefault("share%g_sr%g_%s" % (share, target, ne_label), {
                        "n": 0, "pdsr": 0, "pho": 0, "pboth": 0, "pfull": 0, "dsr": [],
                        "ho_t": [], "teff": [], "f": [], "sr": [], "den": [], "sr0": [],
                        "ho_tc": [], "acf1": [], "f_ar1": [], "sd": []}),
                         {"pass_dsr": r["pass_dsr"], "pass_ho": r["pass_ho"],
                          "pass": r["pass"], "pass_full": r["pass_full"], "dsr": r["dsr"],
                          "ho_t": r["ho_t"], "t_eff": r["t_eff"], "f": r["f"],
                          "sr_ann": r["sr_ann"], "den": r["den"], "sr0_u": r["sr0_u"]})
                    a = acc["share%g_sr%g_%s" % (share, target, ne_label)]
                    a["ho_tc"].append(r["ho_t_corr"]); a["acf1"].append(r1)
                    a["f_ar1"].append(row["f_ar1_inf"]); a["sd"].append(row["sd_daily"])
                    a.setdefault("f_long", []).append(row["f_long60"])
                    a.setdefault("f_mix", []).append(row["f_theory_mix"])
                out["per_book"].append(row)
        if verbose and (b + 1) % 20 == 0:
            print("[B %s] %d/%d books %.1fs" % (lane, b + 1, books, time.time() - t0), flush=True)
    n_units = sel_end - s0
    n_days = int(round(n_units / bpd))
    for k, a in acc.items():
        share = float(k.split("_")[0].replace("share", ""))
        target = float(k.split("_")[1].replace("sr", ""))
        ne = next(v for lab, v in (("neff1000", 1000), ("neff_measured", MEASURED_NEFF[lane]))
                  if k.endswith(lab))
        n = max(a["n"], 1)
        pb = a["pboth"] / n
        out["results"][k] = {
            "share": share, "target": target, "neff": ne, "n": a["n"],
            "pass_dsr": a["pdsr"] / n, "pass_ho": a["pho"] / n, "pass_both": pb,
            "pass_full": a["pfull"] / n, "n_pass_both": a["pboth"],
            "n_pass_full": a["pfull"], "se_both": math.sqrt(max(pb * (1 - pb), 1e-12) / n),
            "dsr_mean": float(np.mean(a["dsr"])), "ho_t_mean": float(np.mean(a["ho_t"])),
            "ho_t_corr_mean": float(np.mean(a["ho_tc"])),
            "t_eff_ratio_mean": float(np.mean(a["teff"])) / n_days,
            "f_mean": float(np.mean(a["f"])), "acf1_mean": float(np.mean(a["acf1"])),
            "f_ar1_inf_mean": float(np.mean(a["f_ar1"])), "sd_daily_mean": float(np.mean(a["sd"])),
            "sr_real_ann_mean": float(np.mean(a["sr"])), "sr_real_ann_sd": float(np.std(a["sr"])),
            "f_long60_mean": float(np.mean(a["f_long"])),
            "f_theory_mix_mean": float(np.mean(a["f_mix"])),
        }
    f_trunc = 1.0 + 2.0 * sum((1.0 - kk / (Q[lane] + 1.0)) * phi ** kk
                              for kk in range(1, Q[lane] + 1))
    out["theory"] = {"f_ar1_inf_phi": (1 + phi) / (1 - phi), "f_nw_trunc_q_phi": f_trunc,
                     "note": "q랙 절단 NW 는 AR(1) 무한합보다 작다 — T_eff 과대평가 방향"}
    out["elapsed_s"] = time.time() - t0
    del xr, fd
    if verbose:
        for k, v in out["results"].items():
            print("[B %s] %-28s both=%.2f (%d/%d) dsr=%.2f ho=%.2f acf1=%.2f f_nw=%.2f"
                  % (lane, k, v["pass_both"], v["n_pass_both"], v["n"], v["pass_dsr"],
                     v["pass_ho"], v["acf1_mean"], v["f_mean"]), flush=True)
    return out


# --------------------------------------------------------------------- selftest
def part_selftest(lanes=("4h", "1h", "1d")):
    """구현 앵커: ① B.metrics sr 연율화 단위 ② V3 문턱 vs 토론 실측 ③ K vs 17/18/20."""
    out = {"thresholds": threshold_table(), "anchors": {}, "metrics_unit": {}, "clusters": {}}
    for lane in lanes:
        C, B, V, P, D = load_lane_env(lane)
        bpd = BARS_PER_DAY[lane]
        nday = 200
        a = 0.3 + 0.7 * np.linspace(-1.0, 1.0, nday)
        bars = np.repeat(a, bpd).astype(float)
        s = {"net": bars, "turn": np.zeros(len(bars)), "expo": np.ones(len(bars)),
             "gross": bars, "fund": np.zeros(len(bars)), "cost": np.zeros(len(bars))}
        m = B.metrics(s, 0, len(bars))
        ann = 365.0 if C.DAILY_SR else C.BARS_PER_YEAR
        y = B.ret_unit(bars) if C.DAILY_SR else bars      # metrics 가 실제로 쓰는 단위 계열
        exp_sr = float(np.mean(y) / np.std(y, ddof=1) * math.sqrt(ann))
        out["metrics_unit"][lane] = {"sr": m["sr"], "expected": exp_sr, "ann_factor": ann,
                                     "n_unit": m.get("n_unit"),
                                     "match": bool(abs(m["sr"] - exp_sr) < 1e-9 * max(1.0, abs(exp_sr)))}
        ser, meta, n_global = elite_series(lane)
        if ser:
            keys = list(ser)
            hi = min(ser[k][1] for k in keys)
            lo = max(ser[k][0] for k in keys)
            vecs = []
            for k in keys:
                l, h, x = ser[k]
                a0, b0 = max(lo, l), min(hi, h)
                if b0 - a0 < 200:
                    continue
                vecs.append(x[a0 - l:b0 - l])
            if len(vecs) >= 3:
                Pm = sign_corr_matrix(vecs)
                K = complete_linkage_K(1.0 - Pm)
                iu = np.triu_indices(len(vecs), 1)
                ne, _K2, S = n_eff(vecs, n_global, K_override=K)
                out["clusters"][lane] = {
                    "S": S, "K": int(K), "n_global_trials": int(n_global), "n_eff": ne,
                    "mean_abs_corr": float(np.mean(np.abs(Pm[iu]))),
                    "debate_K": DEBATE_K[lane], "debate_n_eff": MEASURED_NEFF[lane],
                    "overlap_lo": int(lo), "overlap_hi": int(hi)}
        print("[selftest %s] ok" % lane, flush=True)
    ref = {("1h", "neff1000"): 2.31, ("4h", "neff_measured"): 2.77,
           ("1h", "neff_measured"): 2.78, ("1d", "neff_measured"): 2.79}
    for (lane, lab), v in ref.items():
        got = out["thresholds"][lane][lab]["thr_ann"]
        out["anchors"]["%s_%s" % (lane, lab)] = {"reported": v, "computed": got, "diff": got - v}
    return out


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", default="1h")
    ap.add_argument("--part", default="selftest")
    ap.add_argument("--books", type=int, default=1000)
    ap.add_argument("--books-fpr", type=int, default=5000)
    ap.add_argument("--books-b", type=int, default=100)
    ap.add_argument("--shares", default="0.9")
    ap.add_argument("--targets", default="0,2,3")
    ap.add_argument("--base-mode", default="elite", choices=("elite", "none"))
    ap.add_argument("--out-dir", default="/tmp")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.tag or ("" if args.part == "selftest" else args.lane)
    if args.part == "selftest":
        res = part_selftest()
        path = os.path.join(args.out_dir, "posctl_selftest%s.json" % (("_" + tag) if tag else ""))
    elif args.part == "A":
        res = part_a(args.lane, books=args.books, books_fpr=args.books_fpr,
                     base_mode=args.base_mode)
        path = os.path.join(args.out_dir, "posctl_A_%s.json" % tag)
    elif args.part == "B":
        res = part_b(args.lane, books=args.books_b,
                     shares=tuple(float(x) for x in args.shares.split(",")),
                     targets=tuple(float(x) for x in args.targets.split(",")))
        path = os.path.join(args.out_dir, "posctl_B_%s.json" % tag)
    elif args.part == "math":
        res = part_a(args.lane, books=args.books, books_fpr=args.books_fpr, base_mode="none")
        path = os.path.join(args.out_dir, "posctl_math_%s.json" % tag)
    else:
        raise SystemExit("unknown part %r" % args.part)
    with open(path, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=float)
    print("WROTE", path)


if __name__ == "__main__":
    main()
