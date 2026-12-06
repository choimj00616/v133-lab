#!/usr/bin/env python3
"""게이트 V3 사전등록용 **참조 구현**(reference implementation) + 골든 픽스처 생성기 · 대조기.

용도
  1) `reports/prereg_gate_v3.md` §3 의 함수 정의를 그대로 구현한 단일 참조.
     운영 코드(`src/mh/...`)는 이 파일과 **상대 1e-9**(|a|<1 이면 절대 1e-9) 이내로 일치해야
     11-20 플래그를 켤 수 있다.
  2) `--emit-fixture` 로 고정 입력 + 기대 출력 JSON 을 만든다. 이 파일과 픽스처의 sha256 을
     사전등록에 박는다.
  3) `--verify-operating` 로 운영 코드가 낸 결과를 **픽스처(정답)와** 대조한다. 픽스처 해시를
     함께 넘기면 해시 불일치도 실패로 처리한다(자기 대조 금지).

읽기 전용 · 순수 계산. 패널/DB/서비스에 접근하지 않는다.

    python3 analysis/v3_spec_ref.py --emit-fixture reports/v3_golden_fixture_20261119.json
    python3 analysis/v3_spec_ref.py --verify-operating /tmp/op.json \
        --fixture reports/v3_golden_fixture_20261119.json --fixture-sha <sha256>

사양(2026-11-18 양성 대조에서 확정된 것과 동일)
  t_eff(x, q)      = (T/f, f = max(1, 1 + 2 Σ_{k=1..q} (1-k/(q+1)) ρ̂_k))     NW Bartlett
  n_eff(series,N)  = complete linkage on (1 - sign corr), merge height ≤ ρ=0.5 → K,
                     N_eff = clip(K/S_used · N, K, N)
  dsr_v3(x, N_eff) = V = 1/T_eff, sr0_u = √V · E[max |H0| of N_eff],
                     dsr = Φ((sr_u - sr0_u)·√(T_eff-1)/den)
  holdout_t(ho)    = sr_ho(연율) · √(121/365)

동결된 경계 규칙 (참조 구현이 정의하고, 운영 코드가 따라야 하는 것)
  * 입력 정렬: 엘리트 수익류는 공통 달력창 [max lo, min hi) 로 잘라 **같은 길이**로 만든 뒤 준다.
    길이가 서로 다르거나 공통창이 **30봉(레인 수익 단위: 4h 는 4h봉, 1h·1d 는 일) 미만**이면 fail closed.
  * NaN 이 하나라도 있는 계열은 S_used 에서 **제외**한다(부호 계열 SD 가 NaN 이므로).
    전부 0 이거나 상수인 계열(SD=0)도 제외한다. P=1(강제 병합)로 두면 N_eff 가 작아져
    **느슨해지는 방향**이므로 금지다. S_used < 3 이면 fail closed.
  * sign(0) = 0 (정확히 0 인 수익은 방향 정보 없음). 부호상관은 ±1/0 벡터의 Pearson
    (ddof=0, 평균 차감 후 σ_a σ_b 로 나눔).
  * 병합 문턱은 ρ ≥ 0.5 (거리 1−ρ ≤ 0.5), 경계 포함(1e-12 eps).
  * 군집 순서: 입력 순서는 호출자가 정한다(스냅샷은 fitness DESC, key ASC).
    병합 대상은 active 목록의 row-major 첫 최솟값(`np.argmin`)이고, 합쳐진 군집은
    슬롯 a 에 남고 b 를 뺀다 — 이 순서가 K 의 유일한 tie-break 규칙이다.
"""
import argparse
import hashlib
import json
import math

import numpy as np

MEASURED_NEFF = {"4h": 47777, "1h": 50767, "1d": 55676}
UPY = {"4h": 2190, "1h": 365, "1d": 365}
Q = {"4h": 6, "1h": 5, "1d": 5}
T_SEL = {"4h": 9821, "1h": 1637, "1d": 1636}
HO_DAYS = 121
DSR_MIN = 0.95
HO_T_MIN = 1.0
Z95 = 1.6448536269514722
RHO_CUT = 0.5
MIN_BARS = 30
TOL = 1e-9


# ------------------------------------------------------------------ 기본 분포
def ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def nppf(p):
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ncdf(mid) < p:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    e = ncdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


def expected_max_sr(n_trials, var_sr=1.0):
    """E[max |H0|] (Bailey–López de Prado 2014): √v[(1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e))], γ=0.5772.

    동결 규칙: `n_trials < 2` 이면 0.0 을 돌려준다(호출자가 N_eff ≥ K ≥ 1 을 보장하지만, N_eff=1 이면 문턱은 0).
    """
    if n_trials < 2:
        return 0.0
    g = 0.5772156649015329
    return math.sqrt(var_sr) * ((1.0 - g) * nppf(1.0 - 1.0 / n_trials)
                                + g * nppf(1.0 - 1.0 / (n_trials * math.e)))


# ------------------------------------------------------------------ V3 함수
def acf(x, q):
    """표본 자기상관 ρ̂_1..ρ̂_q — 편향 추정(분모 Σ(x−x̄)²), 유한값만 사용."""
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
    rho, T = acf(x, q)
    f = 1.0
    for k in range(1, q + 1):
        f += 2.0 * (1.0 - k / (q + 1.0)) * rho[k - 1]
    f = max(1.0, float(f))
    return T / f, f, rho


def complete_linkage_K(D, cut=RHO_CUT):
    """거리행렬 D, 병합 높이 ≤ cut 인 병합만 세어 K.

    합쳐진 군집(a)은 active 에 남고 b 만 빠진다. 동률은 active 순서의 row-major 첫 최솟값.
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
        if i == j or sub[i, j] > cut + 1e-12:
            break
        a, b = active[i], active[j]
        new = np.maximum(D[a], D[b])
        D[a, :] = new
        D[:, a] = new
        D[a, a] = np.inf
        D[b, :] = np.inf
        D[:, b] = np.inf
        active.pop(j)
        K -= 1
    return K


def sign_corr_matrix(series):
    """(S,S) 부호상관 = Pearson(sign(x), sign(y)), ddof=0. 입력은 같은 길이로 정렬돼 있어야 한다."""
    S = len(series)
    P = np.ones((S, S))
    sg = [np.sign(np.nan_to_num(np.asarray(s, float))) for s in series]
    for i in range(S):
        for j in range(i + 1, S):
            a, b = sg[i], sg[j]
            if len(a) != len(b) or len(a) < MIN_BARS:
                continue
            sa, sb = a.std(), b.std()
            if not np.isfinite(sa) or not np.isfinite(sb) or sa <= 0 or sb <= 0:
                continue
            P[i, j] = P[j, i] = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    return P


def n_eff(series, N, rho_cut=RHO_CUT):
    """동결 규칙: 길이 불일치·공통창<30 → fail closed, NaN/SD=0 계열 제외, S_used<3 → fail closed."""
    arrs = [np.asarray(s, float) for s in series]
    if not arrs:
        return {"status": "fail_closed", "reason": "no series"}
    if len(set(len(a) for a in arrs)) != 1:
        return {"status": "fail_closed", "reason": "series not clipped to the common window",
                "lengths": sorted(set(len(a) for a in arrs))}
    n_bars = len(arrs[0])
    if n_bars < MIN_BARS:
        return {"status": "fail_closed", "reason": "common window %d bars < %d" % (n_bars, MIN_BARS)}
    keep = []
    dropped_nan = 0
    dropped_sd = 0
    for a in arrs:
        if not np.all(np.isfinite(a)):
            dropped_nan += 1
            continue
        if np.sign(a).std() <= 0:
            dropped_sd += 1
            continue
        keep.append(a)
    S_used = len(keep)
    if S_used < 3:
        return {"status": "fail_closed", "reason": "S_used=%d < 3" % S_used,
                "S": len(arrs), "S_used": S_used,
                "dropped_nan": dropped_nan, "dropped_sd": dropped_sd}
    P = sign_corr_matrix(keep)
    K = complete_linkage_K(1.0 - P, rho_cut)
    ne = float(min(max(K / S_used * N, K), N))
    return {"status": "ok", "S": len(arrs), "S_used": S_used, "K": int(K), "n_eff": ne,
            "n_global_trials": int(N), "dropped_nan": dropped_nan, "dropped_sd": dropped_sd}


def dsr_v3(x, n_eff_val, lane):
    """V = 1/T_eff. 왜도·첨도는 z=(x−mean)/std(ddof=0) 의 3·4차 모멘트(ku 는 비초과)."""
    x = np.asarray(x, float)
    if not np.all(np.isfinite(x)):
        return {"status": "fail_closed", "reason": "non-finite selection series"}
    T = len(x)
    if T < 30 or np.std(x, ddof=1) <= 0:
        return {"status": "fail_closed", "reason": "degenerate selection series"}
    teff, f, _rho = t_eff(x, Q[lane])
    sr = float(np.mean(x) / np.std(x, ddof=1))
    z = (x - x.mean()) / x.std()
    sk = float(np.mean(z ** 3))
    ku = float(np.mean(z ** 4))
    sr0 = math.sqrt(1.0 / teff) * expected_max_sr(n_eff_val, 1.0)
    den = math.sqrt(max(1e-12, 1.0 - sk * sr + (ku - 1.0) / 4.0 * sr * sr))
    d = ncdf((sr - sr0) * math.sqrt(max(teff - 1.0, 1.0)) / den)
    return {"status": "ok", "dsr": d, "sr_u": sr, "sr0_u": sr0, "t_eff": float(teff), "f": f,
            "sr_ann": sr * math.sqrt(UPY[lane]), "skew": sk, "kurt": ku, "den": den}


def holdout_stats(xho, lane, days=HO_DAYS):
    """ho_t = ho_sr·√(days/365). ho_t_corr 은 참고값이며 판정에 쓰지 않는다."""
    x = np.asarray(xho, float)
    if not np.all(np.isfinite(x)):
        return {"status": "fail_closed", "reason": "non-finite holdout series"}
    if len(x) < 10 or np.std(x, ddof=1) <= 0:
        return {"status": "fail_closed", "reason": "degenerate holdout series"}
    sr_u = float(np.mean(x) / np.std(x, ddof=1))
    ho_sr = sr_u * math.sqrt(UPY[lane])
    ho_t = ho_sr * math.sqrt(days / 365.0)
    _te, f_ho, _r = t_eff(x, Q[lane])
    return {"status": "ok", "ho_sr": ho_sr, "ho_t": ho_t, "ho_t_corr": ho_t / math.sqrt(max(1.0, f_ho)),
            "f_ho": f_ho, "n": len(x)}


def decide(xsel, xho, lane, n_global, series):
    """V3 선택 단계 + 홀드아웃 AND 판정. V2 잔여 조건은 별도(게이트 본체)."""
    ne = n_eff(series, n_global)
    out = {"n_eff": ne}
    if ne.get("status") != "ok":
        out["decide"] = "fail_closed"
        return out
    d = dsr_v3(xsel, ne["n_eff"], lane)
    h = holdout_stats(xho, lane)
    out["dsr_v3"] = d
    out["holdout"] = h
    if d.get("status") != "ok" or h.get("status") != "ok":
        out["decide"] = "fail_closed"
    elif d["dsr"] >= DSR_MIN and h["ho_t"] >= HO_T_MIN:
        out["decide"] = "pass"
    else:
        out["decide"] = "fail"
    return out


# ------------------------------------------------------------------ 픽스처
def ar1(n, phi, rng):
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + math.sqrt(1.0 - phi * phi) * e[i]
    return x


def drift_series(n, phi, seed, sr_ann, lane):
    rng = np.random.default_rng(seed)
    x = ar1(n, phi, rng)
    x = (x - x.mean()) / x.std(ddof=1) + sr_ann / math.sqrt(UPY[lane])
    return x


def j(seq):
    return [round(float(v), 12) for v in seq]


def make_case_core():
    lane = "1h"
    xsel = drift_series(T_SEL[lane], 0.3, 20261119, 3.0, lane)
    xho = drift_series(HO_DAYS, 0.2, 20261119, 1.9, lane)
    rng = np.random.default_rng(20261119)
    base = rng.normal(size=400)
    series = [base + 0.15 * rng.normal(size=400),
              base + 0.15 * rng.normal(size=400),
              -base + 0.15 * rng.normal(size=400),
              rng.normal(size=400),
              rng.normal(size=400)]
    series.append(0.5 * series[3] + 0.5 * rng.normal(size=400))
    return {"name": "core_1h", "lane": lane, "n_global": 636235,
            "xsel": j(xsel), "xho": j(xho), "series": [j(s) for s in series]}


def make_case_pass():
    lane = "1d"
    xsel = drift_series(T_SEL[lane], 0.25, 20261122, 4.5, lane)
    xho = drift_series(HO_DAYS, 0.2, 20261122, 2.6, lane)
    rng = np.random.default_rng(20261122)
    series = [rng.normal(size=500) for _ in range(6)]
    return {"name": "pass_1d", "lane": lane, "n_global": 1000,
            "xsel": j(xsel), "xho": j(xho), "series": [j(s) for s in series]}


def make_case_ho_fail():
    """DSR 은 통과하지만 홀드아웃 t < 1.0 → 판정 fail (AND 경로)."""
    lane = "4h"
    xsel = drift_series(T_SEL[lane], 0.3, 20261123, 4.5, lane)
    xho = drift_series(HO_DAYS, 0.2, 20261123, 0.5, lane)
    rng = np.random.default_rng(20261123)
    series = [rng.normal(size=600) for _ in range(5)]
    return {"name": "ho_fail_4h", "lane": lane, "n_global": 1000,
            "xsel": j(xsel), "xho": j(xho), "series": [j(s) for s in series]}


def make_case_degenerate():
    rng = np.random.default_rng(20261120)
    series = [rng.normal(size=300) for _ in range(4)]
    series.insert(2, np.zeros(300))               # SD=0 → 제외
    return {"name": "degenerate_1d", "lane": "1d", "n_global": 1000,
            "series": [j(s) for s in series]}


def make_case_nan():
    rng = np.random.default_rng(20261124)
    series = [rng.normal(size=300) for _ in range(5)]
    series[1][10] = np.nan                        # NaN 계열은 제외
    return {"name": "nan_series_1h", "lane": "1h", "n_global": 2000,
            "series": [j(s) for s in series]}


def make_case_s_used_lt3():
    rng = np.random.default_rng(20261125)
    series = [rng.normal(size=300), np.zeros(300), np.zeros(300)]
    return {"name": "s_used_lt3_1h", "lane": "1h", "n_global": 1000,
            "series": [j(s) for s in series]}


def make_case_unequal():
    rng = np.random.default_rng(20261126)
    series = [rng.normal(size=300), rng.normal(size=300), rng.normal(size=400)]
    return {"name": "unequal_len_1d", "lane": "1d", "n_global": 1000,
            "series": [j(s) for s in series]}


def make_case_short():
    rng = np.random.default_rng(20261121)
    series = [rng.normal(size=20) for _ in range(4)]
    return {"name": "short_window_4h", "lane": "4h", "n_global": 1000,
            "series": [j(s) for s in series]}


def make_case_degenerate_sel():
    lane = "1d"
    rng = np.random.default_rng(20261127)
    series = [rng.normal(size=200) for _ in range(4)]
    return {"name": "degenerate_sel_1d", "lane": lane, "n_global": 1000,
            "xsel": j(np.zeros(T_SEL[lane])), "xho": j(drift_series(HO_DAYS, 0.2, 20261127, 2.0, lane)),
            "series": [j(s) for s in series]}


def make_case_f_clip():
    """lag-1 음의 자기상관 → 원 f < 1 → max(1,f) 클립이 걸려야 한다."""
    lane = "1h"
    n = T_SEL[lane]
    x = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)])
    xho = drift_series(HO_DAYS, 0.2, 20261128, 1.0, lane)
    rng = np.random.default_rng(20261128)
    series = [rng.normal(size=300) for _ in range(4)]
    return {"name": "f_clip_1h", "lane": lane, "n_global": 1000,
            "xsel": j(x), "xho": j(xho), "series": [j(s) for s in series]}


def make_case_boundary_rho():
    """ρ(s1,s2)=0.50 정확히(→병합), ρ(s1,s3)=0.48(→병합 금지). n=200, 뒤집는 블록은 평균 0.

    s1 은 ±1 교대(200개, 평균 0). s2 는 0..49(50개=25쌍)을 뒤집어 150 same/50 opp → ρ=0.50.
    s3 는 100..151(52개=26쌍)을 뒤집어 148/52 → ρ=0.48. 두 블록은 겹치지 않아 ρ(s2,s3) = -0.02.
    병합 순서: (s1,s2) 0.50(경계 포함) → 군집과 s3 거리 max(0.50,0.52)=0.52 > 0.50 → 정지. K=3.
    엄격 `<` 구현은 (s1,s2)를 합치지 않아 K=4 가 되므로 경계를 구별한다.
    """
    n = 200
    s1 = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n)])
    s2 = s1.copy()
    s3 = s1.copy()
    s2[0:50] *= -1.0            # 50개(25 +1, 25 -1) → 평균 0 유지, ρ=0.50
    s3[100:152] *= -1.0         # 52개(26 +1, 26 -1) → ρ=0.48
    rng = np.random.default_rng(20261129)
    s4 = np.sign(rng.normal(size=n))
    s4[s4 == 0] = 1.0
    return {"name": "boundary_rho_1d", "lane": "1d", "n_global": 1000,
            "series": [j(x) for x in (s1, s2, s3, s4)]}


def make_case_partial_zeros():
    """일부 정확히 0 인 수익(sign 0) — SD>0 이므로 유지되고 상관에서 0 으로 기여."""
    n = 200
    rng = np.random.default_rng(20261130)
    series = [rng.normal(size=n) for _ in range(4)]
    for s in series[:2]:
        s[rng.choice(n, 40, replace=False)] = 0.0
    return {"name": "partial_zeros_1h", "lane": "1h", "n_global": 1000,
            "series": [j(s) for s in series]}


def make_case_n_lt_k():
    """N < K → clip 상한. N_eff = N 이어야 한다."""
    rng = np.random.default_rng(20261201)
    series = [rng.normal(size=200) for _ in range(6)]
    return {"name": "n_lt_k_1d", "lane": "1d", "n_global": 3,
            "series": [j(s) for s in series]}


def make_case_nan_xsel():
    """선택창 계열에 NaN → fail_closed (조용한 제거 금지)."""
    lane = "1h"
    xsel = drift_series(T_SEL[lane], 0.3, 20261202, 3.0, lane)
    xsel[5] = np.nan
    rng = np.random.default_rng(20261202)
    series = [rng.normal(size=300) for _ in range(4)]
    return {"name": "nan_xsel_1h", "lane": lane, "n_global": 1000,
            "xsel": j(xsel), "xho": j(drift_series(HO_DAYS, 0.2, 20261202, 1.5, lane)),
            "series": [j(s) for s in series]}


def make_case_duplicates():
    """정확히 같은 계열 2쌍(ρ=1 동률) — 동률 규칙(row-major 첫 최솟값)이 K 를 정한다."""
    rng = np.random.default_rng(20261203)
    a = rng.normal(size=250)
    b = rng.normal(size=250)
    series = [a, a.copy(), b, b.copy()]          # d(0,1)=0, d(2,3)=0 동률
    return {"name": "duplicates_1d", "lane": "1d", "n_global": 1000,
            "series": [j(s) for s in series]}


CASES = (make_case_core, make_case_pass, make_case_ho_fail, make_case_degenerate,
         make_case_nan, make_case_s_used_lt3, make_case_unequal, make_case_short,
         make_case_degenerate_sel, make_case_f_clip, make_case_boundary_rho,
         make_case_partial_zeros, make_case_n_lt_k, make_case_nan_xsel,
         make_case_duplicates)


def expected(case):
    out = {}
    if "xsel" in case:
        out.update(decide(case["xsel"], case["xho"], case["lane"], case["n_global"], case["series"]))
    else:
        out["n_eff"] = n_eff(case["series"], case["n_global"])
        out["decide"] = None
    return out


# ------------------------------------------------------------------ 대조
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compare(ref, other, tol=TOL, path="cases"):
    bad = []

    def walk(a, b, p):
        if isinstance(a, dict):
            if not isinstance(b, dict):
                bad.append("%s: expected object, got %r" % (p, type(b).__name__))
                return
            miss = set(a) - set(b)
            extra = set(b) - set(a)
            for k in sorted(miss):
                bad.append("%s.%s missing" % (p, k))
            for k in sorted(extra):
                bad.append("%s.%s unexpected" % (p, k))
            for k in sorted(set(a) & set(b)):
                walk(a[k], b[k], "%s.%s" % (p, k))
        elif isinstance(a, list):
            if not isinstance(b, list) or len(a) != len(b):
                bad.append("%s: list mismatch" % p)
                return
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, "%s[%d]" % (p, i))
        elif isinstance(a, bool) or a is None or isinstance(a, str):
            if a != b:
                bad.append("%s %r != %r" % (p, a, b))
        elif isinstance(a, int) and not isinstance(a, bool):
            if not isinstance(b, int) or isinstance(b, bool):
                bad.append("%s: expected int, got %r" % (p, b))
            elif a != b:
                bad.append("%s %d != %d" % (p, a, b))
        elif isinstance(a, float):
            if not isinstance(b, (int, float)) or isinstance(b, bool):
                bad.append("%s: expected number, got %r" % (p, b))
            elif abs(float(a) - float(b)) > tol * max(1.0, abs(float(a))):
                bad.append("%s %.17g != %.17g" % (p, a, b))
        else:
            bad.append("%s: uncomparable %r" % (p, a))

    walk(ref, other, path)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emit-fixture", metavar="PATH")
    ap.add_argument("--verify-operating", metavar="PATH",
                    help="운영 코드가 낸 {case_name: expected-shaped dict} JSON")
    ap.add_argument("--fixture", default="reports/v3_golden_fixture_20261119.json")
    ap.add_argument("--fixture-sha", default=None,
                    help="--verify-operating 에서는 필수(픽스처 해시 고정)")
    args = ap.parse_args()
    if args.emit_fixture:
        doc = {"kind": "gate_v3_golden_fixture",
               "created_kst": "2026-11-19",
               "spec": "reports/prereg_gate_v3.md §3",
               "reference": "analysis/v3_spec_ref.py",
               "lane_constants": {"UPY": UPY, "Q": Q, "T_SEL": T_SEL, "HO_DAYS": HO_DAYS,
                                  "DSR_MIN": DSR_MIN, "HO_T_MIN": HO_T_MIN, "Z95": Z95,
                                  "RHO_CUT": RHO_CUT, "MIN_BARS": MIN_BARS, "TOL": TOL},
               "cases": {}}
        for fn in CASES:
            c = fn()
            doc["cases"][c["name"]] = {"input": c, "expected": expected(c)}
        with open(args.emit_fixture, "w") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
        print("WROTE", args.emit_fixture)
        for name, blk in sorted(doc["cases"].items()):
            e = blk["expected"]
            ne = e.get("n_eff", {})
            print("%-18s %-12s K=%-3s S_used=%-4s N_eff=%-10s DSR=%-10s ho_t=%-10s -> %s"
                  % (name, ne.get("status"), ne.get("K"), ne.get("S_used"),
                     ("%.4f" % ne["n_eff"]) if ne.get("n_eff") is not None else "-",
                     ("%.6f" % e["dsr_v3"]["dsr"]) if e.get("dsr_v3", {}).get("status") == "ok" else "-",
                     ("%.6f" % e["holdout"]["ho_t"]) if e.get("holdout", {}).get("status") == "ok" else "-",
                     e.get("decide")))
        print("FIXTURE_SHA256", _sha256(args.emit_fixture))
    if args.verify_operating:
        if not args.fixture_sha:
            print("--fixture-sha is required with --verify-operating (해시 없는 대조 금지)")
            raise SystemExit(2)
        raw = _sha256(args.fixture)
        if raw != args.fixture_sha:
            print("FIXTURE HASH MISMATCH: %s != %s" % (raw, args.fixture_sha))
            raise SystemExit(1)
        ref = json.load(open(args.fixture))["cases"]
        other = json.load(open(args.verify_operating))
        if not isinstance(other, dict) or "cases" in other:
            other = other.get("cases", other)
        bad = compare({k: v["expected"] for k, v in ref.items()}, other, TOL)
        print("fixture_sha256", raw)
        print("cases", len(ref), "MISMATCH", len(bad))
        for b in bad[:40]:
            print(" ", b)
        raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
