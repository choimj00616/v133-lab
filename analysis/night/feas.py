"""채널·기하 피처 (lookahead 0).  모든 값은 bar t 종가까지의 정보만 쓴다.

패널에는 open 이 없으므로 몸통은 `close[t-1]`을 시가로 쓰는 근사(24/7 암호화폐)를 쓴다.
피벗(프랙탈)은 확인 지연을 반영한다: k봉 좌우 창이 확정된 시점(= t)에서 t-k 봉의 피벗을 안다.
"""
import numpy as np

from harness import (roll_max, roll_max_prev, roll_min, roll_min_prev, roll_mean, roll_std,
                     _wsum, shift, ewm)


# ---------------------------------------------------------------- 기초
def true_range(high, low, close):
    pc = shift(close, 1)
    a = high - low
    b = np.abs(high - pc)
    c = np.abs(low - pc)
    with np.errstate(invalid="ignore"):
        tr = np.fmax(a, np.fmax(b, c))
    tr[~np.isfinite(tr)] = np.nan
    return tr


def atr(high, low, close, d):
    return roll_mean(true_range(high, low, close), d)


# ---------------------------------------------------------------- 롤링 OLS (선형회귀 채널)
def ols_channel_close(logc, d):
    """로그가격 롤링 OLS: (기울기/봉, R², 잔차 σ, 채널 내 위치) — close 만 사용."""
    T, N = logc.shape
    y = np.where(np.isfinite(logc), logc, np.nan)
    m = np.isfinite(y)
    yz = np.where(m, y, 0.0)
    n = _wsum(m.astype(np.float64), d)
    S1 = _wsum(yz, d)
    S2 = _wsum(yz * np.arange(T)[:, None], d)      # Σ s·y
    S3 = _wsum(yz * yz, d)
    xbar = (d - 1) / 2.0
    sxx = d * (d - 1) * (2 * d - 1) / 6.0 - d * xbar ** 2
    t_end = np.arange(T)[:, None]
    # Σ (s - (t-d+1)) y  = S2 - (t-d+1) S1
    Sxy = S2 - (t_end - d + 1) * S1
    Sxx = sxx
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (Sxy - d * xbar * (S1 / n)) / Sxx
        ybar = S1 / n
        fitted_end = ybar + slope * (d - 1 - xbar)
        var_y = S3 / n - ybar ** 2
        resid_var = np.maximum(var_y - slope ** 2 * Sxx / d, 0.0)
        r2 = np.where(var_y > 0, np.maximum(1.0 - resid_var / var_y, 0.0), np.nan)
        sigma = np.sqrt(resid_var)
        pos = np.where(sigma > 0, (y - fitted_end) / np.where(sigma > 0, sigma, np.nan), np.nan)
    bad = n < max(5, d // 3)
    for a in (slope, r2, sigma, pos):
        a[bad] = np.nan
    return slope, r2, sigma, pos, fitted_end


# ---------------------------------------------------------------- 채널·돌파 신호
def donchian(high, low, close, N, exitN=None):
    """고전 돈치안: 상단/하단(당봉 제외) 돌파.  종료는 반대 채널(exitN= N/2)."""
    up = roll_max_prev(high, N, 1)
    dn = roll_min_prev(low, N, 1)
    mid = (up + dn) / 2.0
    eN = exitN or max(2, N // 2)
    eup = roll_max_prev(high, eN, 1)
    edn = roll_min_prev(low, eN, 1)
    long_in = close > up
    short_in = close < dn
    long_out = close < ((eup + edn) / 2.0 if exitN is None else edn)
    short_out = close > ((eup + edn) / 2.0 if exitN is None else eup)
    return {"entry_L": long_in, "entry_S": short_in, "exit_L": long_out, "exit_S": short_out,
            "up": up, "dn": dn, "mid": mid}


def keltner(high, low, close, N, k=2.0):
    mid = ewm(close, N)
    a = atr(high, low, close, N)
    up = mid + k * a
    dn = mid - k * a
    return {"up": up, "dn": dn, "mid": mid, "atr": a,
            "entry_L": close > up, "entry_S": close < dn}


def bollinger(close, N, k=2.0):
    mid = roll_mean(close, N)
    sd = roll_std(close, N)
    up = mid + k * sd
    dn = mid - k * sd
    with np.errstate(invalid="ignore", divide="ignore"):
        width = (up - dn) / mid
    return {"up": up, "dn": dn, "mid": mid, "width": width, "sd": sd,
            "entry_L": close > up, "entry_S": close < dn}


def squeeze(width, W=100, q=0.25):
    """폭의 직전 W봉 분위 대비 압축 여부(하위 q)."""
    import pandas as pd
    s = pd.DataFrame(width)
    thr = s.rolling(W, min_periods=max(10, W // 3)).quantile(q).shift(1)
    return (width <= thr.to_numpy()).astype(np.float32)


def supertrend(high, low, close, N=10, m=3.0):
    """ATR 배수 밴드 + 추세 전환(벡터화 근사: 종가 vs 밴드)."""
    a = atr(high, low, close, N)
    hl2 = (high + low) / 2.0
    ub = hl2 + m * a
    lb = hl2 - m * a
    return {"ub": ub, "lb": lb, "atr": a,
            "entry_L": close > shift(ub, 1), "entry_S": close < shift(lb, 1)}


def atr_channel(close, high, low, N, k=2.0):
    mid = roll_mean(close, N)
    a = atr(high, low, close, N)
    return {"up": mid + k * a, "dn": mid - k * a, "mid": mid,
            "entry_L": close > mid + k * a, "entry_S": close < mid - k * a}


def linreg_channel(logc, high, low, close, N, k=2.0):
    slope, r2, sigma, pos, fitted = ols_channel_close(logc, N)
    up = np.exp(fitted + k * sigma)
    dn = np.exp(fitted - k * sigma)
    return {"up": up, "dn": dn, "mid": np.exp(fitted), "slope": slope, "r2": r2, "sigma": sigma,
            "pos": pos, "entry_L": close > up, "entry_S": close < dn}


# ---------------------------------------------------------------- 기하 피처
def geometry(high, low, close, N):
    """추세 직선성·곡률·압축·캔들 기하·피벗 구조."""
    out = {}
    logc = np.log(np.where(close > 0, close, np.nan))
    a14 = atr(high, low, close, 14)
    slope, r2, sigma, pos, fitted = ols_channel_close(logc, N)
    out["slope_z"] = slope * N / np.where(sigma > 0, sigma, np.nan)       # 채널 폭 대비 추세 강도
    out["r2"] = r2
    out["chan_pos"] = pos
    # 곡률 대용: 단기 기울기 − 장기 기울기
    s_short = ols_channel_close(logc, max(5, N // 3))[0]
    out["curve"] = (s_short * (N / 3) - slope * N) / np.where(sigma > 0, sigma, np.nan)
    # 압축
    with np.errstate(invalid="ignore", divide="ignore"):
        out["atr_ratio"] = a14 / atr(high, low, close, max(N, 20))
        rng_s = roll_max(high, max(5, N // 3)) - roll_min(low, max(5, N // 3))
        rng_l = roll_max(high, N) - roll_min(low, N)
        out["range_ratio"] = rng_s / np.where(rng_l > 0, rng_l, np.nan)
        out["clv"] = (close - low) / np.where(high > low, high - low, np.nan) - 0.5
    # 캔들 기하(open ≈ 전봉 종가)
    pc = shift(close, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rng = np.where(high > low, high - low, np.nan)
        top = np.fmax(close, pc)
        bot = np.fmin(close, pc)
        out["upper_wick"] = (high - top) / rng
        out["lower_wick"] = (bot - low) / rng
        out["body"] = np.abs(close - pc) / rng
        out["close_loc"] = (close - pc) / np.where(a14 > 0, a14, np.nan)      # ATR 정규화 수익
    # 피벗 구조 (확인 지연 반영): k봉 좌우 최대/최소
    k = max(2, N // 12)
    piv_hi = _pivot_levels(high, k, "high")
    piv_lo = _pivot_levels(low, k, "low")
    hi_lvl = out_hi(piv_hi)
    lo_lvl = out_hi(piv_lo)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["piv_hi_dist"] = (close - hi_lvl) / np.where(a14 > 0, a14, np.nan)
        out["piv_lo_dist"] = (close - lo_lvl) / np.where(a14 > 0, a14, np.nan)
        out["box_pos"] = (close - lo_lvl) / np.where(hi_lvl - lo_lvl > 0, hi_lvl - lo_lvl, np.nan)
        out["box_width_atr"] = (hi_lvl - lo_lvl) / np.where(a14 > 0, a14, np.nan)
    out["hh"] = out_hh(piv_hi)
    out["ll"] = out_ll(piv_lo)
    return out


def _pivot_levels(x, k, kind):
    """확정 피벗(x[t-k] 이 좌우 k봉 창의 최대/최소) — t 시점에 알 수 있는 레벨."""
    T, N = x.shape
    w = roll_max(x, 2 * k + 1) if kind == "high" else roll_min(x, 2 * k + 1)
    piv = np.zeros((T, N), bool)
    val = np.full((T, N), np.nan, np.float32)
    if k < T:
        m = np.isfinite(x[:T - k])
        cand = (x[:T - k] >= w[k:] - 1e-12) if kind == "high" else (x[:T - k] <= w[k:] + 1e-12)
        piv[k:] = m & cand & np.isfinite(w[k:])
        val[k:] = np.where(piv[k:], x[:T - k], np.nan)
    return piv, val


def out_hi(pk):
    """마지막 확정 피벗 레벨(ffill)."""
    import pandas as pd
    piv, val = pk
    s = pd.DataFrame(np.where(piv, val, np.nan))
    return s.ffill().to_numpy()


def out_hh(pk):
    """직전 확정 스윙고점이 그 이전보다 높으면 +1 (HH), 낮으면 -1 (LH)."""
    import pandas as pd
    piv, val = pk
    v = np.where(piv, val, np.nan)
    last = pd.DataFrame(v).ffill()
    prev_of_last = last.shift(1).to_numpy()
    prevv = pd.DataFrame(np.where(piv, prev_of_last, np.nan)).ffill().to_numpy()
    lv = last.to_numpy()
    with np.errstate(invalid="ignore"):
        out = np.where(np.isfinite(prevv) & np.isfinite(lv), np.sign(lv - prevv), 0.0)
    return out.astype(np.float32)


def out_ll(pk):
    return -out_hh(pk)
