"""밤샘 연구 하네스 v2 — Opus 검증(2026-11-16 23:05) 반영.

반영한 지적:
  · SR 단위를 **전 레인 UTC 일별**로 통일 (var_sr·DSR·왜도·첨도도 같은 단위)
  · H2(2026-11-16 00:00 UTC 이후)를 로더에서 잘라내고 assert (수익률 라벨 누수 차단)
  · IS 끝에 라벨 호라이즌만큼 embargo
  · 체결 1봉 지연 민감도(lag) 옵션
  · 포지션 드리프트 회전(|w_t − w_{t-1}(1+r)/(1+r_p)|) 반영 옵션
  · 베타 중립 알파(동일가중 시장 회귀) t, gross SR, 손익분기 bps, MDD
  · placebo: XS는 종목 셔플, TSMOM은 블록 순환이동
  · N_eff(수익률 상관 클러스터) 와 N_raw 병기
"""
import os
import sys

import numpy as np
import pandas as pd

HIST = os.environ.get("NIGHT_HIST", "/opt/v133_evo/data/hist")
IS_END_MS = 1784332800000      # 2026-07-18 00:00 UTC — 잠금 홀드아웃 시작(A6)
H2_START_MS = 1794787200000    # 2026-11-16 00:00 UTC — 봉인(H2)
BPD = {"5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1, "synthetic": 6}
BAR_H = {"5m": 1 / 12, "15m": 0.25, "1h": 1.0, "4h": 4.0, "1d": 24.0, "synthetic": 4.0}


class P:
    def __init__(self, tf, npz=None, seal=True):
        npz = npz or os.path.join(HIST, f"panel_{tf}.npz")
        z = np.load(npz, allow_pickle=False)
        ts = z["ts"].astype(np.int64)
        if seal:                                  # H2 는 로더에서 물리적으로 잘라낸다
            n_keep = int(np.searchsorted(ts, H2_START_MS, "left"))
            assert n_keep > 0
            ts = ts[:n_keep]
        self.tf = tf
        self.ts = ts
        self.symbols = [str(s) for s in z["symbols"]]
        self.a = {k[2:]: z[k][:len(ts)] for k in z.files if k.startswith("a_")}
        self.liq_rank = z["liq_rank"][:len(ts)]
        self.age_bars = z["age_bars"][:len(ts)]
        self.T, self.N = len(ts), len(self.symbols)
        self.btc = self.symbols.index("BTCUSDT") if "BTCUSDT" in self.symbols else 0
        self.bpd = BPD[tf]
        self.bar_h = BAR_H[tf]
        assert self.ts.max() < H2_START_MS

    def __getattr__(self, k):
        a = self.__dict__.get("a")
        if a is not None and k in a:
            return a[k]
        raise AttributeError(k)

    def univ(self, top):
        return ((self.liq_rank < top) & (self.age_bars >= 30 * self.bpd)
                & np.isfinite(self.a["xret"]) & np.isfinite(self.a["close"]))

    def bars(self, hours):
        return max(1, int(round(hours / self.bar_h)))

    def regions(self, warm_h=1680.0, embargo_bars=6, min_names=25):
        u = self.univ(150).sum(1)
        ok = np.nonzero(u >= min_names)[0]
        start = (int(ok[0]) if len(ok) else 0) + self.bars(warm_h)
        is1 = int(np.searchsorted(self.ts, IS_END_MS, "left"))
        is1 = max(start + 100, is1 - embargo_bars)          # 라벨 겹침 embargo
        ho0 = int(np.searchsorted(self.ts, IS_END_MS, "left"))
        ho1 = self.T
        return start, is1, ho0, ho1


# ------------------------------------------------------------------ vector ops
def _wsum(a, d):
    cs = np.cumsum(a, axis=0, dtype=np.float64)
    out = cs.copy()
    out[d:] -= cs[:-d]
    return out


def _wcnt(m, d):
    return _wsum(m.astype(np.float64), d)


def roll_mean(x, d, minp=None):
    m = np.isfinite(x)
    minp = max(1, d // 2) if minp is None else minp    # d=1(1d 레인의 24h 창)에서도 유효
    n = _wcnt(m, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = _wsum(np.where(m, x, 0.0), d) / n
    out[n < minp] = np.nan
    return out


def roll_sum(x, d, minp=None):
    m = np.isfinite(x)
    minp = max(1, d // 2) if minp is None else minp
    n = _wcnt(m, d)
    out = _wsum(np.where(m, x, 0.0), d)
    out[n < minp] = np.nan
    return out


def roll_std(x, d, minp=None):
    m = np.isfinite(x)
    minp = max(3, d // 2) if minp is None else minp
    n = _wcnt(m, d)
    mu = np.where(n > 0, _wsum(np.where(m, x, 0.0), d) / np.maximum(n, 1), np.nan)
    xc = np.where(m, x - mu, 0.0)
    s2 = _wsum(xc * xc, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = s2 / (n - 1)
    out = np.sqrt(np.maximum(var, 0))
    out[n < minp] = np.nan
    return out


def _ext_filter(x, d, kind):
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    m = np.isfinite(x)
    fill = -np.inf if kind == "max" else np.inf
    xf = np.where(m, x, fill)          # float32 로 줄이면 피벗 비교에서 절반이 탈락한다(Opus 2026-11-17)
    f = maximum_filter1d if kind == "max" else minimum_filter1d
    out = f(xf, size=d, axis=0, mode="nearest", origin=d - 1 - d // 2).astype(np.float64)
    n = _wcnt(m, d)
    out[n < max(1, d // 2)] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def roll_max(x, d):
    return _ext_filter(x, d, "max")


def roll_min(x, d):
    return _ext_filter(x, d, "min")


def roll_max_prev(x, d, lag=1):
    out = np.full(x.shape, np.nan)
    if 0 < lag < len(x):
        out[lag:] = roll_max(x, d)[:-lag]
    return out


def roll_min_prev(x, d, lag=1):
    out = np.full(x.shape, np.nan)
    if 0 < lag < len(x):
        out[lag:] = roll_min(x, d)[:-lag]
    return out


def shift(x, d):
    out = np.full_like(x, np.nan)
    if 0 < d < len(x):
        out[d:] = x[:-d]
    elif d <= 0:
        out = np.array(x, copy=True)
    return out


def ewm(x, d):
    return pd.DataFrame(x, copy=False).ewm(span=d, min_periods=max(2, d // 2)).mean().to_numpy()


def cs_rank(x):
    m = np.isfinite(x)
    xf = np.where(m, x, np.inf)
    o = np.argsort(xf, axis=1, kind="stable")
    r = np.empty(x.shape, np.float32)
    np.put_along_axis(r, o, np.broadcast_to(np.arange(1, x.shape[1] + 1, dtype=np.float32), x.shape), axis=1)
    n = m.sum(1, keepdims=True).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = r / n - 0.5
    out[~m] = np.nan
    return out


def logret(close, d):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log(close / shift(close, d))


def fwd_ret(xpx, h):
    out = np.full(xpx.shape, np.nan)
    if 0 < h < len(xpx):
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:-h] = xpx[h:] / xpx[:-h] - 1.0
    return out


# ------------------------------------------------------------------ stats
def _ncdf(x):
    import math
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _nppf(p):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _ncdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def expected_max_sr(n_trials, var_sr):
    import math
    if n_trials < 2 or var_sr <= 0:
        return 0.0
    g = 0.5772156649
    return math.sqrt(var_sr) * ((1 - g) * _nppf(1 - 1.0 / n_trials) + g * _nppf(1 - 1.0 / (n_trials * math.e)))


def dsr(x, n_trials, var_sr):
    import math
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 30 or np.std(x) <= 0:
        return 0.0
    sr = np.mean(x) / np.std(x, ddof=1)
    z = (x - x.mean()) / x.std()
    sk = float(np.mean(z ** 3))
    ku = float(np.mean(z ** 4))
    sr0 = expected_max_sr(n_trials, var_sr)
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr * sr))
    return _ncdf((sr - sr0) * math.sqrt(len(x) - 1) / den)


def daily(x, bpd, ts=None):
    """bar 수익 → UTC 일별 합계 (전 레인 공통 Sharpe 단위).

    ``ts`` 를 주면 UTC 자정 경계에 맞춰 자른다(embargo 로 창이 어긋나도 하루 경계가 유지된다).
    """
    x = np.asarray(x, float)
    if bpd <= 1:
        return x
    if ts is not None and len(ts) == len(x):
        day = (np.asarray(ts, np.int64) // 86_400_000)
        s = pd.Series(x, index=day)
        g = s.groupby(level=0).sum()
        out = g.to_numpy()
        return out if len(out) >= 5 else x[len(x) - (len(x) // bpd) * bpd:].reshape(len(x) // bpd, bpd).sum(1)
    k = len(x) // bpd
    if k < 5:
        return x
    return x[len(x) - k * bpd:].reshape(k, bpd).sum(1)


def nw_t(x, lags=5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return 0.0, 0.0
    mu = x.mean()
    e = x - mu
    v = (e @ e) / n
    for L in range(1, min(lags, n - 1) + 1):
        w = 1.0 - L / (lags + 1)
        v += 2 * w * (e[L:] @ e[:-L]) / n
    se = np.sqrt(max(v, 1e-18) / n)
    return float(mu / se), float(mu)


def rank_ic(feat, fwd, U, r0, r1, bpd=1, min_names=15, step=1):
    rows = []
    for t in range(r0, r1, step):
        m = U[t] & np.isfinite(feat[t]) & np.isfinite(fwd[t])
        if m.sum() < min_names:
            continue
        a = feat[t][m]
        b = fwd[t][m]
        ra = pd.Series(a).rank().to_numpy()
        rb = pd.Series(b).rank().to_numpy()
        sa, sb = ra.std(), rb.std()
        rows.append((t, float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb)) if sa > 0 and sb > 0 else 0.0))
    if len(rows) < 30:
        return {"ic": None, "t": 0.0, "n": len(rows), "n_days": 0, "hit": None}
    ts = np.array([r[0] for r in rows])
    ic = np.array([r[1] for r in rows])
    d = pd.Series(ic, index=ts // max(1, bpd)).groupby(level=0).mean().to_numpy()
    tstat, mu = nw_t(d, lags=max(5, int(np.sqrt(len(d)))))
    return {"ic": float(np.mean(ic)), "ic_daily": float(mu), "t": tstat, "n": int(len(ic)),
            "n_days": int(len(d)), "hit": float((ic > 0).mean())}


# ------------------------------------------------------------------ book
def book_targets(state, U, reb, mode, ch=None, q=0.2, invvol=None):
    """리밸런스 행 목표 가중치만 계산(정규화 포함) — 이후 ffill."""
    T, N = state.shape
    R = np.arange(0, T, reb)
    if mode == "ts":
        m = U[R] & np.isfinite(state[R])
        s = np.where(m, np.sign(np.nan_to_num(state[R])), 0.0).astype(np.float32)
        if invvol is not None:
            v = invvol[R]
            with np.errstate(invalid="ignore", divide="ignore"):
                med = np.nanmedian(np.where(m, v, np.nan), axis=1, keepdims=True)
                s = s * np.clip(np.nan_to_num(med / np.where(v > 0, v, np.nan)), 0.25, 4.0)
        s = np.where(m, s, 0.0).astype(np.float32)
    else:
        base = state
        if ch is not None and ch.get("pos") is not None:
            base = ch["pos"]
        sc = np.where(U[R], base[R], np.nan).astype(np.float32)
        r = cs_rank(sc)
        lng = (r >= 0.5 - q) & np.isfinite(r)
        sht = (r <= -0.5 + q) & np.isfinite(r)
        nl = np.maximum(lng.sum(1, keepdims=True), 1)
        ns = np.maximum(sht.sum(1, keepdims=True), 1)
        ok = (lng.sum(1, keepdims=True) >= 3) & (sht.sum(1, keepdims=True) >= 3)
        s = np.where(ok, lng / nl - sht / ns, 0.0).astype(np.float32) * 0.5
    g = np.abs(s).sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(g > 0, s / g, 0.0).astype(np.float32)
    return R, s


def ffill_book(R, s, T):
    idx = np.searchsorted(R, np.arange(T), "right") - 1
    w = np.zeros((T, s.shape[1]), np.float32)
    ok = idx >= 0
    w[ok] = s[idx[ok]]
    return w


def vt_scale(w, xret, bpd, target_daily=0.10):
    xr = np.nan_to_num(xret)
    r = (w * xr).sum(1)
    win = max(5, bpd)
    rv = pd.Series(r).rolling(win, min_periods=max(3, win // 2)).std().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = np.clip(target_daily / np.sqrt(bpd) / rv, 0.25, 2.0)
    sc = np.nan_to_num(sc, nan=1.0)
    return (w * sc[:, None]).astype(np.float32)


def pnl(w, xret, fund, cost_side_bps, lag=0, drift=True):
    """bar t 지수는 't 시점 보유 → xret[t+1] 수취'.  lag>0 이면 체결을 lag봉 늦춘다."""
    T = len(w)
    if lag:
        w = np.vstack([np.zeros((lag, w.shape[1]), w.dtype), w[:-lag]]) if lag < T else np.zeros_like(w)
    xr = np.nan_to_num(xret)
    fd = np.nan_to_num(fund)
    gross = np.zeros(T)
    fnd = np.zeros(T)
    cost = np.zeros(T)
    turn = np.zeros(T)
    expo = np.zeros(T)
    gross[1:] = (w[:-1] * xr[1:]).sum(1)
    fnd[1:] = -(w[:-1] * fd[1:]).sum(1)
    if drift:
        # 보유 중 가격 변화로 비중이 흐른 만큼의 재조정 회전까지 비용에 넣는다
        port = np.zeros(T)
        port[1:] = gross[1:] + fnd[1:]
        prev = np.vstack([np.zeros((1, w.shape[1]), w.dtype), w[:-1]])
        with np.errstate(invalid="ignore", divide="ignore"):
            grew = prev * (1.0 + xr) / (1.0 + port[:, None])
        dw = np.abs(w - grew).sum(1)
    else:
        dw = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1]), w.dtype))).sum(1)
    cost = -cost_side_bps / 1e4 * dw
    turn = dw
    expo[1:] = np.abs(w[:-1]).sum(1)
    return {"net": gross + fnd + cost, "gross": gross, "fund": fnd, "cost": cost,
            "turn": turn, "expo": expo}


def market_daily(p, lo, hi, top=150):
    """동일가중 시장(유니버스 평균) 일별 수익 — 베타 중립 알파용."""
    U = p.univ(top)
    xr = np.where(U[lo:hi], np.nan_to_num(p.xret[lo:hi]), np.nan)
    m = np.nanmean(xr, axis=1)
    return daily(np.nan_to_num(m), p.bpd)


def metrics(s, p, lo, hi, cost_side_bps=6.5, lags=10, univ_top=150):
    """일별 단위 성과.  베타 중립 알파 t, gross SR, 손익분기 bps 포함."""
    x = np.asarray(s["net"][lo:hi], float)
    if len(x) < 30:
        return {}
    ts = p.ts[lo:hi]
    y = daily(x, p.bpd, ts)
    g = daily(np.asarray(s["gross"][lo:hi], float), p.bpd, ts)
    tr = daily(np.asarray(s["turn"][lo:hi], float), p.bpd, ts)
    if len(y) < 10:
        return {}
    mu, sd = float(np.mean(y)), float(np.std(y, ddof=1))
    sr_bar = mu / sd if sd > 1e-12 else 0.0
    sr = sr_bar * np.sqrt(365.0)
    cum = np.cumsum(y)
    mdd = float(np.max(np.maximum.accumulate(cum) - cum))
    # 베타 중립 알파
    mk = market_daily(p, lo, hi, univ_top)
    n = min(len(y), len(mk))
    if n >= 20 and np.std(mk[:n]) > 0:
        yy, mm = y[-n:], mk[-n:]
        beta = float(np.cov(yy, mm, ddof=1)[0, 1] / np.var(mm, ddof=1))
        a_series = yy - beta * mm
        alpha_d = float(np.mean(a_series))
        t_alpha, _ = nw_t(a_series, lags=lags)
    else:
        beta, alpha_d, t_alpha = 0.0, mu, 0.0
    return {"n": int(len(x)), "n_days": int(len(y)), "sr": sr, "sr_bar": sr_bar,
            "ret": mu * 365.0, "mdd": mdd,
            "turn": float(np.mean(s["turn"][lo:hi])) * 365.0 * p.bpd,
            "expo": float(np.mean(s["expo"][lo:hi])),
            "gross_sr": float(np.mean(g) / np.std(g, ddof=1) * np.sqrt(365.0)) if len(g) > 10 and np.std(g) > 0 else 0.0,
            "gross_bps_day": float(np.mean(g) * 1e4),
            "cost_bps_day": float(np.mean(daily(np.asarray(s["cost"][lo:hi], float), p.bpd, ts)) * 1e4),
            "breakeven_bps_side": float((np.mean(s["gross"][lo:hi]) + np.mean(s["fund"][lo:hi]))
                                        / max(np.mean(s["turn"][lo:hi]), 1e-12) * 1e4),
            "beta": beta, "alpha_ann": alpha_d * 365.0, "alpha_t": t_alpha}


def ts_shift_placebo_p(w, xret, fund, lo, hi, sr_bar_actual, bpd, klo, khi, n=100, seed=0, cost=6.5):
    """TSMOM 블록 순환이동 귀무."""
    rng = np.random.default_rng(seed)
    xr = np.nan_to_num(xret)
    fd = np.nan_to_num(fund)
    dw = np.abs(np.diff(w, axis=0, prepend=np.zeros((1, w.shape[1]), w.dtype))).sum(1)
    beat, done = 0, 0
    for _ in range(n):
        k = int(rng.integers(klo, khi))
        a = max(lo, k + 1)
        if hi - a < max(200, (hi - lo) // 3):
            continue
        ws = w[a - 1 - k:hi - 1 - k]
        net = (ws * (xr[a:hi] - fd[a:hi])).sum(1) - cost / 1e4 * dw[a - 1 - k:hi - 1 - k]
        y = daily(net, bpd)
        sd = y.std(ddof=1)
        sr = y.mean() / sd if sd > 0 else 0.0
        beat += sr >= sr_bar_actual
        done += 1
    return ((1 + beat) / (1 + done) if done else 1.0), done


def xs_shuffle_placebo_p(state, ch, U, reb, mode, p, xret, fund, lo, hi, sr_bar_actual,
                         cost=6.5, n=60, seed=0, q=0.2):
    """XS 귀무: 매 리밸런스 시점에 신호를 종목 간 셔플."""
    rng = np.random.default_rng(seed)
    xr = np.nan_to_num(xret)
    fd = np.nan_to_num(fund)
    R = np.arange(0, len(state), reb)
    R = R[(R >= lo) & (R < hi)]
    beat, done = 0, 0
    for _ in range(n):
        st = state.copy()
        for t in R:
            m = np.nonzero(U[t] & np.isfinite(st[t]))[0]
            if len(m) > 1:
                st[t, m] = st[t, rng.permutation(m)]
        _, s = book_targets(st, U, reb, mode, ch=ch, q=q)
        w = ffill_book(R, s, len(state))
        se = pnl(w, xr, fd, cost)
        y = daily(se["net"][lo:hi], p.bpd)
        sd = y.std(ddof=1)
        sr = y.mean() / sd if sd > 0 else 0.0
        beat += sr >= sr_bar_actual
        done += 1
    return ((1 + beat) / (1 + done) if done else 1.0), done


# ------------------------------------------------------------------ multiplicity
def cluster_neff(daily_series, thr=0.9):
    """일별 수익 상관으로 greedy 클러스터링 → 대표(최고 평균) 수와 클러스터 수."""
    n = len(daily_series)
    if n < 2:
        return n, list(range(n))
    X = np.array([np.asarray(x, float) for x in daily_series])
    m = min(len(x) for x in X)
    X = X[:, -m:]
    C = np.corrcoef(X)
    C = np.nan_to_num(C)
    used = np.zeros(n, bool)
    reps = []
    for i in range(n):
        if used[i]:
            continue
        cl = (C[i] >= thr) & ~used
        used |= cl
        cand = np.nonzero(cl)[0]
        reps.append(int(cand[np.argmax([np.mean(X[j]) for j in cand])]))
    return len(reps), reps
