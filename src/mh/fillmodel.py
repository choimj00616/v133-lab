"""Conservative execution-cost model from recorded Bybit L2 data (mh.l2rec output).

Research / modelling only.  ``rebalance_cost_bps`` reports usable=False and the
taker fallback (mhconfig.PERP_COST_BPS_SIDE) until a symbol has >= MIN_DAYS of
valid 1-second book samples, so it can be wired in later without ever making
costs look cheaper than the arena-derived taker model on thin evidence.

All costs are per side, in bps of traded notional, relative to the mid at the
decision time.

  impact_bps(sym, notional, side)        walk the recorded top-10 book (vs mid,
                                         half-spread included); median / p90 / mean
  spread_stats(sym)                      spread bps, touch / top-10 depth in USD
  maker_estimate(sym, notional, horizon) passive order at the touch:
      p_fill     queue-ahead = full touch size at placement (no cancels ahead
                 assumed), filled by later taker volume at/through our price
                 while that price is the touch, or fully when a trade prints
                 strictly through our price; partial fills are fractional
      adverse    mid move against us from placement to the horizon end,
                 conditional on (weighted by) fill — spread capture NOT credited
      fallback   unfilled remainder crosses at the horizon end: taker fee +
                 book walk, floored at PERP_COST_BPS_SIDE, plus the adverse drift
                 conditional on non-fill
      cost_spec      = maker_fee + max(adverse,0) + (1-p)(fallback + max(drift_nf,0))
      cost_shortfall = E[implementation shortfall vs arrival mid]
      cost_bps       = max(cost_spec, cost_shortfall, maker_fee + 0.5)
  rebalance_cost_bps(sym, notional, mode)  {'bps', 'usable', 'days', ...}

  python -m mh.fillmodel                     # -> reports/fillmodel_latest.md
  python -m mh.fillmodel --data-dir X --out Y.md
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import mhconfig as C  # noqa: E402

DATA_DIR = os.path.join(C.BASE, "data", "l2")
REPORT = os.path.join(C.REPORT_DIR, "fillmodel_latest.md")
MAKER_FEE_BPS = 2.0            # Bybit perp maker 0.02 %
TAKER_FEE_BPS = 5.5            # Bybit perp taker 0.055 %
MIN_COST_BPS = MAKER_FEE_BPS + 0.5
TAKER_FLOOR_BPS = C.PERP_COST_BPS_SIDE   # 6.5: never cheaper than the arena-derived taker model
MIN_DAYS = 7.0
MIN_MAKER_STARTS = 500
MIN_MAKER_EFF = 100            # H13: 겹치지 않는 창 수 환산(n_starts*stride/horizon) 하한
MIN_COVER_DAYS = 3             # H13: 시작점이 걸친 서로 다른 UTC 일수 하한
GAP_NEAR_S = 60                # 수신 공백 전후 이 초 안의 표본은 공백 인접(변동성 국면)으로 따로 본다
GAP_NEAR_MIN_N = 30
BUCKET_EDGES = (10, 30, 60, 100)        # liq_rank 상한(미포함) 경계: [0,10) [10,30) [30,60) [60,100) [100,inf)
BUCKET_STEP_UP = 1.25                   # 관측 없는 더 얇은 버킷은 직전 버킷 비용에 이 배수를 곱한다
LEVELS = 10
ROW_S = 1.0
assert TAKER_FLOOR_BPS >= 6.5 and MIN_COST_BPS >= 2.5

BOOK = (["bid", "ask"] + [f"bp{i}" for i in range(LEVELS)] + [f"bq{i}" for i in range(LEVELS)]
        + [f"ap{i}" for i in range(LEVELS)] + [f"aq{i}" for i in range(LEVELS)])
TRADE = ["buy_vol_touch", "sell_vol_touch", "buy_px_max", "sell_px_min"]


# --------------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------------
def _files(symbol, data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "*", f"{symbol}_*.parquet")))


def symbols(data_dir=DATA_DIR):
    out = set()
    for p in glob.glob(os.path.join(data_dir, "*", "*_*.parquet")):
        out.add(os.path.basename(p).rsplit("_", 1)[0])
    return sorted(out)


def data_days(symbol, data_dir=DATA_DIR):
    """Valid (ok == 1) one-second samples / 86400 across all recorded files."""
    n = 0
    for p in _files(symbol, data_dir):
        try:
            n += int(pq.read_table(p, columns=["ok"]).column("ok").to_numpy().sum())
        except Exception:
            continue
    return n * ROW_S / 86400.0


def _window_files(symbol, data_dir, window_days):
    fs = _files(symbol, data_dir)
    if not fs or not window_days:
        return fs
    dates = sorted({os.path.basename(os.path.dirname(p)) for p in fs})
    end = dt.date.fromisoformat(dates[-1])
    start = (end - dt.timedelta(days=int(np.ceil(window_days)) - 1)).isoformat()
    return [p for p in fs if os.path.basename(os.path.dirname(p)) >= start]


_CACHE = {}


def load(symbol, data_dir=DATA_DIR, window_days=7, columns=None):
    """Sorted, de-duplicated DataFrame of the last window_days of recorded rows."""
    key = (symbol, data_dir, window_days, tuple(columns) if columns else None,
           tuple((p, os.path.getmtime(p)) for p in _window_files(symbol, data_dir, window_days)))
    if key in _CACHE:
        return _CACHE[key]
    cols = ["ts", "ok"] + [c for c in (columns or BOOK + TRADE) if c not in ("ts", "ok")]
    parts = []
    for p in _window_files(symbol, data_dir, window_days):
        try:
            parts.append(pq.read_table(p, columns=cols).to_pandas())
        except Exception:
            continue
    if parts:
        df = pd.concat(parts, ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    else:
        df = pd.DataFrame(columns=cols)
    _CACHE.clear()                       # keep one symbol in memory
    _CACHE[key] = df
    return df


def grid(df):
    """Arrays on an exact 1-second grid (missing seconds -> ok 0, NaN)."""
    if df.empty:
        return None
    ts = df["ts"].to_numpy(np.int64)
    t0 = ts[0]
    idx = ((ts - t0) // 1000).astype(np.int64)
    n = int(idx[-1]) + 1
    g = {"t0": t0, "n": n}
    for c in df.columns:
        if c == "ts":
            continue
        a = np.full(n, 0.0 if c == "ok" else np.nan)
        a[idx] = df[c].to_numpy(np.float64)
        g[c] = a
    g["ok"] = np.nan_to_num(g["ok"]) > 0.5
    return g


# --------------------------------------------------------------------------------------------
# book walk / spread
# --------------------------------------------------------------------------------------------
def walk_cost(px, qty, mid, notional, side):
    """Per-row cost (bps vs mid) of a taker order of `notional` USD walking `px`/`qty`
    (n x L, best first).  Liquidity beyond the recorded levels is priced at
    worst + (worst - best) (conservative extrapolation).  Returns (cost_bps, exhausted)."""
    px = np.asarray(px, float)
    q = np.nan_to_num(np.asarray(qty, float))
    pxz = np.where(np.isnan(px), 0.0, px)
    lvl = pxz * q
    cum = np.cumsum(lvl, axis=1)
    before = cum - lvl
    take = np.clip(notional - before, 0.0, lvl)
    with np.errstate(divide="ignore", invalid="ignore"):
        qty_taken = np.where(pxz > 0, take / np.where(pxz > 0, pxz, 1.0), 0.0).sum(axis=1)
    rem = np.clip(notional - cum[:, -1], 0.0, None)
    best = px[:, 0]
    worst = np.nanmax(px, axis=1) if side == "buy" else np.nanmin(px, axis=1)
    ext = worst + (worst - best)
    with np.errstate(divide="ignore", invalid="ignore"):
        qty_taken = qty_taken + rem / ext
        avg = notional / qty_taken
        cost = (avg - mid) / mid * 1e4 if side == "buy" else (mid - avg) / mid * 1e4
    return cost, rem > 0


def _side_arrays(g_or_df, side, rows=None):
    pre, qp = ("ap", "aq") if side == "buy" else ("bp", "bq")
    get = (lambda c: g_or_df[c] if rows is None else g_or_df[c][rows])
    px = np.column_stack([get(f"{pre}{i}") for i in range(LEVELS)])
    qty = np.column_stack([get(f"{qp}{i}") for i in range(LEVELS)])
    return px, qty


def _stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"median": None, "p90": None, "mean": None, "n": 0}
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)),
            "mean": float(x.mean()), "n": int(len(x))}


def _gap_adjacent_mask(ts_ms, ok, near_s=GAP_NEAR_S):
    """각 행이 수신 공백(ok==0 이거나 1초 격자 구멍) 전후 near_s 초 안인가."""
    ts = np.asarray(ts_ms, np.int64)
    bad = ts[np.asarray(ok) <= 0]
    if len(ts) > 1:
        d = np.diff(ts)
        hole = np.nonzero(d > 2000)[0]
        bad = np.concatenate([bad, ts[hole], ts[hole + 1]])
    if not len(bad):
        return np.zeros(len(ts), bool)
    bad = np.sort(bad)
    pos = np.searchsorted(bad, ts)
    big = np.iinfo(np.int64).max
    left = np.where(pos > 0, np.abs(ts - bad[np.maximum(pos - 1, 0)]), big)
    right = np.where(pos < len(bad), np.abs(bad[np.minimum(pos, len(bad) - 1)] - ts), big)
    return np.minimum(left, right) <= near_s * 1000


def impact_bps(symbol, notional_usd, side="both", window_days=7, stride=10, data_dir=DATA_DIR):
    """Taker cost vs mid (half-spread + depth walk, fee excluded) over the window.

    H13: 수신 공백은 변동성이 큰 때 몰린다.  공백 행 자체는 측정할 수 없으므로, 공백 **인접** 행의
    비용을 따로 내서(``gap_adjacent_*``) 호출자가 전체 평균보다 큰 쪽을 쓸 수 있게 한다."""
    df = load(symbol, data_dir, window_days)
    full_ts = df["ts"].to_numpy(np.int64) if len(df) else np.zeros(0, np.int64)
    full_ok = df["ok"].to_numpy() if len(df) else np.zeros(0)
    near_all = _gap_adjacent_mask(full_ts, full_ok) if len(df) else np.zeros(0, bool)
    keep = (df["ok"] > 0).to_numpy() if len(df) else np.zeros(0, bool)
    df = df[keep].iloc[::max(1, stride)]
    near = near_all[keep][::max(1, stride)] if len(near_all) else np.zeros(0, bool)
    if df.empty:
        return {**_stats([]), "exhausted_frac": None, "gap_adjacent_mean": None, "gap_adjacent_n": 0}
    mid = ((df["bid"] + df["ask"]) / 2).to_numpy()
    costs, exh = [], []
    for sd in (("buy", "sell") if side == "both" else (side,)):
        px, qty = _side_arrays(df, sd)
        c, e = walk_cost(px, qty, mid, float(notional_usd), sd)
        costs.append(c)
        exh.append(e)
    out = _stats(np.concatenate(costs))
    out["exhausted_frac"] = float(np.concatenate(exh).mean())
    nn = np.concatenate([near] * len(costs))
    cc = np.concatenate(costs)
    sel = cc[nn & np.isfinite(cc)]
    out["gap_adjacent_n"] = int(len(sel))
    out["gap_adjacent_mean"] = float(sel.mean()) if len(sel) else None
    return out


def spread_stats(symbol, window_days=7, stride=1, data_dir=DATA_DIR):
    df = load(symbol, data_dir, window_days)
    df = df[df["ok"] > 0].iloc[::max(1, stride)]
    if df.empty:
        return {"spread_bps": _stats([]), "touch_usd_median": None, "depth10_usd_median": None, "rows": 0}
    mid = (df["bid"] + df["ask"]) / 2
    sp = ((df["ask"] - df["bid"]) / mid * 1e4).to_numpy()
    touch = (df["bp0"] * df["bq0"] + df["ap0"] * df["aq0"]) / 2
    d10 = sum(df[f"bp{i}"].fillna(0) * df[f"bq{i}"].fillna(0) + df[f"ap{i}"].fillna(0) * df[f"aq{i}"].fillna(0)
              for i in range(LEVELS)) / 2
    return {"spread_bps": _stats(sp), "touch_usd_median": float(np.median(touch)),
            "depth10_usd_median": float(np.median(d10)), "rows": int(len(df))}


# --------------------------------------------------------------------------------------------
# passive (maker) fill simulation
# --------------------------------------------------------------------------------------------
def _valid_starts(g, horizon, stride, strict=True):
    """strict: 창 안에 결측 초가 하나도 없는 시작점(과거 동작).  strict=False(H13): 시작·종료 행만 유효하면
    창 중간의 수신 공백을 허용한다 — 공백 초는 그 가격이 터치가 아니다/거래 없음으로 처리되어
    체결확률을 낮추는 쪽(보수적)으로만 작용한다."""
    n = g["n"]
    if n <= horizon + 1:
        return np.zeros(0, np.int64)
    s = np.arange(0, n - horizon - 1, max(1, stride))
    if strict:
        bad = np.concatenate([[0], np.cumsum(~g["ok"])])
        okw = (bad[s + horizon + 1] - bad[s]) == 0
    else:
        okw = g["ok"][s] & g["ok"][s + horizon]
    s = s[okw]
    q0 = g["bq0"][s] * g["aq0"][s]
    return s[np.isfinite(q0) & (q0 > 0)]


def _simulate(g, s, notional, horizon, side):
    """Fill fraction per start + per-start cost components (bps) for one side."""
    mid = (g["bid"] + g["ask"]) / 2
    if side == "buy":
        P, Q = g["bid"][s], g["bq0"][s]
        touch_px, vol, through_px = g["bid"], g["sell_vol_touch"], g["sell_px_min"]
    else:
        P, Q = g["ask"][s], g["aq0"][s]
        touch_px, vol, through_px = g["ask"], g["buy_vol_touch"], g["buy_px_max"]
    q = notional / P
    cum = np.zeros(len(s))
    frac = np.zeros(len(s))
    tol = 1e-9 * P
    for k in range(1, horizon + 1):
        j = s + k
        at = np.abs(touch_px[j - 1] - P) <= tol          # our price was the touch at interval start
        cum += np.where(at, np.nan_to_num(vol[j]), 0.0)
        f = np.clip((cum - Q) / q, 0.0, 1.0)
        tp = through_px[j]
        thr = (tp < P - tol) if side == "buy" else (tp > P + tol)   # NaN -> False
        f = np.where(thr, 1.0, f)
        frac = np.maximum(frac, f)
        if frac.min() >= 1.0:
            break
    m0, mh = mid[s], mid[s + horizon]
    sg = 1.0 if side == "buy" else -1.0
    adverse = sg * (m0 - mh) / m0 * 1e4            # filled buy: price fell afterwards
    drift_nf = sg * (mh - m0) / m0 * 1e4           # unfilled buy: price ran away
    ts = "buy" if side == "buy" else "sell"
    px, qty = _side_arrays(g, ts, rows=s + horizon)
    wc, _ = walk_cost(px, qty, mh, notional, ts)
    taker_leg = np.maximum(TAKER_FLOOR_BPS, TAKER_FEE_BPS + wc)
    fill_leg = sg * (P - m0) / m0 * 1e4 + MAKER_FEE_BPS
    shortfall = frac * fill_leg + (1 - frac) * (drift_nf + taker_leg)
    return frac, adverse, drift_nf, taker_leg, shortfall


def _wmean(x, w):
    sw = w.sum()
    return float((x * w).sum() / sw) if sw > 0 else None


def _estimate(g, s, notional_usd, H):
    parts = {sd: _simulate(g, s, float(notional_usd), H, sd) for sd in ("buy", "sell")}
    frac = np.concatenate([parts[sd][0] for sd in parts])
    adv = np.concatenate([parts[sd][1] for sd in parts])
    dnf = np.concatenate([parts[sd][2] for sd in parts])
    tl = np.concatenate([parts[sd][3] for sd in parts])
    sf = np.concatenate([parts[sd][4] for sd in parts])
    p = float(frac.mean())
    adverse = _wmean(adv, frac)
    drift_nf = _wmean(dnf, 1 - frac)
    taker_fb = _wmean(tl, 1 - frac)
    if taker_fb is None:
        taker_fb = float(tl.mean())
    spec = MAKER_FEE_BPS + max(adverse or 0.0, 0.0) + (1 - p) * (taker_fb + max(drift_nf or 0.0, 0.0))
    shortfall = float(np.nanmean(sf))
    return {"p_fill": p, "p_fill_buy": float(parts["buy"][0].mean()), "p_fill_sell": float(parts["sell"][0].mean()),
            "adverse_bps": adverse, "nonfill_drift_bps": drift_nf, "taker_fallback_bps": taker_fb,
            "cost_spec_bps": float(spec), "cost_shortfall_bps": shortfall,
            "cost_bps": float(max(spec, shortfall, MIN_COST_BPS))}


def maker_estimate(symbol, notional_usd, horizon_s=300, window_days=7, stride=30, data_dir=DATA_DIR):
    df = load(symbol, data_dir, window_days)
    g = grid(df)
    H = int(round(horizon_s / ROW_S))
    base = {"symbol": symbol, "notional_usd": float(notional_usd), "horizon_s": H * ROW_S}
    if g is None:
        return {**base, "n_starts": 0, "cost_bps": TAKER_FLOOR_BPS, "p_fill": None}
    s_all = _valid_starts(g, H, stride, strict=False)
    s_strict = _valid_starts(g, H, stride, strict=True)
    if not len(s_all):
        return {**base, "n_starts": 0, "cost_bps": TAKER_FLOOR_BPS, "p_fill": None}
    est = _estimate(g, s_all, notional_usd, H)
    out = {**base, "n_starts": int(len(s_all)), "n_starts_strict": int(len(s_strict)),
           "gap_window_frac": float(1.0 - len(s_strict) / len(s_all))}
    # H13: 과거 동작(공백 창 제외)의 값과 비교해 편향을 드러내고, 더 비싼 쪽을 쓴다(비용은 더 엄격해지기만 한다).
    cost = est["cost_bps"]
    if len(s_strict):
        est_s = _estimate(g, s_strict, notional_usd, H)
        out["cost_bps_strict_windows"] = est_s["cost_bps"]
        out["gap_bias_bps"] = est["cost_bps"] - est_s["cost_bps"]
        cost = max(cost, est_s["cost_bps"])
    # H13: 표본 크기 — 시작점은 stride 초 간격이라 horizon 안에서 겹친다.  겹치지 않는 창 수로 환산하고,
    # 시작점이 걸친 서로 다른 날 수도 센다(하루치 변동성 국면에 갇힌 표본을 거른다).
    day = ((g["t0"] // 1000 + s_all) // 86400).astype(np.int64)
    out["n_eff_windows"] = float(len(s_all) * max(1, stride) / max(1, H))
    out["cover_days"] = int(len(np.unique(day)))
    out.update(est)
    out["cost_bps"] = float(max(cost, MIN_COST_BPS))
    return out


# --------------------------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------------------------
def rebalance_cost_bps(symbol, notional_usd, mode="taker", horizon_s=600, window_days=7, data_dir=DATA_DIR):
    """Per-side rebalance cost.  mode: taker | maker | best (min of the two).
    usable=False and bps = PERP_COST_BPS_SIDE until >= MIN_DAYS of valid samples
    (maker/best additionally need MIN_MAKER_STARTS windows, MIN_MAKER_EFF non-overlapping windows
    and MIN_COVER_DAYS distinct days)."""
    if mode not in ("taker", "maker", "best"):
        raise ValueError(f"mode {mode!r}")
    days = data_days(symbol, data_dir)
    out = {"bps": float(TAKER_FLOOR_BPS), "usable": False, "days": round(days, 3), "mode": mode,
           "symbol": symbol, "notional_usd": float(notional_usd), "source": "floor"}
    if days < MIN_DAYS:
        out["reason"] = f"only {days:.2f} days of L2 data (< {MIN_DAYS:g})"
        return out
    imp = impact_bps(symbol, notional_usd, "both", window_days, data_dir=data_dir)
    m = imp["mean"] if imp["mean"] is not None else 1e9
    # H13: 공백 인접 표본(변동성 국면)이 더 비싸면 그쪽을 쓴다.
    if imp.get("gap_adjacent_n", 0) >= GAP_NEAR_MIN_N and imp.get("gap_adjacent_mean") is not None:
        out["taker_gap_adjacent_mean_bps"] = imp["gap_adjacent_mean"]
        m = max(m, imp["gap_adjacent_mean"])
    taker = max(TAKER_FLOOR_BPS, TAKER_FEE_BPS + m)
    out["taker_bps"] = float(taker)
    bps = taker
    if mode in ("maker", "best"):
        me = maker_estimate(symbol, notional_usd, horizon_s, window_days, data_dir=data_dir)
        out["maker"] = me
        if me["n_starts"] < MIN_MAKER_STARTS:
            out["reason"] = f"only {me['n_starts']} maker windows (< {MIN_MAKER_STARTS})"
            return out
        if me.get("n_eff_windows", 0) < MIN_MAKER_EFF or me.get("cover_days", 0) < min(MIN_COVER_DAYS, int(np.ceil(window_days))):
            out["reason"] = (f"maker sample too concentrated: {me.get('n_eff_windows', 0):.0f} non-overlapping windows "
                             f"(< {MIN_MAKER_EFF}), {me.get('cover_days', 0)} days (< {min(MIN_COVER_DAYS, int(np.ceil(window_days)))})")
            return out
        bps = me["cost_bps"] if mode == "maker" else min(taker, me["cost_bps"])
    out["bps"] = float(max(bps, MIN_COST_BPS))
    out["usable"] = True
    out["source"] = "own_l2"
    return out


# --------------------------------------------------------------------------------------------
# liquidity-bucket costs for symbols without L2 data (H2)
# --------------------------------------------------------------------------------------------
def bucket_of(liq_rank):
    """liq_rank(0 = 가장 유동적) -> 버킷 번호 0..len(BUCKET_EDGES)."""
    if liq_rank is None or not np.isfinite(liq_rank):
        return len(BUCKET_EDGES)               # 모르면 가장 얇은 버킷
    for i, e in enumerate(BUCKET_EDGES):
        if liq_rank < e:
            return i
    return len(BUCKET_EDGES)


def build_bucket_table(notional_usd, rank_by_symbol, mode="taker", data_dir=DATA_DIR, results=None):
    """L2 가 있는 심볼의 usable 비용을 유동성 버킷별로 모아 보수적 표를 만든다.

    * 버킷 비용 = 그 버킷 관측값의 **최댓값**(중앙값이 아니다)
    * 버킷은 얇아질수록 비싸지기만 한다(누적 최댓값)
    * 관측이 없는 버킷은 직전(더 유동적인) 버킷 x BUCKET_STEP_UP, 항상 TAKER_FLOOR_BPS 이상
    ``results``: {symbol: rebalance_cost_bps 결과} 를 주면 디스크를 읽지 않는다(테스트·재사용용).
    -> {"bps": [버킷별], "n_obs": [버킷별 관측 수], "estimated": [버킷별 bool]}"""
    nb = len(BUCKET_EDGES) + 1
    obs = [[] for _ in range(nb)]
    if results is None:
        results = {}
        for sym in symbols(data_dir):
            if sym in rank_by_symbol:
                results[sym] = rebalance_cost_bps(sym, notional_usd, mode, data_dir=data_dir)
    for sym, r in results.items():
        if r.get("usable") and sym in rank_by_symbol:
            obs[bucket_of(rank_by_symbol[sym])].append(float(r["bps"]))
    bps, est, run = [], [], float(TAKER_FLOOR_BPS)
    for b in range(nb):
        if obs[b]:
            run = max(run, max(obs[b]))
            est.append(False)
        else:
            run = max(run * (BUCKET_STEP_UP if b > 0 else 1.0), TAKER_FLOOR_BPS)
            est.append(True)
        bps.append(float(run))
    return {"bps": bps, "n_obs": [len(o) for o in obs], "estimated": est, "notional_usd": float(notional_usd),
            "mode": mode}


def cost_for_symbol(symbol, notional_usd, liq_rank=None, table=None, mode="taker", data_dir=DATA_DIR):
    """심볼별 편도 비용(bps).  자체 L2 표본이 usable 이면 그 값, 아니면 유동성 버킷 값(table), 둘 다 없으면
    TAKER_FLOOR_BPS.  어느 경우에도 TAKER_FLOOR_BPS 미만으로 내려가지 않는다.
    -> {"bps", "source": "own_l2"|"bucket"|"floor", "bucket"}"""
    r = rebalance_cost_bps(symbol, notional_usd, mode, data_dir=data_dir)
    if r["usable"]:
        return {"bps": float(max(r["bps"], TAKER_FLOOR_BPS)), "source": "own_l2", "bucket": bucket_of(liq_rank)}
    if table is not None and liq_rank is not None:
        b = bucket_of(liq_rank)
        return {"bps": float(max(table["bps"][b], TAKER_FLOOR_BPS)), "source": "bucket", "bucket": b}
    return {"bps": float(TAKER_FLOOR_BPS), "source": "floor", "bucket": bucket_of(liq_rank)}


# --------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------
def _f(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _usd(x):
    if x is None:
        return "–"
    if x >= 1e6:
        return f"${x / 1e6:.2f}M"
    return f"${x / 1e3:.0f}k" if x >= 1e4 else f"${x:,.0f}"


def build_report(data_dir=DATA_DIR, window_days=7, syms=None, horizons=(300, 1800), maker_notional=10_000):
    syms = syms or symbols(data_dir)
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC")
    rows, js = [], {}
    for sym in syms:
        days = data_days(sym, data_dir)
        sp = spread_stats(sym, window_days, data_dir=data_dir)
        imp = {n: impact_bps(sym, n, "both", window_days, data_dir=data_dir) for n in (1_000, 10_000, 100_000)}
        mk = {h: maker_estimate(sym, maker_notional, h, window_days, data_dir=data_dir) for h in horizons}
        rc = rebalance_cost_bps(sym, maker_notional, "best", horizons[0], window_days, data_dir)
        js[sym] = {"days": days, "spread": sp, "impact": imp, "maker": mk, "rebalance_best": rc}
        rows.append((sym, days, sp, imp, mk, rc))
        _CACHE.clear()
    L = [f"# 체결비용 모델 (L2 기반) — {now}", "",
         "**연구용 데이터 수집·모델링 결과다. 전략 채점에 쓰지 않는다.** "
         f"심볼별 유효 1초 표본이 {MIN_DAYS:g}일 미만이면 `rebalance_cost_bps()`는 `usable=False`와 "
         f"테이커 대체값 {TAKER_FLOOR_BPS:g} bps(`mhconfig.PERP_COST_BPS_SIDE`)를 돌려준다.", "",
         f"- 데이터: `{data_dir}` · 분석 창: 최근 {window_days}일 · 심볼 {len(rows)}개",
         f"- 수수료 가정: 메이커 {MAKER_FEE_BPS:g} bps/편도, 테이커 {TAKER_FEE_BPS:g} bps/편도, "
         f"테이커 하한 {TAKER_FLOOR_BPS:g} bps, 전체 하한 {MIN_COST_BPS:g} bps",
         "- 임팩트: 기록된 상위 10호가를 걸어 올라간 평균 체결가 vs 중간가(반스프레드 포함, 수수료 제외). "
         "10호가를 넘는 물량은 `최악호가 + (최악−최우선)`으로 보수적 외삽.",
         "- 메이커 추정: 터치 가격에 수동 주문을 걸었다고 가정하고, 앞선 대기물량(터치 잔량 전부, 취소 없음 가정)을 "
         "이후 그 가격에서 체결된 테이커 물량이 다 소진해야 체결로 본다(가격을 뚫고 체결되면 전량 체결). "
         "역선택은 체결 조건부 중간가 불리 이동(스프레드 이득은 인정하지 않음), 미체결분은 만기에 테이커로 "
         "청산(호가 walk + 테이커 수수료, 하한 6.5 bps) + 미체결 조건부 불리 이동을 더한다. "
         "최종 비용은 공식식·실행부족분(shortfall) 중 큰 값, 최소 2.5 bps.", ""]
    L += ["## 스프레드·임팩트 (양방향 합산, bps)", "",
          "| 심볼 | 데이터(일) | 스프레드 중앙/p90 | 터치 깊이 | 10호가 깊이 | $1k 중앙/p90 | $10k 중앙/p90 | $100k 중앙/p90 | $100k 10호가 초과 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for sym, days, sp, imp, mk, rc in rows:
        s = sp["spread_bps"]
        cells = [f"{_f(imp[n]['median'])}/{_f(imp[n]['p90'])}" for n in (1_000, 10_000, 100_000)]
        ex = imp[100_000]["exhausted_frac"]
        L.append(f"| {sym} | {days:.2f} | {_f(s['median'])}/{_f(s['p90'])} | {_usd(sp['touch_usd_median'])} | "
                 f"{_usd(sp['depth10_usd_median'])} | " + " | ".join(cells) + f" | {_f(ex * 100 if ex is not None else None, 1)}% |")
    L += ["", f"## 메이커 추정 (${maker_notional:,.0f}, 양방향 평균)", "",
          "| 심볼 | 만기(s) | 표본 | 체결확률 | 역선택 | 미체결 이동 | 대체 테이커 | 공식식 | shortfall | **유효비용** |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for sym, days, sp, imp, mk, rc in rows:
        for h, m in mk.items():
            L.append(f"| {sym} | {h} | {m['n_starts']} | {_f(m.get('p_fill'), 3)} | {_f(m.get('adverse_bps'))} | "
                     f"{_f(m.get('nonfill_drift_bps'))} | {_f(m.get('taker_fallback_bps'))} | "
                     f"{_f(m.get('cost_spec_bps'))} | {_f(m.get('cost_shortfall_bps'))} | **{_f(m.get('cost_bps'))}** |")
    L += ["", f"## rebalance_cost_bps(${maker_notional:,.0f}, mode='best', 만기 {horizons[0]}s)", "",
          "| 심볼 | bps | usable | 일수 | 비고 |", "|---|---:|:---:|---:|---|"]
    n_ok = 0
    for sym, days, sp, imp, mk, rc in rows:
        n_ok += bool(rc["usable"])
        L.append(f"| {sym} | {_f(rc['bps'])} | {'예' if rc['usable'] else '아니오'} | {rc['days']:.2f} | "
                 f"{rc.get('reason', '')} |")
    L += ["", "## 해석", ""]
    if not rows:
        L.append("기록된 L2 데이터가 아직 없다. `v133-evo-l2rec` 서비스가 돌기 시작하면 다음 리포트부터 수치가 채워진다.")
    elif n_ok == 0:
        L.append(f"모든 심볼이 아직 {MIN_DAYS:g}일 기준에 못 미쳐 `usable=False`다. 위 수치는 표본이 짧아 참고용일 뿐이며, "
                 "특히 메이커 체결확률·역선택은 장중 변동성 국면에 크게 좌우되므로 최소 1주 이상 누적 후에만 판단한다.")
    else:
        L.append(f"{n_ok}/{len(rows)}개 심볼이 사용 가능 상태다. 사용 가능해도 메이커 비용은 보수 가정(취소 없는 대기열, "
                 "스프레드 이득 불인정) 위의 값이므로 실제보다 비싸게 잡혀 있을 가능성이 높다.")
    return "\n".join(L) + "\n", js


# --------------------------------------------------------------------------------------------
# arena fill-cost table export (wave 3)
# --------------------------------------------------------------------------------------------
ARENA_TABLE = os.path.join(C.STATE_DIR, "fill_cost_table.json")


def build_arena_table(notional_usd=10_000, data_dir=DATA_DIR, results=None, now_ms=None):
    """src/arena.py 가 읽는 per-side 비용 하한표 ``{"by_symbol": {SYM: bps}, "default_bps": bps}``.

    * L2 로 usable 한 심볼은 자기 추정값(taker 모드, 수수료·반스프레드 포함)
    * default_bps = usable 추정값의 **최댓값**(보수적 버킷 최대) — 표에 없는 심볼은 가장 비싼 쪽으로
    * 모든 값 >= TAKER_FLOOR_BPS (아레나는 더 비싸지기만 한다)
    * usable 심볼이 하나도 없으면 (None, 사유) — 파일을 쓰지 않는다
    ``results``: {symbol: rebalance_cost_bps 결과} (테스트·재사용).  -> (doc|None, reason)"""
    if results is None:
        results = {sym: rebalance_cost_bps(sym, notional_usd, "taker", data_dir=data_dir)
                   for sym in symbols(data_dir)}
    if not results:
        return None, "no L2 data recorded"
    ok = {s: r for s, r in results.items() if r.get("usable")}
    if not ok:
        why = sorted({str(r.get("reason", "?")) for r in results.values()})[:3]
        return None, "model reports usable=False for all %d symbols (%s)" % (len(results), "; ".join(why))
    by = {s: float(max(r["bps"], TAKER_FLOOR_BPS)) for s, r in ok.items()}
    days = [float(r.get("days", 0.0)) for r in results.values()]
    import time as _t
    now_ms = int(_t.time() * 1000) if now_ms is None else int(now_ms)
    doc = {"by_symbol": by, "default_bps": float(max(max(by.values()), TAKER_FLOOR_BPS)),
           "generated_ms": now_ms, "notional_usd": float(notional_usd), "mode": "taker",
           "floor_bps": float(TAKER_FLOOR_BPS),
           "data_span": {"symbols_total": len(results), "symbols_usable": len(ok),
                         "days_min": min(days), "days_max": max(days), "window_days": 7,
                         "data_dir": data_dir}}
    return doc, "ok"


def write_arena_table(doc, path=ARENA_TABLE):
    """Atomic write (temp + os.replace)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(tmp, path)
    return path


def export_arena_table(argv=None):
    ap = argparse.ArgumentParser(prog="mh.fillmodel export-arena-table")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out", default=ARENA_TABLE)
    ap.add_argument("--notional", type=float, default=100.0,
                    help="USD notional of the arena fills (default 100 = PAPER_NOTIONAL_USD scale)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    doc, why = build_arena_table(a.notional, a.data_dir)
    if doc is None:
        print("not written: " + why)
        return 1
    print(json.dumps({k: v for k, v in doc.items() if k != "by_symbol"}, ensure_ascii=False))
    print("by_symbol: %d symbols, min %.2f max %.2f bps" % (len(doc["by_symbol"]), min(doc["by_symbol"].values()),
                                                         max(doc["by_symbol"].values())))
    if a.dry_run:
        print("dry-run: nothing written")
        return 0
    print("wrote " + write_arena_table(doc, a.out))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "export-arena-table":
        return export_arena_table(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out", default=REPORT)
    ap.add_argument("--json", default=None, help="optional json dump path")
    ap.add_argument("--window-days", type=float, default=7)
    ap.add_argument("--symbols", default=None)
    ap.add_argument("--horizons", default="300,1800", help="maker horizons in seconds (first one used for rebalance)")
    ap.add_argument("--notional", type=float, default=10_000, help="maker / rebalance notional USD")
    a = ap.parse_args(argv)
    syms = [s.strip().upper() for s in a.symbols.split(",")] if a.symbols else None
    hz = tuple(int(x) for x in a.horizons.split(","))
    md, js = build_report(a.data_dir, a.window_days, syms, hz, a.notional)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        f.write(md)
    os.replace(tmp, a.out)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(js, f, indent=1, default=float)
    print(f"wrote {a.out} ({len(js)} symbols)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
