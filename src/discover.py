#!/usr/bin/env python3
"""축 1 (2026-11-15): 오프라인 알파 발굴 워커.

무엇을 하는가
  1. 축적된 2초 틱 parquet(``config.TICKS``)과 V133 19소스 히스토리
     (``state/v133_signal_history.jsonl``)를 메모리에 올린다.
  2. 라벨: 종목별·호라이즌별 미래 수익률(15 m/30 m/1 h/2 h/4 h)에서
     **시장 베타를 제거**한다 — 종목별 BTC 베타를 학습 구간에서 추정해 빼고,
     남은 값에서 같은 시각의 횡단면 중앙값을 다시 뺀다.  그래서 남은 알파는
     "그냥 시장이 올라서 번 것"이 아니다.
  3. 탐색 (2026-11-21 WP-C, D11: 3분할): 학습 구간(앞 50 %)에서만 방향·문턱·순위
     (보유 간격 샘플 t)를 정하고, 상위 피처의 2·3개 조합(동일가중)까지 확장한다.
  4. 검증: 검증 구간(50-75 %, 엠바고)에서 OOS 알파 t값·거래 수로 거르고 청산 설정을
     고른 뒤, 고른 설정 하나만 손대지 않은 시험 구간(75-100 %)에서 **아레나와 동일한
     비용·청산 모델**로 한 번 정확 시뮬레이션하고 BH-FDR 를 건다.  시험 구간을
     통과한 규칙만 주입한다.
  5. 주입: 통과 규칙만 ``disc_rule`` 가족의 후보로 DB 에 넣는다. 아레나는 60초
     안에 자동으로 읽는다 (재시작 불필요).

안전장치
  * 아레나 틱 부담 0: 다른 프로세스이며, ``flock`` 으로 중복 실행을 막고
    systemd 에서 ``Nice=19``, ``MemoryMax=14G``, CPUQuota 로 격리한다.
  * 진화 사이클(짝수시 :00~)과 겹치지 않게 홀수시 :30 에만 돈다.
  * 실계좌 주문 경로 없음 — 신호 규칙만 DB 에 쓴다.

실행:
    /opt/v133_evo/venv/bin/python /opt/v133_evo/src/discover.py --hours 8
    ... --dry-run     # DB 주입 없이 발굴 결과만 리포트
"""
import argparse
try:
    import fcntl                      # POSIX only (the server); absent on Windows dev boxes
except ImportError:                   # pragma: no cover
    fcntl = None
import glob
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone

import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("EVO_BASE", "/opt/v133_evo")

import config  # noqa: E402
import disc_bridge  # noqa: E402
import ledger  # noqa: E402
import strategies  # noqa: E402

STATUS = os.path.join(config.STATE, "discover_status.json")
REPORT = os.path.join(config.REPORTS, "discover_latest.json")
LOCK = os.path.join(config.STATE, "discover.lock")

log = logging.getLogger("discover")

# Screenable row features.  Multi-timeframe context (ret_900s/3600s/14400s,
# atr_3600s, flow_*, pos_range_*) is written by mtf.py, so the offline search
# reads the same context the live arena does.
FEATURES = [
    "spread_bps", "imb_l1", "imb_l5", "imb_l25", "depth_usd_25",
    "ret_5s", "ret_15s", "ret_30s", "ret_60s", "ret_180s", "ret_300s",
    "ret_900s", "ret_3600s", "ret_14400s",
    "vol_60s", "vol_300s", "vol_ratio", "range_60s_bps", "pos_range_60s",
    "delta_60s", "buy_ratio_60s", "trades_60s", "oi_d60", "oi_d300",
    "funding_bps", "liq_long_60s", "liq_short_60s",
    "rel_ret_60s", "btc_ret_30s", "btc_ret_60s",
    "whale_net_60s", "whale_cnt_60s", "whale_burst",
    "vpin_60s", "vpin_300s", "vpin_trend", "wall_imb", "wall_imb_d60", "depth_surge",
    "atr_60s", "atr_300s", "atr_3600s", "range_3600s_bps",
    "pos_range_3600s", "pos_14400s", "flow_900s", "flow_3600s",
]
CLIP_Z = 6.0

# Globals handed to the fork workers through COW (never pickled).
G = {}


warnings.filterwarnings("ignore", category=RuntimeWarning)


def setup_logging():
    os.makedirs(config.LOGS, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    fh = logging.FileHandler(os.path.join(config.LOGS, "discover.log"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(sh)


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"), default=float)
    os.replace(tmp, path)


# ---------------------------------------------------------------- data loading
def _col_type(pa, name):
    """Stored pyarrow type of a tick column (features.column_type, fallback)."""
    try:
        import features as _f
        fn = getattr(_f, "column_type", None)
        if fn is not None:
            return fn(name)
    except Exception:                                   # noqa: BLE001
        pass
    return pa.string() if name == "symbol" else (pa.int64() if name == "ts" else pa.float64())


def _null_col(pa, name, n, typ):
    try:
        import features as _f
        fn = getattr(_f, "null_column", None)
        if fn is not None:
            return fn(name, n)
    except Exception:                                   # noqa: BLE001
        pass
    return pa.nulls(int(n), type=typ)


def load_ticks(hours):
    """{ts (T,), symbols, mats: {name: (T,N) float32}, mid/bid/ask/spread}."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    now_ms = int(time.time() * 1000)
    cutoff = now_ms - int(hours * 3600 * 1000)
    files = []
    for day in sorted(os.listdir(config.TICKS)) if os.path.isdir(config.TICKS) else []:
        d = os.path.join(config.TICKS, day)
        if not os.path.isdir(d):
            continue
        for f in sorted(glob.glob(os.path.join(d, "*.parquet"))):
            try:
                if os.path.getmtime(f) * 1000 < cutoff:
                    continue
            except OSError:
                continue
            files.append(f)
    if not files:
        return None
    cols = list(dict.fromkeys(["symbol", "ts", "mid", "bid1", "ask1", "fv",
                               "bid1_usd", "ask1_usd"] + FEATURES + book_v2_cols()))
    parts = []
    for f in files:
        try:
            t = pq.read_table(f)
        except Exception as exc:
            log.warning("parquet %s unreadable: %r", f, exc)
            continue
        names = set(t.column_names)
        # one fixed, typed schema per file (arena review M3): fv is int16 in some files
        # and absent (null) in others, and a float/int mix cannot be concatenated.
        # symbol -> string, ts -> int64, every other column -> float64; a column the
        # file lacks becomes a float64 null column.
        # Types come from features.column_type / null_column (WP-A, the stored schema)
        # when available; otherwise string / int64 / float64.
        arrays = []
        for c in cols:
            want = _col_type(pa, c)
            if c in names:
                col = t[c]
                if col.type != want:
                    col = pc.cast(col, want, safe=False)
                arrays.append(col)
            else:
                arrays.append(pa.chunked_array([_null_col(pa, c, t.num_rows, want)]))
        t = pa.Table.from_arrays(arrays, names=cols)
        parts.append(t)
    if not parts:
        return None
    tbl = pa.concat_tables(parts, promote_options="default")
    ts = np.asarray(tbl["ts"].to_numpy(), dtype=np.int64)
    m = ts >= cutoff
    if not m.any():
        return None
    tbl = tbl.filter(pa.array(m))
    ts = np.asarray(tbl["ts"].to_numpy(), dtype=np.int64)
    syms = tbl["symbol"].to_pylist()
    uniq_ts, ts_idx = np.unique(ts, return_inverse=True)
    symbols = sorted({s for s in syms if s})
    if len(symbols) > config.DISCOVER_MAX_SYMBOLS:
        symbols = symbols[:config.DISCOVER_MAX_SYMBOLS]
    pos = {s: i for i, s in enumerate(symbols)}
    sidx = np.asarray([pos.get(s, -1) for s in syms], dtype=np.int64)
    ok = sidx >= 0
    T, N = len(uniq_ts), len(symbols)
    mats = {}
    for c in list(dict.fromkeys(["mid", "bid1", "ask1", "fv", "bid1_usd", "ask1_usd"]
                                + FEATURES + book_v2_cols())):
        arr = np.full((T, N), np.nan, dtype=np.float32)
        try:
            col = tbl[c]
            if not pa.types.is_floating(col.type):
                col = col.cast(pa.float64())
            if col.null_count:
                col = pc.fill_null(col, float("nan"))
            vals = col.to_numpy(zero_copy_only=False).astype(np.float64)
        except Exception as exc:
            log.warning("column %s unusable: %r", c, exc)
            continue
        arr[ts_idx[ok], sidx[ok]] = vals[ok].astype(np.float32)
        mats[c] = arr
    fix_liq_mats(mats)
    mats.pop("fv", None)
    return {"ts": uniq_ts, "symbols": symbols, "mats": mats,
            "span_h": (uniq_ts[-1] - uniq_ts[0]) / 3600000.0, "files": len(files)}


def fix_liq_mats(mats):
    """Liquidation-side correction for cells written before FEATURE_SCHEMA_VERSION 2.

    Seam E2 (WP-A features.py): cells whose row has no ``fv`` or ``fv < 2`` get every
    ``LIQ_SIGNED_COLUMNS`` column multiplied by -1, and every optional
    ``LIQ_SWAPPED_PAIRS`` pair (side-labelled USD sums) swapped.  Both default to (),
    so this is a no-op until features.py defines them.  Returns the fixed cell count.
    """
    try:
        import features as _features
    except Exception:                                   # noqa: BLE001
        return 0
    signed = tuple(getattr(_features, "LIQ_SIGNED_COLUMNS", ()) or ())
    swaps = tuple(tuple(p) for p in (getattr(_features, "LIQ_SWAPPED_PAIRS", None)
                                      or getattr(_features, "LIQ_SWAP_PAIRS", ()) or ())
                  if len(tuple(p)) == 2)
    if not signed and not swaps:
        return 0
    ref = next((mats[c] for c in ("mid", "bid1") if c in mats), None)
    if ref is None:
        return 0
    fv = mats.get("fv")
    if fv is None:
        old = np.ones(ref.shape, dtype=bool)
    else:
        with np.errstate(invalid="ignore"):
            old = ~(np.isfinite(fv) & (fv >= 2))
    for c in signed:
        if c in mats:
            mats[c] = np.where(old, -mats[c], mats[c]).astype(mats[c].dtype)
    for a, b in swaps:
        if a in mats and b in mats:
            xa, xb = mats[a].copy(), mats[b].copy()
            mats[a] = np.where(old, xb, xa).astype(xa.dtype)
            mats[b] = np.where(old, xa, xb).astype(xb.dtype)
    return int(old.sum())


def load_feed_matrix(ts, symbols):
    """(name, (T,N)) V133 vote matrices, forward-filled with the entry's own TTL."""
    path = os.path.join(config.STATE, "v133_signal_history.jsonl")
    if not os.path.exists(path):
        return {}, {"exists": False}
    srcs = list(getattr(config, "V133_SOURCES", ()))
    sipos = {s: i for i, s in enumerate(srcs)}
    T, N = len(ts), len(symbols)
    pos = {s: i for i, s in enumerate(symbols)}
    vals = {s: np.full((T, N), np.nan, dtype=np.float32) for s in srcs}
    cycles = 0
    vt_mix = {}             # seam WP-D: vote-time version of each line, passed through
    first = last = None
    try:
        fh = open(path, encoding="utf-8")
    except OSError:
        return {}, {"exists": False}
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except Exception:
                continue
            cts = int(doc.get("ts") or 0)
            if cts <= 0:
                continue
            first = cts if first is None else first
            last = cts
            cycles += 1
            # a line is never re-stamped: its availability is its own doc ts
            # (publish time for vt 2) and its own TTL, whatever its vt
            vk = str(doc.get("vt") or 1)
            vt_mix[vk] = vt_mix.get(vk, 0) + 1
            i0 = int(np.searchsorted(ts, cts, side="left"))
            if i0 >= T:
                continue
            sigs = doc.get("signals") or {}
            if not isinstance(sigs, dict):
                continue
            for sym, ent in sigs.items():
                j = pos.get(sym)
                if j is None or not isinstance(ent, dict):
                    continue
                votes = ent.get("votes")
                if not isinstance(votes, dict):
                    continue
                try:
                    ttl = float(ent.get("ttl_sec") or 0.0)
                except (TypeError, ValueError):
                    continue
                if ttl <= 0:
                    continue
                i1 = int(np.searchsorted(ts, cts + int(ttl * 1000.0), side="right"))
                if i1 <= i0:
                    continue
                for k, v in votes.items():
                    s = sipos.get(k)
                    if s is None:
                        continue
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if fv != fv:
                        continue
                    vals[srcs[s]][i0:i1, j] = fv
    span_h = ((last - first) / 3600000.0) if (first and last) else 0.0
    out = {("feed_" + s): m for s, m in vals.items() if np.isfinite(m).any()}
    return out, {"exists": True, "cycles": cycles, "span_hours": round(span_h, 2),
                 "features": len(out), "vt_mix": vt_mix}


# ------------------------------------------------------------------- features
def robust_norm(x, cols):
    """Per-symbol median / IQR scale over the rows in ``cols`` (train only)."""
    sub = x[cols]
    med = np.nanmedian(sub, axis=0)
    q1 = np.nanpercentile(sub, 25, axis=0)
    q3 = np.nanpercentile(sub, 75, axis=0)
    scale = (q3 - q1) / 1.349
    fallback = np.nanstd(sub, axis=0)
    scale = np.where((scale > 0) & np.isfinite(scale), scale, fallback)
    scale = np.where((scale > 0) & np.isfinite(scale), scale, 1.0)
    return med, scale


def zscore(x, med, scale):
    z = (x - med[None, :]) / scale[None, :]
    z = np.clip(z, -CLIP_Z, CLIP_Z)
    return np.where(np.isfinite(z), z, np.nan)


def forward_returns(mid, bars):
    T, N = mid.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    if bars <= 0 or bars >= T:
        return out
    with np.errstate(invalid="ignore", divide="ignore"):
        out[:-bars] = (mid[bars:] / mid[:-bars] - 1.0) * 1e4
    return out


def beta_adjust(fwd, fwd_btc, train_rows):
    """(alpha, betas): subtract each symbol's BTC beta fitted on train rows."""
    T, N = fwd.shape
    alpha = np.full_like(fwd, np.nan)
    betas = np.zeros(N, dtype=np.float64)
    b = fwd_btc
    for j in range(N):
        y = fwd[:, j]
        m = train_rows & np.isfinite(y) & np.isfinite(b)
        if m.sum() < 50:
            continue
        bb = b[m] - b[m].mean()
        var = float((bb * bb).mean())
        if var <= 0:
            continue
        beta = float(((y[m] - y[m].mean()) * bb).mean() / var)
        beta = max(-3.0, min(3.0, beta))
        betas[j] = beta
        alpha[:, j] = y - beta * b
    # remove whatever market factor is left cross-sectionally
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(alpha, axis=1)
    med = np.where(np.isfinite(med), med, 0.0)
    alpha = alpha - med[:, None]
    return alpha, betas


# --------------------------------------------------------------------- search
def _tail_stats(score, label, thr, rows, side):
    """(mean, t, trades, symbols) of the entries a symmetric threshold rule takes.

    ``symbols`` is how many distinct symbols fired: a rule whose whole edge comes
    from one low-cap spike is not alpha, so the screen requires breadth too.
    """
    if side > 0:
        m = (score >= thr) & rows[:, None]
    else:
        m = (score <= -thr) & rows[:, None]
    m = m & np.isfinite(label)
    n = int(m.sum())
    if n < 5:
        return 0.0, 0.0, 0, 0
    nsym = int((m.sum(axis=0) > 0).sum())
    v = label[m]
    n = v.size
    if n < 5:
        return 0.0, 0.0, 0, 0
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    t = mean / (sd / math.sqrt(n)) if sd > 0 else 0.0
    return mean, t, n, nsym


def _sampled_stats(score, label, thr, rows, side, step):
    """(mean, t, trades, symbols) of the entries a trader could actually take.

    A threshold that stays on for an hour produces thousands of *rows* in the
    tail, but one position per symbol can only be opened once per hold: sampling
    the tail at ``step`` bars is what the arena would realise (measured
    2026-11-15: the row-mean of a flow rule was +68 bps while the sampled entries
    of the same tail returned +42 and re-entering every 450 s gave -25).
    """
    step = max(1, int(step))
    vals, syms, pos = [], 0, 0
    T = score.shape[0]
    for j in range(score.shape[1]):
        col = score[:, j]
        if side > 0:
            hit = (col >= thr) & rows
        else:
            hit = (col <= -thr) & rows
        hit = hit & np.isfinite(label[:, j])
        if not hit.any():
            continue
        edges = np.flatnonzero(hit)
        syms += 1
        i = int(edges[0])
        while i < T:
            if hit[i]:
                vals.append(float(label[i, j]))
                pos += 1
            i += step
    n = len(vals)
    if n < 5:
        return 0.0, 0.0, n, syms
    a = np.asarray(vals, dtype=np.float64)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    return mean, (mean / (sd / math.sqrt(n)) if sd > 0 else 0.0), n, syms


def univariate_job(args):
    """One feature x horizon x quantile.

    2026-11-21 (WP-C, D11): side, threshold AND the ranking statistic (train_t, on
    entries sampled once per hold like the arena would take them) come from the
    train slice only.  The validation slice (``oos_*`` keys, kept for the report and
    genome format) only screens; the test slice is never read here.
    """
    j, h, q = args
    Z = G["Z"][j]
    A_tr, A_va = G["A_tr"][h], G["A_va"][h]
    train_rows, va_rows = G["train_h"][h], G["va_h"][h]
    feats = G["feats"]
    name = feats[j]
    zt = Z[train_rows]
    zt = zt[np.isfinite(zt)]
    if zt.size < 200:
        return None
    thr = float(np.quantile(zt, q))
    if thr <= 0.2:
        return None
    # training: which side carries the edge, and how big is it
    up_m, up_t, up_n, up_s = _tail_stats(Z, A_tr, thr, train_rows, +1)
    dn_m, dn_t, dn_n, dn_s = _tail_stats(-Z, A_tr, thr, train_rows, +1)
    side = 1 if up_m >= dn_m else -1
    train_mean = up_m if side > 0 else dn_m
    if train_mean <= 0:
        return None
    step = max(1, int(G["hold_bars"][h]))
    tr_m, tr_t, tr_n, _tr_s = _sampled_stats(Z, A_tr, thr, train_rows, side, step)
    if tr_m <= 0:
        return None
    va_m, va_t, va_n, va_s = _sampled_stats(Z, A_va, thr, va_rows, side, step)
    return {"feature": name, "side": side, "thr": round(thr, 4), "q": q,
            "horizon_sec": int(h),
            "train_bps": round(tr_m, 2), "train_t": round(tr_t, 2), "train_n": tr_n,
            "oos_bps": round(va_m, 2), "oos_t": round(va_t, 2),
            "oos_n": va_n, "oos_symbols": va_s, "oos_slice": "validation", "kind": "uni"}


def rank_key_train(r):
    """Ranking statistic of features/combos: train t x trade-count weight (D11)."""
    return -(float(r.get("train_t") or 0.0) * min(1.0, float(r.get("train_n") or 0) / 30.0))


def split_slices(T, bar_sec, fracs=None, embargo_sec=None):
    """Three disjoint time slices of T bars (D11).

    train = [0, tr_end - embargo), validation = [tr_end, va_end - embargo),
    test = [va_end, T).  Features are ranked on train, screened on validation, and
    the single chosen config of each finalist is judged once on the untouched test.
    """
    f1, f2 = fracs if fracs is not None else getattr(config, "DISCOVER_SPLIT_FRACS",
                                                       (0.5, 0.75))
    emb = int((config.DISCOVER_EMBARGO_SEC if embargo_sec is None else embargo_sec) / bar_sec)
    tr_end = int(T * float(f1))
    va_end = int(T * float(f2))
    return {"tr_end": tr_end, "va_start": tr_end, "va_end": va_end, "te_start": va_end,
            "T": int(T), "embargo_bars": emb}


def combo_job(args):
    """Equal-weight 2 or 3 feature score, centred so the threshold is a z level.

    Threshold and ranking from the train slice; the validation slice screens (D11).
    """
    idxs, h = args
    feats = G["feats"]
    signs = G["signs"]
    k = len(idxs)
    score = np.zeros_like(G["Z"][idxs[0]])
    for i in idxs:
        score = score + signs[i] * G["Z"][i]
    score = score / math.sqrt(k)
    rows_tr = G["train_h"][h]
    st = score[rows_tr]
    st = st[np.isfinite(st)]
    if st.size < 500:
        return None
    A_tr, A_va = G["A_tr"][h], G["A_va"][h]
    best = None
    for q in config.DISCOVER_TAIL_QS:
        thr = float(np.quantile(st, q))
        if thr <= 0.5:
            continue
        m, t, n, ns = _tail_stats(score, A_tr, thr, rows_tr, +1)
        if best is None or m > best[0]:
            best = (m, thr, q)
    if best is None or best[0] <= 0:
        return None
    _m_row, thr, q = best
    step = max(1, int(G["hold_bars"][h]))
    tr_m, tr_t, tr_n, _ = _sampled_stats(score, A_tr, thr, rows_tr, +1, step)
    if tr_m <= 0:
        return None
    va_m, va_t, va_n, va_s = _sampled_stats(score, A_va, thr, G["va_h"][h], +1, step)
    return {"feats": [(feats[i], signs[i]) for i in idxs], "thr": round(thr, 4), "q": q,
            "horizon_sec": int(h), "train_bps": round(tr_m, 2), "train_t": round(tr_t, 2),
            "train_n": tr_n,
            "oos_bps": round(va_m, 2), "oos_t": round(va_t, 2), "oos_n": va_n,
            "oos_symbols": va_s, "oos_slice": "validation", "kind": "combo%d" % k}


# --------------------------------------------------------- exact trade replay
def simulate_rule(entry_idx, side, e_px, bid, ask, tp, sl, hold_bars, spread,
                  cool_bars=0, with_idx=False, fill_delay=0):
    """Arena-equal exits for one rule on one symbol -> [(net_bps, reason), ...].

    Entry price is the touch of the book with the fixed slippage, exits are
    checked on every 2 s bar, TP/SL are gross bps, and the 11 bps round-trip fee
    is subtracted - the same model arena.py and strategies.simulate_series use.
    """
    out = []
    n = len(entry_idx)
    T = len(e_px)
    cost = config.FEE_BPS_ROUND_TRIP
    i = 0
    while i < n:
        # review minor 5: arena sim v2 fills ``fill_delay`` rows after the signal row
        start = int(entry_idx[i]) + int(fill_delay or 0)
        s = int(side[i])
        if start >= T:
            break
        px0 = float(e_px[start])
        if not np.isfinite(px0) or px0 <= 0:
            i += 1
            continue
        end = min(T, start + 1 + hold_bars)
        seg = bid[start + 1:end] if s > 0 else ask[start + 1:end]
        # a book that goes missing mid-trade is not a price: trade only the
        # contiguous finite prefix, so a NaN can never become a P&L
        bad = np.flatnonzero(~np.isfinite(seg))
        if bad.size:
            seg = seg[:int(bad[0])]
        if seg.size == 0:
            i += 1
            continue
        gross = (seg / px0 - 1.0) * 1e4 * s
        hit_tp = np.flatnonzero(gross >= tp)
        hit_sl = np.flatnonzero(gross <= -sl)
        j_tp = int(hit_tp[0]) if hit_tp.size else None
        j_sl = int(hit_sl[0]) if hit_sl.size else None
        if j_tp is not None and (j_sl is None or j_tp <= j_sl):
            j, reason = j_tp, "tp"
        elif j_sl is not None:
            j, reason = j_sl, "sl"
        else:
            j, reason = int(gross.size - 1), "time"
        if with_idx:      # + entry row, exit row (for the per-fill D9 slippage)
            out.append((float(gross[j]) - cost, reason, start, start + 1 + j))
        else:
            out.append((float(gross[j]) - cost, reason))
        limit = start + 1 + j + cool_bars - int(fill_delay or 0)
        k = i + 1
        while k < n and int(entry_idx[k]) <= limit:
            k += 1
        i = k
    return out


_SLIP_TBL = {"mtime": None, "tbl": {}}


def _slip_table():
    """Per-symbol one-way cost floor (mh fill model), same file/format as the arena."""
    import evolve as _evolve
    return _evolve.slip_cost_table()


def _fill_slip(mats, i, j, buy, table_bps, bid_usd, ask_usd):
    """Per-fill slippage at row i / symbol j via strategies.replay_fill_slip_bps."""
    T = mats["bid1"].shape[0]
    i = min(max(0, int(i)), T - 1)
    row = {"bid1": float(mats["bid1"][i, j]), "ask1": float(mats["ask1"][i, j])}
    for name, m in (("bid1_usd", bid_usd), ("ask1_usd", ask_usd)):
        v = float(m[i, j]) if m is not None else 0.0
        row[name] = v if v == v else 0.0
    fn = getattr(strategies, "replay_fill_slip_bps", None)
    if fn is None:
        return float(config.SLIP_BPS_FIXED)
    return max(float(config.SLIP_BPS_FIXED), float(fn(row, buy, table_bps=table_bps)))


def exact_validate(rule, data, start=None, end=None):
    """Exact replay with the arena's cost model of the entries in [start, end).

    ``start`` defaults to ``data["oos_i"]`` (legacy).  Exits may run past ``end``;
    callers that must not see later prices pass ``end = slice_end - hold_bars``.
    """
    mats = data["mats"]
    mid, bid, ask, spread = mats["mid"], mats["bid1"], mats["ask1"], mats["spread_bps"]
    bar = config.SNAPSHOT_SEC
    hold_bars = int(max(60.0, float(rule["hold"])) / bar)
    cool_bars = int(max(0.0, float(rule.get("cool") or 0.0)) / bar)
    tp, sl = float(rule["tp"]), float(rule["sl"])
    nets, reasons, syms = [], [], []
    bid_usd, ask_usd = mats.get("bid1_usd"), mats.get("ask1_usd")
    t_in, t_out = [], []
    ts_arr = data.get("ts")
    if ts_arr is None:
        ts_arr = np.arange(mid.shape[0], dtype=np.float64) * bar * 1000.0
    slip_tbl = _slip_table()
    fixed = float(config.SLIP_BPS_FIXED)
    # rebuild the score matrix for this rule
    Z = G["Z"]
    feats = G["feats"]
    idx = {f: i for i, f in enumerate(feats)}
    score = np.zeros_like(Z[0])
    for name, w in rule["feats"]:
        j = idx.get(name)
        if j is None:
            return None
        score = score + w * Z[j]
    score = score / math.sqrt(len(rule["feats"]))
    oos_start = data["oos_i"] if start is None else int(start)
    stop = len(score) if end is None else int(end)
    for j, sym in enumerate(data["symbols"]):
        col = score[:, j]
        ok = np.isfinite(col) & np.isfinite(spread[:, j]) & \
            (spread[:, j] <= float(rule["max_spread"]))
        rng_ok = (np.arange(len(col)) >= oos_start) & (np.arange(len(col)) < stop)
        long_i = np.flatnonzero(ok & (col >= rule["thr"]) & rng_ok)
        short_i = np.flatnonzero(ok & (col <= -rule["thr"]) & rng_ok)
        for side, idxs in ((1, long_i), (-1, short_i)):
            if idxs.size == 0:
                continue
            entry_px = np.where(side > 0, ask[:, j] * (1 + config.SLIP_BPS_FIXED / 1e4),
                                bid[:, j] * (1 - config.SLIP_BPS_FIXED / 1e4))
            got = simulate_rule(idxs, np.full(idxs.size, side), entry_px,
                                bid[:, j].astype(np.float64), ask[:, j].astype(np.float64),
                                tp, sl, hold_bars, spread[:, j], cool_bars, with_idx=True,
                                fill_delay=int(getattr(config, "FILL_DELAY_ROWS", 1)))
            tbl_bps = (slip_tbl.get(sym, slip_tbl.get("*")) if slip_tbl else None)
            for net, r, i_in, i_out in got:
                # D9 (wave 2): every fill pays the arena's per-fill slippage
                # (strategies.replay_fill_slip_bps = arena.fill_slip_bps: fixed or
                # cost-table floor + depth impact).  The entry price above already
                # carries the fixed slip, so only the excess is added for the entry;
                # the exit fill is charged in full.  Never cheaper than before.
                s_in = _fill_slip(mats, i_in, j, side > 0, tbl_bps, bid_usd, ask_usd)
                s_out = _fill_slip(mats, i_out, j, side < 0, tbl_bps, bid_usd, ask_usd)
                nets.append(net - max(0.0, s_in - fixed) - max(fixed, s_out))
                t_in.append(float(ts_arr[min(i_in, len(ts_arr) - 1)]))
                t_out.append(float(ts_arr[min(i_out, len(ts_arr) - 1)]))
                reasons.append(r)
                syms.append(sym)
    if not nets:
        return None
    a = np.asarray(nets, dtype=np.float64)
    n = a.size
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    sl_share = reasons.count("sl") / float(n)
    # review minor 5: time-clustered (CR2) + HAC p on entry times, as in evolve
    import evolve as _evolve
    cs = _evolve.cluster_stats(nets, t_in, t_out)
    return {"trades": n, "net_bps": round(mean, 2),
            "t_cl": round(cs["t_cl"], 3), "p_cl": cs["p_cl"], "t_hac": round(cs["t_hac"], 3),
            "p_prom": cs["p_prom"], "clusters": cs["clusters"],
            "median_net_bps": round(float(np.median(a)), 2),
            "tstat": round(mean / (sd / math.sqrt(n)), 2) if sd > 0 else 0.0,
            "win_rate": round(float((a > 0).mean()), 3),
            "sl_share": round(sl_share, 3),
            "symbols": len(set(syms)),
            "tp_share": round(reasons.count("tp") / float(n), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=config.DISCOVER_HOURS)
    ap.add_argument("--workers", type=int, default=config.DISCOVER_WORKERS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-feed", action="store_true")
    args = ap.parse_args()

    setup_logging()
    config.ensure_dirs()
    strategies.load_plugins()
    os.makedirs(config.STATE, exist_ok=True)
    lock_fh = open(LOCK, "w")
    if fcntl is not None:
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.warning("another discover run holds the lock; exiting")
            return 0

    t0 = time.time()
    log.info("discover start (hours=%.1f workers=%d dry=%s)", args.hours, args.workers,
             args.dry_run)
    data = load_ticks(args.hours)
    if not data or data["span_h"] < 0.5:
        log.warning("no usable tick history window")
        write_json_atomic(STATUS, {"ok": False, "error": "no history",
                                   "at": datetime.now(timezone.utc).isoformat()})
        return 1
    mats = data["mats"]
    T, N = mats["mid"].shape
    log.info("history: %.1f h, %d ticks x %d symbols (%d files)",
             data["span_h"], T, N, data["files"])

    feed_mats, feed_info = ({}, {"exists": False}) if args.no_feed else \
        load_feed_matrix(data["ts"], data["symbols"])
    if feed_mats and len(feed_info.get("vt_mix") or {}) > 1:
        # WP-D seam: vote-time versions 1 and 2 must not be pooled into one feature
        # matrix; while both coexist (72 h after a feeder deploy) the feed features
        # are left out of the search
        log.info("V133 feed history mixes vote-time versions %s — skipping its features",
                 feed_info.get("vt_mix"))
        feed_info["skipped"] = "mixed vt"
        feed_mats = {}
    if feed_mats:
        if feed_info.get("span_hours", 0.0) >= config.DISCOVER_MIN_FEED_HOURS:
            for k, v in feed_mats.items():
                mats[k] = v
                if k not in FEATURES:
                    FEATURES.append(k)
            log.info("V133 feed features: %d sources over %.1f h",
                     feed_info["features"], feed_info["span_hours"])
        else:
            log.info("V133 feed history too short (%.1f h) — skipping its features",
                     feed_info.get("span_hours", 0.0))
    feats = [f for f in FEATURES if f in mats]
    # wave 2: the six old book columns are the pre-fix (wrong) definition; once the
    # window carries the corrected *_v2 columns the search uses them INSTEAD
    feats, book_def = book_feature_set(feats, mats)
    log.info("order-book feature definition: %s", book_def)

    # ---- labels
    bar = config.SNAPSHOT_SEC
    btc_j = data["symbols"].index("BTCUSDT") if "BTCUSDT" in data["symbols"] else 0
    # 2026-11-21 (WP-C, D11): three slices — rank on train, screen on validation,
    # judge once on the untouched test slice
    sl = split_slices(T, bar)
    split = sl["tr_end"]
    embargo_bars = sl["embargo_bars"]
    train_rows = np.zeros(T, dtype=bool)
    train_rows[:max(1, split - embargo_bars)] = True
    oos_rows = np.zeros(T, dtype=bool)          # validation slice (legacy name)
    oos_rows[sl["va_start"]:max(sl["va_start"], sl["va_end"] - embargo_bars)] = True
    horizons = [int(h) for h in config.DISCOVER_HORIZONS_SEC]
    labels = build_labels(mats["mid"], btc_j, sl, horizons, bar)
    A_tr, A_va, train_h, va_h = labels["A_tr"], labels["A_va"], labels["train_h"], labels["va_h"]
    betas_by_h = labels["betas"]
    log.info("slices (bars): train <%d | valid %d-%d | test %d-%d (embargo %d)",
             split - embargo_bars, sl["va_start"], sl["va_end"] - embargo_bars,
             sl["te_start"], T, embargo_bars)
    log.info("train rows: %s", {h: int(train_h[h].sum()) for h in horizons})
    # ---- feature z-scores (train-only normalisation, per symbol)
    Z = []
    names = []
    norms = {}
    for f in feats:
        x = mats[f]
        if not np.isfinite(x).any():
            continue
        med, scale = robust_norm(x, train_rows)
        norms[f] = (med, scale)
        Z.append(zscore(x, med, scale))
        names.append(f)
    G.update({"Z": Z, "A_tr": A_tr, "A_va": A_va, "train_h": train_h, "va_h": va_h,
              "hold_bars": {h: int(h / bar) for h in horizons},
              "oos_rows": oos_rows, "feats": names, "horizons": horizons,
              "signs": None, "norms": norms})
    data["norms"] = norms
    log.info("features: %d, horizons: %s", len(names), horizons)

    # ---- 1. univariate scan (all cores)
    jobs = [(j, h, q) for j in range(len(names)) for h in horizons
            for q in config.DISCOVER_TAIL_QS]
    uni = []
    with _pool(args.workers) as ex:
        for r in ex.map(univariate_job, jobs, chunksize=8):
            if r:
                uni.append(r)
    uni.sort(key=rank_key_train)
    log.info("univariate candidates: %d (best by train t: valid %.2f bps t=%.2f)",
             len(uni), uni[0]["oos_bps"] if uni else 0.0, uni[0]["oos_t"] if uni else 0.0)
    for r in uni[:5]:
        log.info("  uni %-16s q%.3f h%5ds side%+d train %+6.2f OOS %+6.2f t %+5.2f n %d",
                 r["feature"], r["q"], r["horizon_sec"], r["side"], r["train_bps"],
                 r["oos_bps"], r["oos_t"], r["oos_n"])

    # ---- 2. combinations of the best univariate features
    top = []
    seen = set()
    for r in uni:
        if r["feature"] in seen:
            continue
        seen.add(r["feature"])
        top.append(r)
        if len(top) >= config.DISCOVER_TOP_UNIVARIATE:
            break
    fpos = {f: i for i, f in enumerate(names)}
    signs = [0.0] * len(names)
    for r in top:
        signs[fpos[r["feature"]]] = r["side"]
    G["signs"] = signs
    combos = []
    tops = [fpos[r["feature"]] for r in top if r["feature"] in fpos]
    cjobs = []
    for a in range(len(tops)):
        for b in range(a + 1, len(tops)):
            for h in horizons:
                cjobs.append(((tops[a], tops[b]), h))
    for a in range(len(tops)):
        for b in range(a + 1, len(tops)):
            for c in range(b + 1, len(tops)):
                for h in horizons:
                    cjobs.append(((tops[a], tops[b], tops[c]), h))
    with _pool(args.workers) as ex:
        for r in ex.map(combo_job, cjobs, chunksize=16):
            if r:
                combos.append(r)
    combos.sort(key=rank_key_train)
    log.info("combination candidates: %d", len(combos))

    # ---- 3. screen on the VALIDATION slice
    def passes(r):
        return (r["oos_n"] >= config.DISCOVER_MIN_TRADES
                and r.get("oos_symbols", 0) >= config.DISCOVER_MIN_SYMBOLS
                and r["oos_bps"] >= config.DISCOVER_MIN_OOS_ALPHA_BPS
                and r["oos_t"] >= config.DISCOVER_MIN_TSTAT)

    screened = [r for r in uni + combos if passes(r)]
    screened.sort(key=lambda r: -r["oos_t"])
    log.info("passed validation screen: %d", len(screened))

    # ---- 4. exact replay of the finalists (arena cost model): the exit config is
    # chosen on the validation slice, then that ONE config is judged on the test slice
    finalists = []
    data["oos_i"] = sl["va_start"]
    for r in screened[:max(config.DISCOVER_MAX_RULES * 3, 20)]:
        r2 = judge_finalist(r, data, sl)
        if r2 is None:
            continue
        finalists.append(r2)
        ex, te = r2["exact"], r2.get("test") or {}
        log.info("  exact %-28s valid %+6.2f bps t %+5.2f | valid sim %d %+6.2f bps "
                 "| test sim %s %s bps t %s -> %s",
                 "+".join(f for f, _ in r2["rule_feats"]), r["oos_bps"], r["oos_t"],
                 ex["trades"], ex["net_bps"], te.get("trades"), te.get("net_bps"),
                 te.get("tstat"), "valid-ok" if r2["passed_exact"] else "reject")
    test_fdr_gate(finalists)
    winners = [r for r in finalists if r["passed_exact"] and r["passed_test"]]
    winners.sort(key=lambda r: -((r.get("test") or {}).get("net_bps", -99)))
    log.info("test slice: %d finalists, %d pass (BH q=%.2f)", len(finalists), len(winners),
             float(getattr(config, "DISCOVER_TEST_FDR_Q", 0.05)))

    # ---- 5. inject into the arena as disc_rule candidates
    injected = []
    if winners and not args.dry_run:
        strategies.load_plugins()
        gen_row = ledger.connect()
        g = int(gen_row.execute("SELECT COALESCE(MAX(generation),0) FROM strategies")
                .fetchone()[0]) + 1
        gen_row.close()
        # D8: a rediscovered rule name must never revive a retired strategy (and
        # inherit its trades / created_at); an existing name is skipped
        con_n = ledger.connect()
        stored = {row[0] for row in con_n.execute("SELECT name FROM strategies").fetchall()}
        con_n.close()
        for r in winners[:config.DISCOVER_MAX_RULES]:
            name, params = _rule_params(r, data, names, g)
            if name is None:
                continue
            if name in stored:
                log.info("rule %s already stored (any status) - not re-injected", name)
                continue
            stored.add(name)
            ledger.upsert_strategy(name, disc_bridge.DISC_FAMILY, params,
                                   params.get("scope", "all"), generation=g,
                                   status="candidate",
                                   note=("discover gen%d valid %+.2f bps t%.2f (n=%d) | "
                                         "test sim %+.2f bps t%.2f n=%d sl%.0f%%"
                                         % (g, r["oos_bps"], r["oos_t"], r["oos_n"],
                                            r["test"]["net_bps"], r["test"]["tstat"],
                                            r["test"]["trades"],
                                            100 * r["test"]["sl_share"])))
            injected.append(name)
            log.info("injected %s", name)
        ledger.log_event("discover", "gen%d: %d rules injected (%s)"
                         % (g, len(injected), ",".join(injected[:5])))
    elif winners:
        log.info("dry run: %d rules would be injected", len(winners))

    payload = {
        "ok": True,
        "at": datetime.now(timezone.utc).isoformat(),
        "hours": args.hours,
        "history": {"ticks": int(T), "symbols": N, "span_h": round(data["span_h"], 2),
                    "files": data["files"], "rows": int(T * N)},
        "feed": feed_info,
        "book_def": book_def,
        "features": len(names),
        "horizons": horizons,
        "beta_btc": {str(h): [round(float(b), 3) for b in betas_by_h[h][:8]]
                     for h in horizons[:2]},
        "candidates": {"univariate": len(uni), "combos": len(combos),
                       "oos_screened": len(screened), "exact_simulated": len(finalists)},
        "slices": dict(sl, fracs=list(getattr(config, "DISCOVER_SPLIT_FRACS", (0.5, 0.75))),
                       ranking="train", screen="validation", verdict="test",
                       test_fdr_q=float(getattr(config, "DISCOVER_TEST_FDR_Q", 0.05))),
        "thresholds": {"min_oos_alpha_bps": config.DISCOVER_MIN_OOS_ALPHA_BPS,
                       "min_tstat": config.DISCOVER_MIN_TSTAT,
                       "min_trades": config.DISCOVER_MIN_TRADES,
                       "min_net_bps": config.DISCOVER_MIN_NET_BPS},
        "best": uni[:5],
        "finalists": [{k: v for k, v in r.items() if k != "feats"} for r in finalists[:12]],
        "injected": injected,
        "duration_s": round(time.time() - t0, 1),
    }
    write_json_atomic(REPORT, payload)
    write_json_atomic(STATUS, {k: payload[k] for k in
                               ("ok", "at", "history", "candidates", "injected",
                                "duration_s")})
    log.info("discover done in %.1fs: %d injected", payload["duration_s"], len(injected))
    return 0


def _exact_ok(ex):
    return bool(ex and ex["trades"] >= config.DISCOVER_MIN_TRADES
                and ex["symbols"] >= config.DISCOVER_MIN_SYMBOLS
                and ex["net_bps"] >= config.DISCOVER_MIN_NET_BPS
                and ex["median_net_bps"] > 0
                and ex["tstat"] >= 1.5
                and ex["sl_share"] <= config.EXIT_TUNE_MAX_SL_SHARE)


def judge_finalist(r, data, sl):
    """Exit config chosen on the validation slice, verdict on the test slice (D11).

    Validation entries stop one hold (+ embargo) before the validation end so no
    validation trade reads test-slice prices; the test slice is replayed once, with
    the single chosen config.  Returns the finalist dict (``exact`` = validation
    replay, ``test`` = test replay) or None.
    """
    fee = config.FEE_BPS_ROUND_TRIP
    # Exit grid: the alpha is measured over the horizon, so the honest test is a
    # wide (time-exit) setting as well as 3:1 and tight stop variants.  Measured
    # 2026-11-15: a tight 16 bps stop inside a 30 min hold stopped out 70-78 % of
    # trades and turned +100 bps of measured alpha into -15 bps net.
    tp_sl_grid = [(fee * 20.0, fee * 20.0), (fee * 8.0, fee * 3.0),
                  (fee * 3.0, fee * 1.5)]
    hold = _hold_for(r["horizon_sec"])
    hold_bars = int(max(60.0, float(hold)) / config.SNAPSHOT_SEC)
    feats = ([(r["feature"], 1.0)] if r["kind"] == "uni"
             else [(f, s) for f, s in r["feats"]])
    if r["kind"] == "uni" and r["side"] < 0:
        feats = [(r["feature"], -1.0)]
    va_stop = (sl["va_end"] - hold_bars - sl["embargo_bars"]
               - int(getattr(config, "FILL_DELAY_ROWS", 1)))
    best = None
    for tp, sl_bps in tp_sl_grid:
        rule = {"feats": feats, "thr": r["thr"], "hold": hold,
                "tp": round(tp, 1), "sl": round(sl_bps, 1), "cool": max(60, hold // 4),
                "max_spread": 30.0}
        ex = exact_validate(rule, data, start=sl["va_start"], end=va_stop)
        if not ex:
            continue
        ok = _exact_ok(ex)
        cand = (1 if ok else 0, ex["net_bps"], rule, ex, ok)
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best is None:
        return None
    _ok_i, _net, rule, ex, ok = best
    te = exact_validate(rule, data, start=sl["te_start"], end=sl["T"]) if ok else None
    r2 = dict(r)
    r2["rule_feats"] = feats
    r2["exact"] = ex
    r2["test"] = te
    r2["hold"] = hold
    r2["tp"], r2["sl"] = rule["tp"], rule["sl"]
    r2["passed_exact"] = bool(ok)
    r2["passed_test"] = bool(ok and _exact_ok(te))
    return r2


def test_fdr_gate(finalists):
    """BH over every finalist replayed on the test slice (one-sided, H1: net > 0).

    A finalist keeps ``passed_test`` only if it also survives the multiple-testing
    correction at DISCOVER_TEST_FDR_Q with m >= DISCOVER_TEST_FDR_MIN_TESTS.
    """
    import evolve as _evolve
    pvals = {}
    for i, r in enumerate(finalists):
        te = r.get("test")
        if not te:
            continue
        n = int(te.get("trades") or 0)
        if te.get("p_prom") is not None:
            # trades of one rule in the same time bucket are not independent
            pvals[str(i)] = max(float(te["p_prom"]),
                                _evolve.t_sf(float(te.get("tstat") or 0.0), max(0, n - 1)))
        else:
            pvals[str(i)] = _evolve.t_sf(float(te.get("tstat") or 0.0), max(0, n - 1))
        r["test_p"] = round(pvals[str(i)], 6)
    keep = _evolve.bh_select(pvals, float(getattr(config, "DISCOVER_TEST_FDR_Q", 0.05)),
                             int(getattr(config, "DISCOVER_TEST_FDR_MIN_TESTS", 10)))
    for i, r in enumerate(finalists):
        r["passed_test_fdr"] = str(i) in keep
        r["passed_test"] = bool(r.get("passed_test") and str(i) in keep)
    return keep


def build_labels(mid, btc_j, sl, horizons, bar):
    """Beta- and baseline-adjusted forward alpha per slice (train / valid / test).

    A label of a slice must END before the next slice (plus the embargo), otherwise
    a 4 h label would read the following slice.  Baselines are measured per slice on
    that slice's own rows; betas and the clip range on train only.
    """
    T, N = mid.shape
    emb = sl["embargo_bars"]
    out = {"A_tr": {}, "A_va": {}, "A_te": {}, "train_h": {}, "va_h": {}, "te_rows": None,
           "betas": {}}
    te_rows = np.zeros(T, dtype=bool)
    te_rows[sl["te_start"]:] = True
    out["te_rows"] = te_rows
    for h in horizons:
        bars = int(h / bar)
        tr_h = np.zeros(T, dtype=bool)
        tr_h[:max(1, sl["tr_end"] - bars - emb)] = True
        va_h = np.zeros(T, dtype=bool)
        va_hi = sl["va_end"] - bars - emb
        if va_hi > sl["va_start"]:
            va_h[sl["va_start"]:va_hi] = True
        out["train_h"][h] = tr_h
        out["va_h"][h] = va_h
        fwd = forward_returns(mid, bars)
        fwd_btc = fwd[:, btc_j]
        alpha, betas = beta_adjust(fwd, fwd_btc, tr_h)

        # A rule only has alpha if its entries beat the symbol's OWN average over
        # the same window; without this a high-vol symbol's drift shows up as the
        # rule's edge.
        def rel(rows):
            if not rows.any():
                return np.full_like(alpha, np.nan)
            b = np.nanmean(alpha[rows], axis=0)
            return alpha - np.where(np.isfinite(b), b, 0.0)[None, :]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rel_tr, rel_va, rel_te = rel(tr_h), rel(va_h), rel(te_rows)
            src = rel_tr[tr_h] if tr_h.any() else rel_tr
            lo = np.nanpercentile(src, 1.0, axis=0)
            hi = np.nanpercentile(src, 99.0, axis=0)
        lo = np.where(np.isfinite(lo), lo, -np.inf)
        hi = np.where(np.isfinite(hi), hi, np.inf)
        out["A_tr"][h] = np.clip(rel_tr, lo[None, :], hi[None, :])
        out["A_va"][h] = rel_va
        out["A_te"][h] = rel_te
        out["betas"][h] = betas
    return out


def _pool(workers):
    import multiprocessing
    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:
        ctx = multiprocessing.get_context()
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(max_workers=max(1, workers), mp_context=ctx)


def _hold_for(horizon_sec):
    return int(max(900, min(14400, horizon_sec)))


def book_v2_cols():
    """Corrected order-book column names (features.BOOK_V2_COLUMNS, literal fallback)."""
    import evolve as _evolve
    return list(_evolve.book_v2_map().values())


def book_feature_set(feats, mats):
    """(features, "v1"|"v2"): use the corrected *_v2 book columns instead of the six old
    ones when the window has any finite v2 value; otherwise keep the old ones and leave
    the v2 names out.  Never both definitions in one search."""
    import evolve as _evolve
    bmap = _evolve.book_v2_map()
    have_v2 = any(c in mats and np.isfinite(mats[c]).any() for c in bmap.values())
    if have_v2:
        out = [f for f in feats if f not in bmap]
        out += [bmap[f] for f in feats if f in bmap and bmap[f] in mats]
        return out, "v2"
    return [f for f in feats if f not in set(bmap.values())], "v1"


def book_stamp(feats):
    """Genome markers of a rule that reads a corrected book column: book_ver 2 and
    fv >= 3, so it is tied to rows that actually carry the corrected values."""
    import evolve as _evolve
    v2 = set(_evolve.book_v2_map().values())
    if any(f in v2 for f, _w in feats):
        return {"book_ver": 2,
                "fv": max(3, int(getattr(_features_mod(), "FEATURE_SCHEMA_VERSION", 3)))}
    return {}


def _features_mod():
    import features as _f
    return _f


def _rule_params(r, data, names, gen):
    """Genome for one discovered rule: weights + per-symbol train normalisation."""
    feats = ([(r["feature"], float(r["side"]))] if r["kind"] == "uni"
             else [(f, float(s)) for f, s in r["feats"]])
    if not feats:
        return None, None
    j_of = {f: i for i, f in enumerate(names)}
    if any(f not in j_of for f, _ in feats):
        return None, None
    hold = int(r.get("hold") or _hold_for(r["horizon_sec"]))
    norms = data.get("norms") or {}
    norm = {}
    for j, sym in enumerate(data["symbols"]):
        vals = []
        for f, _w in feats:
            pair = norms.get(f)
            if pair is None:
                continue
            vals.extend([round(float(pair[0][j]), 6), round(float(pair[1][j]), 6)])
        if len(vals) == 2 * len(feats):
            norm[sym] = vals
    if not norm:
        return None, None
    params = {
        "feats": [[f, w] for f, w in feats],
        "norm": norm,
        "thr": float(r["thr"]),
        "bias": 0.0,
        "max_spread": 30.0,
        "hold": hold,
        "tp": round(float(r.get("tp") or config.FEE_BPS_ROUND_TRIP * 3.0), 1),
        "sl": round(float(r.get("sl") or config.FEE_BPS_ROUND_TRIP * 1.5), 1),
        "cool": max(60, hold // 4),
        "trail": 0,
        "trail_give": 30,
        "flip": 0,
        "scope": "all",
        # 2026-11-21 (WP-B seam): the rule was validated on liquidation-corrected
        # rows (fv 2) with the z-clip / divide-by-sqrt(n) score -> rule_ver 2
        "fv": int(getattr(_features_mod(), "FEATURE_SCHEMA_VERSION", 2)),
        "rule_ver": 2,
        **book_stamp(feats),
        "discover": {"oos_bps": r["oos_bps"], "oos_t": r["oos_t"], "oos_n": r["oos_n"],
                     "horizon_sec": r["horizon_sec"], "exact": r.get("exact")},
    }
    return disc_bridge.rule_name(feats, r["thr"]), params


if __name__ == "__main__":
    sys.exit(main() or 0)
