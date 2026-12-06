"""Layer 3 - self-evolution & walk-forward loop (8 cores, every 2 hours).

1. Scores every paper strategy on out-of-sample trades (expectancy net of fees,
   sample-shrunk with an empirical-Bayes prior/strength estimated from the pool each
   cycle, never looser than K=30 / -11 bps; Sharpe, PF, MDD, per-trade t and a
   time-clustered t).  Decisions use corrected-simulator trades only (sim_ver).
   2026-11-21 (WP-C): promotion needs a time-clustered t after BH-FDR across the
   cycle's candidates and a real 24 h span; actives that lose that evidence are
   demoted; children are scored on a later holdout part of the replay window; all
   status changes and child inserts are committed in one transaction after replay.
2. Trains a LightGBM meta-filter that predicts "net-positive after 0.11 % fees"
   from entry microstructure features, with a walk-forward split over 2-hour
   blocks (1-hour embargo, hour/dow excluded).  Still shadow-only.
3. Retires persistent losers, culls dud candidates, promotes proven candidates,
   and makes room in the 300-strategy pool for this cycle's mutations.
   Fresh candidates (< 24 h old or < 20 trades) are protected from performance
   retirement so a 2-hour cycle cannot kill them on small-sample noise.
4. Mutates the winners and replays the children over the raw feature history in
   parallel on all 8 cores, admitting only net-positive children.
5. Flags champions that stay net-positive across several days and writes JSON +
   Markdown reports. Nothing here can touch a real exchange account.
"""
import argparse
import glob
import multiprocessing
import json
import logging
import math
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

import config
import ledger
import strategies
import v133_bridge

log = logging.getLogger("evolve")
REPORT_JSON = os.path.join(config.REPORTS, "latest.json")
REPORT_MD = os.path.join(config.REPORTS, "latest.md")
STATUS = os.path.join(config.STATE, "evolution_status.json")
MODEL_PATH = os.path.join(config.STATE, "meta_filter.txt")
MODEL_META = os.path.join(config.STATE, "meta_filter.json")

# 2026-11-15 (Opus 합의 ①): 표본 축소 적합도.
#   얇은 표본의 원시 평균이 elite 가중치를 독식하던 경로를 막는다.
#   2건 +441 bps 의 축소값은 +17.3 bps 이고, 최소 거래 20건을 못 넘어 부모 후보에서 빠진다.
#   prior 는 "총수익 엣지 0 = 수수료만큼 손실" 인 -11 bps 라서 레짐 정보가 들어가지 않는다.
SHRINK_K = 30.0
SHRINK_PRIOR_BPS = -11.0
FITNESS_MIN_TRADES = 20      # 적합도·부모 자격 최소 거래 수 (5 → 20)
# 2026-11-21 (WP-C, 감사 D3): 위 K=30 / -11 은 이제 "하한 기준값(legacy)"이다.
# 매 사이클 풀에서 경험적 베이즈로 (prior, K) 를 추정하고(estimate_shrinkage),
# 실제 쓰이는 축소값은 min(EB 축소값, legacy 축소값) 이다 — 어느 쪽으로도 예전보다
# 낙관적일 수 없다.  CURRENT_SHRINK 는 이번 사이클에 추정된 값이다.
CURRENT_SHRINK = {"k": SHRINK_K, "prior": SHRINK_PRIOR_BPS, "method": "legacy"}

# 2026-11-15 (Opus 합의 ①-b): 계보당 자식 상한.  같은 시드의 변이/버스트 클론이
# 스윙 자식 예산을 독식하지 못하게 한다(v133_swing_cvd 계열이 그 사례).
LINEAGE_CHILD_CAP = 0.15

# 축 2: 오프라인 손익비 정책 (exittune.py -> state/exit_policy.json).  main() 이
# 읽어 두고 자식 생성 경로가 이 값을 이용해 tp/sl/hold 를 조인다.
EXIT_POLICY = None

# 2026-11-15 (Opus 합의 ②): 메타필터 OOS 측정 수리 — 2시간 블록 워크포워드,
# 테스트 블록 시작 1시간 전까지 청산된 거래만 학습(엠바고), 시각 암기 특징 제외.
META_FOLD_BLOCK_HOURS = 2.0
META_EMBARGO_HOURS = 1.0
META_EXCLUDE_FEATURES = ("hour", "dow")
_META_BLOCK_MS = int(META_FOLD_BLOCK_HOURS * 3600 * 1000)
_META_EMBARGO_MS = int(META_EMBARGO_HOURS * 3600 * 1000)


def _block_label(block):
    """2시간 블록 인덱스 -> 읽기 쉬운 UTC 라벨 (리포트용)."""
    try:
        return datetime.fromtimestamp(int(block) * _META_BLOCK_MS // 1000,
                                      timezone.utc).strftime("%m-%d %H:%MZ")
    except Exception:
        return str(block)

HIST_COLS = [
    "ts", "symbol", "bid1", "ask1", "spread_bps", "depth_usd_25",
    "imb_l1", "imb_l5", "imb_l25", "ret_5s", "ret_15s", "ret_30s", "ret_60s",
    "ret_180s", "ret_300s", "vol_60s", "vol_300s", "vol_ratio",
    "range_60s_bps", "pos_range_60s", "delta_60s", "buy_ratio_60s",
    "trades_60s", "oi_d60", "oi_d300", "funding_bps",
    "liq_long_60s", "liq_short_60s", "btc_ret_30s", "btc_ret_60s", "rel_ret_60s",
    "hour", "dow",
    # 신규 축 4/5 features (order-flow + ATR).  Older parquet days have no such
    # column; load_history() unions by name and fills the gap with 0.0.
    "whale_buy_60s", "whale_sell_60s", "whale_net_60s", "whale_cnt_60s", "whale_burst",
    "vpin_60s", "vpin_300s", "vpin_trend",
    "wall_bid_usd", "wall_ask_usd", "wall_imb", "wall_imb_d60", "depth_surge",
    "atr_60s", "atr_300s",
    # 2026-11-21 (seam E2, WP-A): feature schema version of the row; missing on old
    # parquet -> 0.0 -> treated as pre-fix (liquidation columns swapped back)
    "fv",
]
# optional columns: selected when the parquet has them, never invented (no 0 fill)
# bid1_usd / ask1_usd: top-of-book size for the D9 depth-impact slippage term
HIST_OPTIONAL_COLS = ["next_funding_ms", "bid1_usd", "ask1_usd"]

# 2026-11-21 wave 2 (WP-A book fix): ``features._sums`` read the farthest ask levels,
# so the stored imb_l1/l5/l25, ask_depth_usd_25, depth_usd_25, depth_surge are wrong.
# Corrected values live in NEW columns (fv >= 3 rows).  They are loaded when present
# and stay NaN on older rows - never copied from the old column.
_BOOK_V2_FALLBACK = {"imb_l1": "imb_l1_v2", "imb_l5": "imb_l5_v2", "imb_l25": "imb_l25_v2",
                     "ask_depth_usd_25": "ask_depth_usd_25_v2",
                     "depth_usd_25": "depth_usd_25_v2", "depth_surge": "depth_surge_v2"}


def book_v2_map():
    """{old column: corrected column} (features.BOOK_V2_COLUMNS, literal fallback)."""
    try:
        import features as _features
        m = getattr(_features, "BOOK_V2_COLUMNS", None)
    except Exception:                                   # noqa: BLE001
        m = None
    return dict(m) if m else dict(_BOOK_V2_FALLBACK)


HIST_BOOK_V2_COLS = list(book_v2_map().values())
_BOOK_V2_SET = frozenset(HIST_BOOK_V2_COLS)

FEATURE_KEYS = [c for c in HIST_COLS
                if c not in ("ts", "symbol", "bid1", "ask1", "fv")]


def setup_logging():
    os.makedirs(config.LOGS, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    fh = logging.FileHandler(os.path.join(config.LOGS, "evolve.log"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.setLevel(logging.INFO)
    log.addHandler(fh)
    log.addHandler(sh)


def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"), default=float)
    os.replace(tmp, path)


# ------------------------------------------------------------------- history

def _liq_spec():
    """(signed columns, swap pairs) for pre-fix rows (seam E2, WP-A features.py).

    ``LIQ_SIGNED_COLUMNS`` are multiplied by -1 on rows without ``fv >= 2``.
    ``LIQ_SWAPPED_PAIRS`` (WP-A: (liq_long_60s, liq_short_60s)) are side-labelled
    non-negative USD sums: the old bug swapped them, so they are swapped back (same as
    features.fix_legacy_liq).  ``LIQ_SIGNED_COLUMNS`` is () today.  Both default to ().
    """
    try:
        import features as _features
    except Exception:                                   # noqa: BLE001
        return (), ()
    signed = tuple(getattr(_features, "LIQ_SIGNED_COLUMNS", ()) or ())
    swaps = tuple(tuple(p) for p in (getattr(_features, "LIQ_SWAPPED_PAIRS", None)
                                      or getattr(_features, "LIQ_SWAP_PAIRS", ()) or ())
                  if len(tuple(p)) == 2)
    return signed, swaps


def needs_liq_fix(row):
    """True for a snapshot row written before FEATURE_SCHEMA_VERSION 2 (no fv / fv < 2)."""
    fv = row.get("fv")
    try:
        fv = float(fv)
    except (TypeError, ValueError):
        return True
    return not (fv == fv) or fv < 2


def fix_liq_rows(rows, spec=None):
    """In-place liquidation-side correction of old rows (see _liq_spec).  Returns count."""
    signed, swaps = spec if spec is not None else _liq_spec()
    if not signed and not swaps:
        return 0
    n = 0
    for r in rows:
        if not needs_liq_fix(r):
            continue
        for c in signed:
            v = r.get(c)
            if isinstance(v, (int, float)) and v:
                r[c] = -v
        for a, b in swaps:
            if a in r or b in r:
                r[a], r[b] = r.get(b, 0.0), r.get(a, 0.0)
        n += 1
    return n


def history_book_info(hist):
    """Which order-book definition the replay rows carry (payload, wave 2)."""
    col = HIST_BOOK_V2_COLS[0] if HIST_BOOK_V2_COLS else None
    n = v2 = 0
    for rows in hist.values():
        for r in rows:
            n += 1
            v = r.get(col) if col else None
            if isinstance(v, float) and v == v:
                v2 += 1
    return {"rows": n, "rows_with_book_v2": v2,
            "definition": "v2" if n and v2 == n else ("mixed" if v2 else "v1"),
            "note": "old imb_l*/depth columns are the pre-fix definition; *_v2 = corrected"}


def load_history(hours=12, end_ms=None, symbols=None):
    """{symbol: [feature row dict, ...]} from parquet, newest `hours` hours.

    ``end_ms``/``symbols`` (2026-11-21 WP-C): exittune.py reads the same rows with the
    same 15 m / 1 h / 4 h context through this loader, but only up to ``end_ms`` (so
    its tuning window ends before evolve's child holdout) and only ``symbols``.
    Rows without ``fv >= 2`` get the liquidation-side correction (fix_liq_rows).

    Parquet days written before the order-flow / ATR build lack those columns and
    ``read_parquet`` over a mixed set refuses the query, so the files are grouped
    by their own column set and read per group; missing columns are filled with
    0.0 afterwards.  A new family therefore replays on the covered part of the
    window without inventing values.

    The 15 m / 1 h / 4 h context columns (mtf.py) are recomputed here from the
    2 s rows for *every* row, whatever parquet schema version wrote it, so live
    and replay always carry one definition; 4.2 h of extra rows are read as
    warm-up so the 4 h column is populated from the first row of the window.
    """
    import duckdb
    import pandas as pd
    import mtf
    pattern = os.path.join(config.TICKS, "*", "*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        log.warning("no parquet files yet under %s", pattern)
        return {}
    end = int(time.time() * 1000) if end_ms is None else int(end_ms)
    cutoff = int(end - hours * 3600 * 1000)
    warmup_ms = int(mtf.BARS_4H * mtf.BAR_MS * 1.05)      # 4 h of bars + slack
    load_from = cutoff - warmup_ms
    sym_filter = set(symbols) if symbols is not None else None
    con = duckdb.connect()
    frames = []
    try:
        groups = {}
        skipped = 0
        for f in files:
            cols = None
            for _try in (0, 1):          # the collector may be appending this file
                try:
                    cols = tuple(r[0] for r in con.execute(
                        "DESCRIBE SELECT * FROM read_parquet(?)", [f]).fetchall())
                    break
                except Exception:
                    time.sleep(0.2)
            if not cols:
                skipped += 1
                continue
            groups.setdefault(cols, []).append(f)
        if skipped:
            log.warning("history: %d parquet file(s) unreadable (being written); skipped", skipped)
        for cols, fl in groups.items():
            sel = [c for c in HIST_COLS if c in cols]
            sel += [c for c in HIST_OPTIONAL_COLS + HIST_BOOK_V2_COLS if c in cols]
            if "ts" not in sel or "symbol" not in sel:
                continue
            q = "SELECT %s FROM read_parquet(?) WHERE ts >= ?" % ",".join(sel)
            try:
                df = con.execute(q, [fl, float(load_from)]).fetchdf()
            except Exception:
                q = "SELECT %s FROM read_parquet([%s]) WHERE ts >= ?" % (
                    ",".join(sel), ",".join("'%s'" % p.replace("'", "''") for p in fl))
                df = con.execute(q, [float(load_from)]).fetchdf()
            if not df.empty:
                frames.append(df)
        log.info("history: %d parquet files in %d schema groups", len(files), len(groups))
    finally:
        con.close()
    if not frames:
        return {}
    df = pd.concat(frames, ignore_index=True)
    for c in HIST_COLS:
        if c not in df.columns:
            df[c] = 0.0
    for c in HIST_BOOK_V2_COLS:              # absent on pre-fv3 rows -> NaN, never 0
        if c not in df.columns:
            df[c] = float("nan")
    keep_cols = (HIST_COLS + [c for c in HIST_OPTIONAL_COLS if c in df.columns]
                 + HIST_BOOK_V2_COLS)
    df = df[keep_cols]
    if end_ms is not None:
        df = df[df["ts"] < float(end)]
    if sym_filter is not None:
        df = df[df["symbol"].isin(sym_filter)]
    df = df.sort_values(["symbol", "ts"], kind="mergesort")
    out = {}
    spec = _liq_spec()
    fixed = 0
    for sym, g in df.groupby("symbol", sort=False):
        recs = g.drop(columns=["symbol"]).to_dict("records")
        for r in recs:
            for k, v in list(r.items()):
                if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                    if k in HIST_OPTIONAL_COLS:
                        del r[k]            # unknown stays unknown (e.g. no funding clock)
                    elif k in _BOOK_V2_SET:
                        r[k] = float("nan")     # corrected book value unknown on this row
                    else:
                        r[k] = 0.0
        fixed += fix_liq_rows(recs, spec)
        # 15 m / 1 h / 4 h context (mtf.py): same bars, same formulas as live
        mtf.add_mtf(recs)
        if warmup_ms:
            recs = [r for r in recs if r["ts"] >= cutoff]
        out[str(sym)] = recs
    log.info("history: %d symbols, %d rows (%.1f h, %.1f h warm-up for the 4 h context)%s",
             len(out), sum(len(v) for v in out.values()), hours, warmup_ms / 3600000.0,
             (", liquidation side corrected on %d pre-fv2 rows" % fixed) if fixed else "")
    return out


HIST = {}
# 2026-11-21 (WP-C, A5/D4): children are scored only on trades that OPEN at or after
# this instant (the later part of the replay window that picked no parent and tuned
# no exit).  None = whole window (sandbox / legacy callers).
HOLDOUT_START = None


def _init_worker(hist, feed=None, holdout_start=None):
    global HIST, HOLDOUT_START
    HIST = hist
    HOLDOUT_START = holdout_start
    if feed:
        strategies.set_feed_history(feed, v133_bridge.resolve)


_SIM_KW_CACHE = {}
_SLIP_TABLE = {"mtime": None, "tbl": {}}


def slip_cost_table():
    """{SYMBOL|"*": one-way bps} from config.SLIP_COST_TABLE_PATH (mh L2 fill model).

    Same file and format the arena reads (arena._load_cost_table), so replay and
    discover charge the same cost-table floor as live paper fills.  {} when absent.
    """
    path = getattr(config, "SLIP_COST_TABLE_PATH", None)
    try:
        if not path or not os.path.exists(path):
            return {}
        mt = os.path.getmtime(path)
        if _SLIP_TABLE["mtime"] == (path, mt):
            return _SLIP_TABLE["tbl"]
        with open(path) as f:
            doc = json.load(f)
        tbl = {str(k).upper(): float(v) for k, v in (doc.get("by_symbol") or {}).items()
               if v is not None}
        if doc.get("default_bps") is not None:
            tbl["*"] = float(doc["default_bps"])
        _SLIP_TABLE.update(mtime=(path, mt), tbl=tbl)
        return tbl
    except Exception as exc:                            # noqa: BLE001
        log.warning("slippage cost table unreadable (floor + impact only): %r", exc)
        return {}


def _sim_kwargs(fn):
    """Replay-parity keyword args the simulator supports (seam C4/A5/C12, WP-B).

    ``mark_open=True`` closes positions still open at the window end at the last row
    (exit_reason "window_end") instead of silently dropping them.  Detected by
    signature so this file works before and after the strategies.py change.
    """
    key = getattr(fn, "__qualname__", repr(fn))
    if key in _SIM_KW_CACHE:
        return _SIM_KW_CACHE[key]
    kw = {}
    try:
        import inspect
        params = inspect.signature(fn).parameters
        if "mark_open" in params:
            kw["mark_open"] = True
        if "slip_table" in params:
            kw["_slip_table"] = True            # filled per call by backtest_child
    except (TypeError, ValueError):
        pass
    _SIM_KW_CACHE[key] = kw
    return kw


def series_sim_kwargs():
    """kwargs for strategies.simulate_series: mark_open + the arena's cost table."""
    kw = dict(_sim_kwargs(strategies.simulate_series))
    if kw.pop("_slip_table", False):
        tbl = slip_cost_table()
        if tbl:
            kw["slip_table"] = tbl              # same cost-table floor as the arena
    return kw


def apply_live_caps(trades, max_open=None, max_per_day=None):
    """Keep only the trades the live arena would have allowed (seam C4, A5).

    Per-symbol replays are independent, but the arena holds at most
    ``MAX_OPEN_PER_STRATEGY`` positions of one strategy across all symbols and opens
    at most ``MAX_TRADES_PER_STRATEGY_DAY`` per rolling 24 h.  Trades are taken in
    entry order; one that would exceed either cap is dropped.  (A dropped trade in
    the live arena could have freed the symbol for a later signal; dropping is the
    conservative approximation: it never invents a trade.)  Returns (kept, dropped).
    """
    import heapq
    from collections import deque
    if not trades:
        return [], 0
    order = sorted(trades, key=lambda t: (float(t.get("ts_open") or 0),
                                          float(t.get("ts_close") or 0),
                                          str(t.get("symbol") or "")))
    open_heap, day_q, kept, dropped = [], deque(), [], 0
    mo = int(max_open) if max_open else 0
    md = int(max_per_day) if max_per_day else 0
    for t in order:
        o = float(t.get("ts_open") or 0)
        while open_heap and open_heap[0] <= o:
            heapq.heappop(open_heap)
        while day_q and day_q[0] <= o - 86400000.0:
            day_q.popleft()
        if (mo and len(open_heap) >= mo) or (md and len(day_q) >= md):
            dropped += 1
            continue
        kept.append(t)
        heapq.heappush(open_heap, float(t.get("ts_close") or o))
        day_q.append(o)
    return kept, dropped


def feed_vt_mix(hours=12.0, path=None, now_ms=None):
    """{vt: line count} of V133 signal-history lines in the last ``hours`` (seam WP-D).

    Lines written by the corrected feeder carry ``vt: 2`` (vote time = bar close);
    older lines have none ("1").  Both coexist for 72 h after a deploy.  The loaders
    pass the lines through untouched (v133_bridge branches on ``vt``); this only
    records the mix in the run payload.
    """
    path = path or os.path.join(config.STATE, "v133_signal_history.jsonl")
    now_ms = time.time() * 1000 if now_ms is None else now_ms
    cut = now_ms - float(hours) * 3600e3
    mix = {}
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    doc = json.loads(line)
                    ts = float(doc.get("ts") or 0)
                except Exception:                       # noqa: BLE001
                    continue
                if ts < cut:
                    continue
                k = str(doc.get("vt") or 1)
                mix[k] = mix.get(k, 0) + 1
    except OSError:
        return {}
    return mix


def load_feed_history(hours=12.0):
    """V133 feed history for replay (symbol -> [(ts, ttl_ms, entry), ...]).

    Returns ({}, info) when the history file is missing or unreadable, so a
    replay run never crashes on absent feed data: feed children simply produce
    no trades and are not admitted (no fake scores, no retirement).
    """
    try:
        index, info = v133_bridge.load_history_index(hours)
    except Exception as exc:                             # noqa: BLE001
        log.warning("v133 feed history unreadable: %r", exc)
        return {}, {"exists": False, "error": repr(exc)[:300]}
    try:
        info = dict(info or {})
        info["vt_mix"] = feed_vt_mix(hours)
        if len(info["vt_mix"]) > 1:
            log.warning("v133 feed history mixes vote-time versions %s (passed through "
                        "unchanged; v133_bridge branches on vt)", info["vt_mix"])
    except Exception:                                   # noqa: BLE001
        pass
    if not index:
        log.info("v133 feed history: none in the last %d h (feed children not replayable)", hours)
        return {}, info
    if info.get("short_history"):
        log.warning("v133 feed history covers %.1f h < %.1f h: feed children replay on "
                    "the covered window only (rare combos may stay under the trade floor)",
                    info.get("span_hours", 0.0), config.V133_REPLAY_MIN_HOURS)
    else:
        log.info("v133 feed history: %d cycles, %d samples, %.1f h, %d symbols",
                 info.get("cycles", 0), info.get("samples", 0), info.get("span_hours", 0.0),
                 info.get("symbols", 0))
    return index, info


def backtest_child(job):
    """Replay one candidate genome over the shared feature history."""
    name, family, params, scope = job[:4]
    p = dict(params)
    p["scope"] = scope
    trades = []
    if family in strategies.PAIR_FAMILIES:
        # market-neutral pairs are scored once over the aligned timeline, not
        # symbol by symbol (both legs must be priced at the same instant)
        try:
            trades = strategies.simulate_pairs(HIST, p, **_sim_kwargs(strategies.simulate_pairs))
        except Exception as exc:
            return name, None, "pair backtest failed: %r" % exc
        max_open = None             # the pair runner manages its own legs
    else:
        kw = series_sim_kwargs()
        for sym, rows in HIST.items():
            try:
                trades.extend(strategies.simulate_series(rows, family, p, sym, **kw))
            except Exception as exc:
                return name, None, "backtest failed: %r" % exc
        max_open = int(_c("MAX_OPEN_PER_STRATEGY", 2))
    try:
        budget = int(p.get("max_trades_per_day", _c("MAX_TRADES_PER_STRATEGY_DAY", 250)) or 0)
    except (TypeError, ValueError):
        budget = int(_c("MAX_TRADES_PER_STRATEGY_DAY", 250))
    trades, dropped = apply_live_caps(trades, max_open, budget)
    hs = HOLDOUT_START
    if hs is not None:
        sel = [t for t in trades if float(t.get("ts_open") or 0) < hs]
        scored = [t for t in trades if float(t.get("ts_open") or 0) >= hs]
    else:
        sel, scored = [], trades
    m = metrics([t["net_bps"] for t in scored], [t["ts_close"] for t in scored],
                [t.get("ts_open") or t["ts_close"] for t in scored])
    m["name"] = name
    m["family"] = family
    m["window"] = "holdout" if hs is not None else "full"
    m["capped_out"] = dropped
    m["window_end_marks"] = sum(1 for t in scored if t.get("exit_reason") == "window_end")
    if hs is not None:
        m["selection_window"] = {
            "trades": len(sel),
            "expectancy_bps": (round(float(np.mean([t["net_bps"] for t in sel])), 3)
                               if sel else None)}
    return name, m, None


# ------------------------------------------------------------------- metrics

def _shrink_raw(n, mean, k, prior):
    n = float(n or 0.0)
    return (n * float(mean or 0.0) + float(k) * float(prior)) / (n + float(k))


def shrunk_bps(n, mean, k=None, prior=None):
    """표본 축소 기대값: (n·평균 + k·prior) / (n + k).

    n 이 작으면 prior 쪽으로 당겨진다.  k/prior 를 주지 않으면 이번 사이클의
    경험적 베이즈 추정값(CURRENT_SHRINK)과 legacy 값(K=30, -11 bps) 중 **더 낮은**
    축소값을 돌려준다(2026-11-21 WP-C, D3) — 추정이 어떻게 나와도 예전보다
    낙관적이 되지 않는다.
    """
    if k is not None or prior is not None:
        k = SHRINK_K if k is None else float(k)
        prior = SHRINK_PRIOR_BPS if prior is None else float(prior)
        return _shrink_raw(n, mean, k, prior)
    legacy = _shrink_raw(n, mean, SHRINK_K, SHRINK_PRIOR_BPS)
    cur = CURRENT_SHRINK or {}
    try:
        eb = _shrink_raw(n, mean, float(cur.get("k", SHRINK_K)),
                         float(cur.get("prior", SHRINK_PRIOR_BPS)))
    except (TypeError, ValueError):
        eb = legacy
    return min(legacy, eb)


# ------------------------------------------- 2026-11-21 WP-C: 통계 검정 도구
# 감사 A2/D1/D2/D3.  scipy 없이 동작해야 한다(서버 venv 미확인).
def _c(name, default):
    """config 상수(없으면 기본값).  호출 시점에 읽으므로 테스트가 바꿔 끼울 수 있다."""
    return getattr(config, name, default)


def _betacf(a, b, x, itmax=300, eps=3e-14):
    """정규화 불완전 베타의 연분수 (Numerical Recipes 6.4)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log(1.0 - x))
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf(t, df):
    """단측 상단 꼬리 P(T_df > t) (Student t).  df <= 0 이면 1.0."""
    if df is None or df <= 0 or t is None or t != t:
        return 1.0
    if math.isinf(t):
        return 0.0 if t > 0 else 1.0
    x = df / (df + t * t)
    tail2 = _betainc(df / 2.0, 0.5, x)          # P(|T| > |t|)
    return 0.5 * tail2 if t > 0 else 1.0 - 0.5 * tail2


def cluster_bucket_ms(opens, closes):
    """시간 군집 폭: max(PROMOTE_CLUSTER_MIN_HOURS, 중앙 보유시간 × PROMOTE_CLUSTER_HOLD_MULT(2)).

    같은 전략이 같은 시간대에 낸 거래(여러 종목 동시 진입, 겹치는 보유)는 같은
    시장 충격을 공유하므로 독립 표본이 아니다.  군집 폭은 보유시간의 두 배 이상이다.
    """
    # review M1: 4 h minimum (1 h let persistent regimes leak across buckets)
    min_ms = float(_c("PROMOTE_CLUSTER_MIN_HOURS", 4.0)) * 3600e3
    mult = float(_c("PROMOTE_CLUSTER_HOLD_MULT", 2.0))
    holds = []
    if opens is not None and closes is not None:
        for o, c in zip(opens, closes):
            try:
                h = float(c) - float(o)
            except (TypeError, ValueError):
                continue
            if h >= 0:
                holds.append(h)
    med = float(np.median(holds)) if holds else 0.0
    return max(min_ms, med * mult, 1.0)


def cluster_stats(nets, opens=None, closes=None, bucket_ms=None):
    """시간 군집 강건 t 값 (CR2 + 유효 자유도).

    거래를 진입 시각의 버킷으로 묶고, 평균의 분산을 군집 잔차합으로 추정한다:
        e_g = Σ_{i∈g} (x_i - x̄) / √(1 - n_g/n)          (CR2 레버리지 보정)
        V   = Σ_g e_g² / n²,   t = x̄ / √V
        df  = min(G-1, (Σn_g)²/Σn_g², (Σn_g²)²/Σn_g⁴)    (Satterthwaite 유효 df)
    p 는 단측(H1: 평균 > 0) Student-t 꼬리.  군집 크기가 고르지 않으면 큰 군집 몇 개가
    분산을 좌우해 CR1(df=G-1)의 꼬리가 실제보다 얇다 — 합성 귀무 실험에서 BH 아래
    사이클당 가짜 승격률이 CR1 은 6~15 %, 이 식은 1~4 % 였다(test_upg_c).
    군집이 2개 미만이면 t = 0, p = 1.
    """
    n = len(nets)
    out = {"n": n, "mean": 0.0, "clusters": 0, "se_cl": None, "t_cl": 0.0,
           "p_cl": 1.0, "df": 0, "bucket_h": None, "span_h": 0.0,
           "first_ts": None, "last_ts": None, "t_hac": 0.0, "p_hac": 1.0, "df_hac": 0,
           "t_prom": 0.0, "p_prom": 1.0}
    if n == 0:
        return out
    x = np.asarray(nets, dtype="float64")
    mean = float(x.mean())
    out["mean"] = mean
    keys_src = opens if opens is not None else closes
    if keys_src is None:
        keys_src = [0] * n
    ko = np.asarray([float(v or 0.0) for v in keys_src], dtype="float64")
    kc = np.asarray([float(v or 0.0) for v in (closes if closes is not None else keys_src)],
                    dtype="float64")
    out["first_ts"] = int(min(ko.min(), kc.min()))
    out["last_ts"] = int(max(ko.max(), kc.max()))
    out["span_h"] = round((out["last_ts"] - out["first_ts"]) / 3600e3, 3)
    if bucket_ms is None:
        bucket_ms = cluster_bucket_ms(opens, closes)
    out["bucket_h"] = round(bucket_ms / 3600e3, 3)
    g = np.floor(ko / float(bucket_ms)).astype("int64")
    uniq, inv = np.unique(g, return_inverse=True)
    G = len(uniq)
    out["clusters"] = int(G)
    if G < 2 or n < 2:
        return out
    resid = x - mean
    sums = np.bincount(inv, weights=resid, minlength=G)
    ng = np.bincount(inv, minlength=G).astype("float64")
    adj = sums / np.sqrt(np.maximum(1e-9, 1.0 - ng / n))
    v = float((adj * adj).sum()) / (n * n)
    if v <= 0:
        return out
    se = math.sqrt(v)
    t = mean / se
    n2 = float((ng * ng).sum())
    df_iid = float(ng.sum()) ** 2 / n2 if n2 > 0 else 0.0
    n4 = float((ng ** 4).sum())
    df_sh = n2 * n2 / n4 if n4 > 0 else 0.0
    df = max(1.0, min(G - 1.0, df_iid, df_sh))
    out.update({"se_cl": se, "t_cl": t, "df": round(df, 3), "p_cl": t_sf(t, df)})
    # review M1: second binding check - Newey-West (Bartlett) on the HOURLY residual
    # sums over every hour of the span (empty hours = 0), lag PROMOTE_HAC_LAG_HOURS.
    # A regime that persists for many hours correlates neighbouring buckets; the
    # cluster t alone cannot see that, the HAC t can.
    # 12 h: with 6 h the rho=0.95 regime null still leaked 5.5-8.5 %% (test_upg_c)
    hk = np.floor(ko / 3600e3).astype("int64")
    hk = hk - hk.min()
    H = int(hk.max()) + 1
    # the bandwidth grows with the record: a longer window (growing promotion window,
    # review M3) must not shrink the long-run variance coverage of a persistent regime
    lag = int(max(int(_c("PROMOTE_HAC_LAG_HOURS", 12)),
                  math.ceil(float(_c("PROMOTE_HAC_LAG_FRAC", 1.0 / 6.0)) * H)))
    s_h = np.bincount(hk, weights=resid, minlength=H)
    v_h = float((s_h * s_h).sum())
    for l in range(1, min(lag, H - 1) + 1):
        v_h += 2.0 * (1.0 - l / (lag + 1.0)) * float((s_h[l:] * s_h[:-l]).sum())
    v_h /= float(n * n)
    if v_h > 0:
        t_h = mean / math.sqrt(v_h)
        df_h = max(1.0, min(df, H / (lag + 1.0) - 1.0))
        p_h = t_sf(t_h, df_h)
        out.update({"t_hac": t_h, "p_hac": p_h, "df_hac": round(df_h, 3)})
    out["t_prom"] = min(out["t_cl"], out["t_hac"])
    out["p_prom"] = max(out["p_cl"], out["p_hac"])
    return out


def _p_prom(m):
    """Promotion p-value: max(cluster p, HAC p) - both checks are binding."""
    m = m or {}
    return max(float(m.get("p_cl", 1.0) if m.get("p_cl") is not None else 1.0),
               float(m.get("p_hac", 1.0) if m.get("p_hac") is not None else 1.0))


def _t_prom(m):
    m = m or {}
    return min(float(m.get("t_cl") or 0.0), float(m.get("t_hac") or 0.0))


def bh_select(pvals, q, m_min=0):
    """Benjamini-Hochberg step-up.  pvals {name: p}; m = max(검정 수, m_min).

    m_min 은 한 사이클에 판정 대상이 적어도 문턱이 느슨해지지 않게 하는 하한이다.
    돌려주는 것은 기각(= 승격 자격)된 이름 집합.
    """
    items = sorted(((float(p), nm) for nm, p in pvals.items()), key=lambda x: (x[0], x[1]))
    m = max(len(items), int(m_min or 0))
    if m <= 0:
        return set()
    k_pass = 0
    for k, (p, _nm) in enumerate(items, start=1):
        if p <= float(q) * k / m:
            k_pass = k
    return {nm for _p, nm in items[:k_pass]}


def estimate_shrinkage(stats, min_trades=None):
    """경험적 베이즈 (prior, K) — 풀의 전략별 평균으로 매 사이클 추정 (감사 D3).

    모형: 참 기대값 μ_i ~ N(μ0, τ²), 관측 평균 m_i | μ_i ~ N(μ_i, V_i).
      μ0  = 거래 가중 풀 평균, V_i = 군집 강건 분산(없으면 s²/n, 큰 쪽),
      τ²  = max(0, mean[(m_i-μ0)²] - mean[V_i])   (적률법),
      σ²e = median(n_i·V_i)  (군집 효과를 포함한 거래당 유효 분산),
      K   = σ²e / τ².
    결과는 K >= SHRINK_K(30), prior <= SHRINK_PRIOR_MAX_BPS(-11) 로 잘라
    legacy 보다 약해지지 않게 한다.  전략이 EB_MIN_STRATEGIES 미만이면
    SHRINK_K_FALLBACK(300) 과 legacy prior 를 쓴다.
    """
    min_trades = int(_c("EB_MIN_TRADES", 5) if min_trades is None else min_trades)
    k_min = max(SHRINK_K, float(_c("SHRINK_K_MIN", SHRINK_K)))
    k_max = float(_c("SHRINK_K_MAX", 1000.0))      # review M2: cap 1000 (was 5000)
    prior_cap = min(SHRINK_PRIOR_BPS, float(_c("SHRINK_PRIOR_MAX_BPS", SHRINK_PRIOR_BPS)))
    ns, ms, vs = [], [], []
    seen_fp = set()
    for m in stats:
        if not m:
            continue
        # review M2: clones (same trade record) are one strategy for tau^2 / K
        fp = trade_fingerprint(m)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        n = int(m.get("trades") or 0)
        if n < max(2, min_trades):
            continue
        mean = float(m.get("expectancy_bps") or 0.0)
        sd = float(m.get("sd_bps") or 0.0)
        v_iid = sd * sd / n if sd > 0 else 0.0
        se = m.get("se_cl")
        v_cl = float(se) ** 2 if se else 0.0
        v = max(v_iid, v_cl)
        if v <= 0:
            continue
        ns.append(n)
        ms.append(mean)
        vs.append(v)
    info = {"strategies": len(ns), "k_min": k_min, "k_max": k_max, "prior_cap": prior_cap}
    if len(ns) < int(_c("EB_MIN_STRATEGIES", 20)):
        k_fb = max(k_min, float(_c("SHRINK_K_FALLBACK", 300.0)))
        info.update({"k": k_fb, "prior": prior_cap, "method": "fallback",
                     "k_raw": None, "prior_raw": None, "tau2": None})
        return info
    n_a = np.asarray(ns, dtype="float64")
    m_a = np.asarray(ms, dtype="float64")
    v_a = np.asarray(vs, dtype="float64")
    prior_raw = float((n_a * m_a).sum() / n_a.sum())
    tau2 = float(np.mean((m_a - prior_raw) ** 2) - np.mean(v_a))
    sig2 = float(np.median(n_a * v_a))
    tau2_floor = sig2 / k_max
    k_raw = sig2 / tau2 if tau2 > 0 else float("inf")
    k = min(k_max, max(k_min, sig2 / max(tau2, tau2_floor)))
    info.update({"k": round(k, 3), "prior": round(min(prior_raw, prior_cap), 3),
                 "method": "eb", "k_raw": (round(k_raw, 3) if math.isfinite(k_raw) else None),
                 "prior_raw": round(prior_raw, 3), "tau2": round(tau2, 4),
                 "sigma2_eff": round(sig2, 2)})
    return info


def apply_shrinkage(tables):
    """metrics dict 들의 shrunk_bps 를 현재 CURRENT_SHRINK 로 다시 계산한다.

    metrics() 가 계산해 둔 값은 추정 이전(legacy)이라, 추정 뒤에 반드시 다시 써야
    부모 적합도·순위·승격이 새 축소값을 본다.
    """
    for tab in tables:
        for m in (tab.values() if isinstance(tab, dict) else tab):
            if not m:
                continue
            n = int(m.get("trades") or 0)
            if n <= 0:
                m["shrunk_bps"] = None
                continue
            mean = float(m.get("expectancy_bps") or 0.0)
            m["shrunk_legacy_bps"] = round(_shrink_raw(n, mean, SHRINK_K, SHRINK_PRIOR_BPS), 3)
            m["shrunk_bps"] = round(shrunk_bps(n, mean), 3)


def _shrunk_of(m):
    """metrics dict -> 축소 기대값.  거래 기록이 없으면 None."""
    if not m:
        return None
    v = m.get("shrunk_bps")
    if v is not None:
        return float(v)
    n = int(m.get("trades") or 0)
    if n <= 0:
        return None
    return shrunk_bps(n, m.get("expectancy_bps") or 0.0)


def metrics(nets, times=None, opens=None):
    """전략 성적표.  ``times`` = ts_close, ``opens`` = ts_open (주면 군집 t 를 계산).

    2026-11-21 (WP-C): ``days`` 는 예전 그대로 "달력 날짜 수"(저장 컬럼 의미 유지)이고,
    실제 경과 시간은 ``span_days``/``span_h`` 에 따로 둔다(D2).  ``tstat`` 도 예전
    그대로 거래 독립 가정 t 이며, 승격·챔피언은 ``t_cl``/``p_cl``(시간 군집 강건)을 쓴다.
    """
    n = len(nets)
    if n == 0:
        return {"trades": 0, "expectancy_bps": 0.0, "win_rate": 0.0, "sharpe": 0.0,
                "profit_factor": 0.0, "max_dd_bps": 0.0, "tstat": 0.0, "days": 0,
                "avg_win_bps": 0.0, "avg_loss_bps": 0.0, "shrunk_bps": None,
                "sd_bps": 0.0, "t_cl": 0.0, "p_cl": 1.0, "clusters": 0, "se_cl": None,
                "span_h": 0.0, "span_days": 0.0, "first_ts": None, "last_ts": None,
                "bucket_h": None}
    a = np.asarray(nets, dtype="float64")
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    wins = a[a > 0]
    losses = a[a < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    eq = np.cumsum(a)
    peak = np.maximum.accumulate(eq)
    dd = float((peak - eq).max()) if n else 0.0
    days = 0
    if times:
        days = len({datetime.fromtimestamp(t / 1000, timezone.utc).strftime("%Y-%m-%d")
                    for t in times})
    cs = cluster_stats(nets, opens, times) if (times or opens) else cluster_stats(nets)
    return {
        "sd_bps": round(sd, 3),
        "t_cl": round(cs["t_cl"], 4), "p_cl": cs["p_cl"], "clusters": cs["clusters"],
        "t_hac": round(cs["t_hac"], 4), "p_hac": cs["p_hac"],
        "t_prom": round(cs["t_prom"], 4), "p_prom": cs["p_prom"],
        "se_cl": cs["se_cl"], "bucket_h": cs["bucket_h"],
        "span_h": cs["span_h"] if (times or opens) else 0.0,
        "span_days": round((cs["span_h"] if (times or opens) else 0.0) / 24.0, 4),
        "first_ts": cs["first_ts"], "last_ts": cs["last_ts"],
        "trades": n,
        "expectancy_bps": round(mean, 3),
        "shrunk_bps": round(shrunk_bps(n, mean), 3),
        "win_rate": round(float((a > 0).mean()), 4),
        "sharpe": round(mean / sd * math.sqrt(n), 3) if sd > 0 else 0.0,
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0),
        "max_dd_bps": round(dd, 2),
        "tstat": round(mean / (sd / math.sqrt(n)), 3) if sd > 0 and n > 1 else 0.0,
        "days": days,
        "avg_win_bps": round(float(wins.mean()), 3) if len(wins) else 0.0,
        "avg_loss_bps": round(float(losses.mean()), 3) if len(losses) else 0.0,
    }


def _sim_clause(sim):
    """SQL filter on the arena fill-model version (seam SIM_VERSION, WP-A ledger.py).

    sim=None -> every trade; "cur" -> COALESCE(sim_ver,1) >= SIM_VERSION (corrected
    simulator); "legacy" -> older trades.  Decisions (promotion, demotion,
    retirement, champions) use "cur" only: trades of different fill models are never
    pooled in one statistic.
    """
    ver = int(getattr(config, "SIM_VERSION", 2))
    if sim == "cur":
        return " AND COALESCE(sim_ver,1) >= %d" % ver
    if sim == "legacy":
        return " AND COALESCE(sim_ver,1) < %d" % ver
    return ""


def _trade_rows(cols, start_ms=None, end_ms=None, sim=None):
    q = "SELECT %s FROM trades WHERE 1=1" % cols
    args = []
    if start_ms is not None:
        q += " AND ts_close >= ?"
        args.append(int(start_ms))
    if end_ms is not None:
        q += " AND ts_close < ?"
        args.append(int(end_ms))
    con = ledger.connect()
    try:
        if sim is not None:
            try:
                con.execute("SELECT sim_ver FROM trades LIMIT 1")
            except Exception:                           # noqa: BLE001
                # a ledger without the column holds only pre-v2 trades
                return [] if sim == "cur" else con.execute(q, args).fetchall()
            q += _sim_clause(sim)
        return con.execute(q, args).fetchall()
    finally:
        con.close()


def strategy_table(end_ms=None, sim=None):
    """name -> all-time metrics (``end_ms``: only trades closed before it;
    ``sim``: see _sim_clause)."""
    rows = _trade_rows("strategy, net_bps, ts_open, ts_close, day, generation, meta_prob",
                       end_ms=end_ms, sim=sim)
    by = defaultdict(lambda: {"nets": [], "times": [], "opens": [], "days": set(), "gen": 0,
                              "probs": []})
    for r in rows:
        d = by[r["strategy"]]
        d["nets"].append(r["net_bps"] or 0.0)
        d["times"].append(r["ts_close"] or 0)
        d["opens"].append(r["ts_open"] or r["ts_close"] or 0)
        d["days"].add(r["day"])
        d["gen"] = r["generation"] or 0
        if r["meta_prob"] is not None:
            d["probs"].append((r["net_bps"] or 0.0, r["meta_prob"]))
    out = {}
    for name, d in by.items():
        m = metrics(d["nets"], d["times"], d["opens"])
        m["generation"] = d["gen"]
        if sim:
            m["sim"] = sim
        out[name] = m
    return out


def recent_table(hours=72, end_ms=None, sim=None):
    """name -> metrics over trades closed in [end - hours, end).  end 기본값은 지금.

    ``end_ms`` (2026-11-21 WP-C, A5/D4): 부모 선택은 자식 홀드아웃 시작 이전에 닫힌
    거래만 보아야 한다 — 같은 구간으로 부모를 고르고 자식을 채점하면 승자의 저주다.
    ``sim``: 체결 모형 버전 필터(_sim_clause).
    """
    end = int(time.time() * 1000) if end_ms is None else int(end_ms)
    cutoff = int(end - hours * 3600 * 1000)
    rows = _trade_rows("strategy, net_bps, ts_open, ts_close", start_ms=cutoff,
                       end_ms=end_ms, sim=sim)
    by = defaultdict(lambda: {"nets": [], "times": [], "opens": []})
    for r in rows:
        d = by[r["strategy"]]
        d["nets"].append(r["net_bps"] or 0.0)
        d["times"].append(r["ts_close"] or 0)
        d["opens"].append(r["ts_open"] or r["ts_close"] or 0)
    out = {k: metrics(v["nets"], v["times"], v["opens"]) for k, v in by.items()}
    if sim:
        for m in out.values():
            m["sim"] = sim
    return out


def sim_ver_of(m):
    """sim_ver stored with a score: SIM_VERSION for a corrected-simulator record, 1 for a
    legacy one, None when the record mixes or does not say (ledger schema 3)."""
    s = (m or {}).get("sim")
    if s == "cur":
        return int(getattr(config, "SIM_VERSION", 2))
    if s == "legacy":
        return 1
    return None


def prefer_sim(cur, legacy, min_trades, count=lambda m: int((m or {}).get("trades") or 0)):
    """Per strategy ONE record: the corrected-simulator record when it has
    ``min_trades``, otherwise the legacy record — never a pooled mix (breeding only;
    decisions use the corrected record alone)."""
    out = {}
    for nm in set(cur) | set(legacy):
        c, l = cur.get(nm), legacy.get(nm)
        if c is not None and (count(c) >= min_trades or l is None):
            out[nm] = c
        else:
            out[nm] = l
    return out


# ------------------------------------------------ 축 2: 레짐 x 방향 분리 채점
def regime_of(features):
    """A closed trade's (regime, side) bucket from the features stored at entry.

    regime = 추세/횡보 x 고변동/저변동.  A crash week makes every short genome look
    good; scoring each (regime, direction) cell separately and breeding from the
    best parent of every populated cell is what stops one regime from owning the
    whole pool.
    """
    try:
        trend = abs(float(features.get("ret_300s") or 0.0)) >= config.REGIME_TREND_BPS
        vol = float(features.get("vol_ratio") or 0.0) >= config.REGIME_VOL_X
    except (TypeError, ValueError, AttributeError):
        trend, vol = False, False
    return ("trend" if trend else "range") + ("_hi" if vol else "_lo")


def regime_table(hours=72, end_ms=None, sim=None):
    """name -> {"b": {(regime, side): [n, sum_net]}, "sl", "n", "long"}.

    One pass over the closed trades: bucket expectancy, stop-out share and the
    long/short mix, so parent selection and admission can be judged per
    regime x direction instead of on one pooled average.
    ``end_ms``: only trades closed before it (parent selection before the holdout).
    """
    end = int(time.time() * 1000) if end_ms is None else int(end_ms)
    cutoff = int(end - hours * 3600 * 1000)
    rows = _trade_rows("strategy, net_bps, side, exit_reason, features", start_ms=cutoff,
                       end_ms=end_ms, sim=sim)
    out = {}
    for r in rows:
        try:
            f = json.loads(r["features"] or "{}")
        except Exception:
            f = {}
        reg = regime_of(f)
        side = "long" if (r["side"] or 0) > 0 else "short"
        d = out.get(r["strategy"])
        if d is None:
            d = out[r["strategy"]] = {"b": {}, "sl": 0, "n": 0, "long": 0, "net": 0.0}
        key = (reg, side)
        cell = d["b"].get(key)
        if cell is None:
            cell = d["b"][key] = [0, 0.0]
        net = float(r["net_bps"] or 0.0)
        cell[0] += 1
        cell[1] += net
        d["n"] += 1
        d["net"] += net
        if side == "long":
            d["long"] += 1
        if (r["exit_reason"] or "") == "sl":
            d["sl"] += 1
    return out


def regime_summary(reg, names=None):
    """Pool-level mix: trades/expectancy per (regime, side) cell and side share."""
    cells = defaultdict(lambda: [0, 0.0])
    sl = n = longs = 0
    for name, d in reg.items():
        if names is not None and name not in names:
            continue
        n += d["n"]
        sl += d["sl"]
        longs += d["long"]
        for key, (cnt, s) in d["b"].items():
            cells[key][0] += cnt
            cells[key][1] += s
    out = {"trades": n, "long_share": round(longs / float(n), 3) if n else 0.0,
           "short_share": round(1.0 - longs / float(n), 3) if n else 0.0,
           "sl_share": round(sl / float(n), 3) if n else 0.0,
           "sl_tp_like": round(sl / float(max(1, n - sl)), 3) if n else 0.0,
           "cells": {}}
    for (reg_name, side), (cnt, s) in sorted(cells.items()):
        out["cells"]["%s|%s" % (reg_name, side)] = {
            "trades": cnt, "exp_bps": round(s / cnt, 2) if cnt else 0.0}
    return out


def bucket_parents(reg, status, rec_stats, limit=8):
    """Best parent of every populated (regime, side) cell (축 2).

    A genome that only works when the market trends down never reaches the top-10
    winners on the pooled average, so its cell gets no evolutionary pressure at
    all.  These parents give every cell a voice, and their children still have to
    clear the replay floor before entering the pool.
    """
    out = []
    for key in sorted({k for d in reg.values() for k in d["b"]}):
        best = None
        for name, d in reg.items():
            if name not in status:
                continue
            cell = d["b"].get(key)
            if cell is None or cell[0] < config.REGIME_MIN_TRADES:
                continue
            exp = cell[1] / cell[0]
            if exp <= config.RETIRE_EXPECTANCY_BPS:
                continue
            if best is None or exp > best[1]:
                best = (name, exp, cell[0])
        if best:
            out.append({"bucket": "%s|%s" % key, "name": best[0],
                        "exp_bps": round(best[1], 2), "trades": best[2]})
        if len(out) >= limit:
            break
    return out


def load_exit_policy():
    """state/exit_policy.json written by exittune.py (축 2 오프라인 튜닝)."""
    if not getattr(config, "EXIT_TUNE_ENABLED", True):
        return None
    path = os.path.join(config.STATE, "exit_policy.json")
    try:
        with open(path) as f:
            pol = json.load(f)
    except Exception:
        return None
    if not isinstance(pol, dict) or not pol.get("global"):
        return None
    return pol


# ------------------------------------------------------------- meta filter

# 2026-11-21 (WP-C, D9): the entry features alone cannot tell a long from a short
# taken at the same instant (same inputs, opposite labels -> AUC 0.53).  The model now
# also sees the trade side, the genome's own exit settings and its family.  These are
# known at entry time; ``exit_reason`` (the outcome) is never a feature.
META_SCHEMA = 2
META_CONTEXT_COLUMNS = ("ctx_side", "ctx_tp", "ctx_sl", "ctx_hold", "ctx_trail", "ctx_family")


def meta_context_features(side, family, params, family_codes):
    """Context columns for one trade (training here, inference in arena.py).

    ``family_codes`` comes from meta_filter.json; an unknown family gets -1.
    """
    p = params or {}

    def num(k):
        try:
            v = float(p.get(k))
            return v if math.isfinite(v) else float("nan")
        except (TypeError, ValueError):
            return float("nan")
    return {"ctx_side": float(1 if (side or 0) > 0 else -1),
            "ctx_tp": num("tp"), "ctx_sl": num("sl"), "ctx_hold": num("hold"),
            "ctx_trail": num("trail"),
            "ctx_family": float((family_codes or {}).get(family, -1))}


def _write_model_atomic(booster, meta):
    """Model via temp + os.replace, meta LAST, then bump the model mtime (D10).

    arena.py reloads when the model file's mtime grows and then reads the meta; a
    reload between the two replaces would pair the new model with the old meta, so
    the model mtime is bumped once more after the meta is in place.  The meta
    carries the model's sha256 so a reader can verify the pair.
    """
    import hashlib
    tmp = MODEL_PATH + ".tmp"
    booster.save_model(tmp)
    with open(tmp, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    os.replace(tmp, MODEL_PATH)
    meta = dict(meta)
    meta["model_sha256"] = sha
    write_json_atomic(MODEL_META, meta)
    try:
        mt = os.path.getmtime(MODEL_PATH)
        bump = max(time.time(), mt + 1.0)
        os.utime(MODEL_PATH, (bump, bump))
    except OSError:
        pass
    return sha


def _meta_rows(rows, strat_info, family_codes):
    """Deduplicated (open, close, x_dict, label, net) rows for the meta model.

    Clone strategies book the very same trade (same symbol, side, entry and exit
    time, same net): one copy is kept, otherwise clones dominate the fit (D13).
    """
    data, seen, dup = [], set(), 0
    liq_spec = _liq_spec()
    for r in rows:
        try:
            f = json.loads(r["features"] or "{}")
        except Exception:
            continue
        if not f:
            continue
        ts_close = int(r["ts_close"] or 0)
        ts_open = int(r["ts_open"] or ts_close)
        net = float(r["net_bps"] or 0.0)
        key = (r["symbol"], ts_open, ts_close, int(r["side"] or 0), round(net, 3))
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        fam, params = strat_info.get(r["strategy"], (None, {}))
        # review minor 4: stored entry features of trades booked before the
        # liquidation-side fix (no fv / fv < 2) carry swapped liq columns
        fix_liq_rows([f], liq_spec)
        x = {k: v for k, v in f.items() if k not in META_EXCLUDE_FEATURES and k != "fv"}
        x.update(meta_context_features(r["side"], fam, params, family_codes))
        data.append((ts_open, ts_close, x, 1 if net > 0 else 0, net))
    return data, dup


def select_book_definition(data, min_rows=None):
    """One order-book definition per model (wave 2, WP-A book fix).

    If at least META_MIN_TRAIN_ROWS rows carry every corrected ``*_v2`` book column,
    the model trains on those rows only with the v2 columns and WITHOUT the six old
    (wrong) ones -> "v2".  Otherwise it trains on the old columns and every v2 key is
    dropped -> "v1".  A model never mixes the two definitions.
    """
    min_rows = config.META_MIN_TRAIN_ROWS if min_rows is None else int(min_rows)
    bmap = book_v2_map()
    old, new = list(bmap.keys()), list(bmap.values())

    def has_v2(x):
        for c in new:
            v = x.get(c)
            if v is None or not isinstance(v, (int, float)) or v != v:
                return False
        return True
    v2_rows = [d for d in data if has_v2(d[2])]
    out = []
    if len(v2_rows) >= min_rows:
        for d in v2_rows:
            x = {k: v for k, v in d[2].items() if k not in old}
            out.append((d[0], d[1], x, d[3], d[4]))
        return out, "v2"
    for d in data:
        x = {k: v for k, v in d[2].items() if k not in new}
        out.append((d[0], d[1], x, d[3], d[4]))
    return out, "v1"


def train_meta_filter(write=True):
    """Walk-forward LightGBM meta filter (shadow).  2026-11-21 WP-C rewrite (D9/D10/D14).

    * test fold = trades that OPEN in a 2 h block; train = trades whose CLOSE is at
      least the embargo before the earliest test entry (purge on the full trade
      interval: no training label overlaps any test trade's life);
    * features: entry features + side / exit genes / family (META_CONTEXT_COLUMNS);
    * clone trades are deduplicated;
    * the design matrix is built once and every fold slices a prefix of it, and only
      the last META_MAX_FOLDS blocks are evaluated (no quadratic re-read);
    * model and meta are written atomically (meta last).
    """
    # one fill-model version only (seam SIM_VERSION): the corrected simulator's trades
    # once there are enough of them, otherwise the legacy ones — never mixed
    cols = "strategy, symbol, side, net_bps, features, ts_open, ts_close"
    rows = _trade_rows(cols, sim="cur")
    sim_used = "cur"
    if len(rows) < config.META_MIN_TRAIN_ROWS:
        rows = _trade_rows(cols, sim="legacy")
        sim_used = "legacy"
    rows = sorted(rows, key=lambda r: int(r["ts_close"] or 0))
    strat_info = {}
    try:
        for s in ledger.load_strategies(("active", "candidate", "retired")):
            strat_info[s["name"]] = (s["family"], s.get("params") or {})
    except Exception as exc:                            # noqa: BLE001
        log.warning("meta filter: strategy table unreadable: %r", exc)
    family_codes = {f: i for i, f in enumerate(sorted({v[0] for v in strat_info.values()
                                                       if v[0]}))}
    data, dup = _meta_rows(rows, strat_info, family_codes)
    data, book_def = select_book_definition(data)
    if len(data) < config.META_MIN_TRAIN_ROWS:
        return {"status": "insufficient", "rows": len(data), "duplicates_dropped": dup,
                "sim": sim_used, "book_def": book_def, "need": config.META_MIN_TRAIN_ROWS}
    import lightgbm as lgb
    data.sort(key=lambda d: d[1])
    days_n = len({d[1] // 86_400_000 for d in data})
    # hour·dow 는 하루치 데이터에서 "그 시각에 시장이 어디로 갔나"를 그대로 외우는
    # 키였다(특징 중요도 1위 hour).  진입 피처에는 남아 있지만 학습에서는 뺀다.
    counts = defaultdict(int)
    for d in data:
        for k in d[2]:
            counts[k] += 1
    base = sorted(k for k, c in counts.items()
                  if c >= 0.9 * len(data) and k not in META_CONTEXT_COLUMNS)
    feats = base + list(META_CONTEXT_COLUMNS)
    if not base:
        return {"status": "error", "error": "no feature left after hour/dow removal"}
    # missing entry features -> 0.0 exactly like arena.MetaFilter.prob; missing genome
    # exit genes stay NaN (LightGBM "missing")
    X = np.array([[float(d[2].get(k)) if d[2].get(k) is not None else 0.0
                   for k in feats] for d in data], dtype="float64")
    y = np.array([d[3] for d in data], dtype="int64")
    nets_all = np.array([d[4] for d in data], dtype="float64")
    closes = np.array([d[1] for d in data], dtype="int64")
    opens = np.array([d[0] for d in data], dtype="int64")
    cat_idx = [feats.index("ctx_family")]
    open_blocks = opens // _META_BLOCK_MS
    blocks = sorted(set(open_blocks.tolist()))
    max_folds = int(_c("META_MAX_FOLDS", 24))
    max_train = int(_c("META_MAX_TRAIN_ROWS", 300000))
    folds = []
    aucs = []
    oos_pred = []
    for test_block in blocks[1:][-max_folds:]:
        te_idx = np.flatnonzero(open_blocks == test_block)
        if te_idx.size < 10:
            continue
        # purge: every training label closed an embargo before the first test entry
        train_end = int(opens[te_idx].min()) - _META_EMBARGO_MS
        n_tr = int(np.searchsorted(closes, train_end, side="left"))
        lo = max(0, n_tr - max_train)
        if n_tr - lo < 100:
            continue
        Xtr, ytr = X[lo:n_tr], y[lo:n_tr]
        Xte, yte = X[te_idx], y[te_idx]
        block_start = int(test_block) * _META_BLOCK_MS
        if len(set(ytr.tolist())) < 2:
            continue
        ds = lgb.Dataset(Xtr, label=ytr, free_raw_data=True, categorical_feature=cat_idx)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=15,
                      min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
                      bagging_freq=1, verbose=-1, num_threads=2)
        booster = lgb.train(params, ds, num_boost_round=60)
        pred = booster.predict(Xte)
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(yte, pred)) if len(set(yte.tolist())) > 1 else float("nan")
        except Exception:
            auc = float("nan")
        nets = nets_all[te_idx]
        keep = pred >= config.META_PROB_THRESHOLD
        folds.append({"test_block": _block_label(test_block),
                      "test_day": _block_label(test_block),   # 이전 리포트 호환
                      "train_rows": int(n_tr - lo), "test_rows": int(te_idx.size),
                      "train_until": _block_label(train_end // _META_BLOCK_MS),
                      "purge_ms_before_block": int(block_start - train_end),
                      "auc": None if math.isnan(auc) else round(auc, 4),
                      "raw_expectancy_bps": round(float(nets.mean()), 3),
                      "filtered_expectancy_bps": round(float(nets[keep].mean()), 3) if keep.any() else None,
                      "filtered_share": round(float(keep.mean()), 3)})
        if not math.isnan(auc):
            aucs.append(auc)
        oos_pred.append((pred, nets, keep))

    # final model on everything, used live as a shadow filter
    Xall, yall = X, y
    imports = []
    if len(set(yall.tolist())) > 1 and write:
        ds = lgb.Dataset(Xall, label=yall, categorical_feature=cat_idx)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=15,
                      min_data_in_leaf=20, feature_fraction=0.8, bagging_fraction=0.8,
                      bagging_freq=1, verbose=-1, num_threads=4)
        booster = lgb.train(params, ds, num_boost_round=80)
        _write_model_atomic(booster, {
            "schema": META_SCHEMA,
            "sim": sim_used, "sim_version": int(getattr(config, "SIM_VERSION", 2)),
            "book_def": book_def,
            "columns": feats, "threshold": config.META_PROB_THRESHOLD,
            "context_columns": list(META_CONTEXT_COLUMNS),
            "family_codes": family_codes,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "rows": len(data), "duplicates_dropped": dup,
            "positive_rate": float(yall.mean()),
            "block_hours": META_FOLD_BLOCK_HOURS,
            "embargo_hours": META_EMBARGO_HOURS,
            "fold_key": "ts_open", "purge": "train ts_close < first test ts_open - embargo",
            "excluded_features": list(META_EXCLUDE_FEATURES),
            "fold_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        })
        imp = booster.feature_importance(importance_type="gain")
        imports = sorted([{"feature": f, "gain": round(float(g), 1)} for f, g in zip(feats, imp)],
                         key=lambda x: -x["gain"])[:12]

    pooled_raw, pooled_filt = [], []
    for pred, nets, keep in oos_pred:
        pooled_raw.extend(nets.tolist())
        pooled_filt.extend(nets[keep].tolist())
    return {
        "status": "trained",
        "schema": META_SCHEMA,
        "sim": sim_used,
        "book_def": book_def,
        "rows": len(data),
        "duplicates_dropped": dup,
        "days": days_n,
        "blocks": len(blocks),
        "folds_evaluated_max": max_folds,
        "block_hours": META_FOLD_BLOCK_HOURS,
        "embargo_hours": META_EMBARGO_HOURS,
        "excluded_features": list(META_EXCLUDE_FEATURES),
        "folds": folds,
        "mean_fold_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "pooled_oos_raw_expectancy_bps": round(float(np.mean(pooled_raw)), 3) if pooled_raw else None,
        "pooled_oos_filtered_expectancy_bps": round(float(np.mean(pooled_filt)), 3) if pooled_filt else None,
        "pooled_oos_filtered_share": round(len(pooled_filt) / len(pooled_raw), 3) if pooled_raw else None,
        "top_features": imports,
        "model_path": MODEL_PATH if imports else None,
    }


# ---------------------------------------------------------------- pool tools

def _created_at(name):
    con = ledger.connect()
    r = con.execute("SELECT created_at FROM strategies WHERE name=?", (name,)).fetchone()
    con.close()
    if not r or not r["created_at"]:
        return None
    try:
        return datetime.strptime(r["created_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _age_hours(name, cache):
    if name in cache:
        created = cache[name]
    else:
        created = _created_at(name)
        cache[name] = created
    if created is None:
        return 999.0
    return (datetime.now(timezone.utc) - created).total_seconds() / 3600.0


def pool_counts():
    con = ledger.connect()
    rows = con.execute("SELECT status, COUNT(*) n FROM strategies GROUP BY status").fetchall()
    con.close()
    d = {r["status"]: r["n"] for r in rows}
    return {"active": d.get("active", 0), "candidate": d.get("candidate", 0),
            "retired": d.get("retired", 0), "live": d.get("active", 0) + d.get("candidate", 0)}


def horizon_mix(rows, rec_stats=None):
    """Pool composition by holding horizon: 스윙·중기 보유 vs 초단타.

    The brief is "단타 비중을 줄이고 길게 들고가는 전략을 늘려라", so the pool's
    swing share is a first-class number of every cycle, next to the edge that
    each side actually earned over 72 h.
    """
    d = {"swing": 0, "scalp": 0, "swing_trades": 0, "scalp_trades": 0,
         "swing_sum": 0.0, "scalp_sum": 0.0}
    for s in rows:
        cls = strategies.horizon_of(s["family"], s.get("params"))
        d[cls] += 1
        if rec_stats:
            m = rec_stats.get(s["name"]) or {}
            n = int(m.get("trades") or 0)
            d[cls + "_trades"] += n
            d[cls + "_sum"] += float(m.get("expectancy_bps") or 0.0) * n
    for k in ("swing", "scalp"):
        n = d[k + "_trades"]
        d[k + "_exp_bps"] = round(d.pop(k + "_sum") / n, 2) if n else 0.0
    tot = d["swing"] + d["scalp"]
    d["swing_share"] = round(d["swing"] / float(tot), 3) if tot else 0.0
    d["scalp_share"] = round(d["scalp"] / float(tot), 3) if tot else 0.0
    return d


# ------------------------------------------- 2026-11-21 WP-C: pool decisions
# 감사 A2/D1/D6/D13/D14.  Pure functions: they read stats dicts and return status
# operations; main() applies every operation in ONE transaction after the child
# replay (commit_cycle), so a cycle that dies mid-replay leaves the pool untouched.

def trade_fingerprint(m):
    """Identity of a 72 h trade record: clones (identical trades) share it (D13)."""
    m = m or {}
    return (int(m.get("trades") or 0), round(float(m.get("expectancy_bps") or 0.0), 4),
            round(float(m.get("sd_bps") or 0.0), 3), m.get("first_ts"), m.get("last_ts"))


def promotion_eligible(m, age_h):
    """Outcome-independent eligibility for the promotion test.

    Nothing here looks at the sign or size of the returns, so the BH denominator
    (every eligible candidate) is fixed before the test is run.
    """
    m = m or {}
    trades = int(m.get("trades") or 0)
    if age_h < config.CANDIDATE_PROTECT_HOURS:                     # D6
        return False
    if trades < max(config.CANDIDATE_MIN_TRADES_PROMOTE, config.CANDIDATE_PROTECT_MIN_TRADES):
        return False
    if float(m.get("span_h") or 0.0) < float(_c("PROMOTE_MIN_SPAN_HOURS", 24.0)):   # D2
        return False
    if int(m.get("clusters") or 0) < int(_c("PROMOTE_MIN_CLUSTERS", 8)):
        return False
    return True


def judge_promotions(cand_names, rec_stats, ages):
    """Candidates that earn ``active`` this cycle (감사 A2/D1).

    1. eligible = past protection, >= 20 trades, real time span >= 24 h, >= 8 clusters;
    2. clones (same trade fingerprint) count as ONE hypothesis (D13);
    3. one-sided p from the time-clustered t (trades in one bucket are not independent);
    4. Benjamini-Hochberg over every eligible hypothesis at PROMOTE_FDR_Q with
       m >= PROMOTE_FDR_MIN_TESTS;
    5. and on top: t_cl >= PROMOTE_MIN_TSTAT, raw mean > 0, shrunk > 0
       (shrunk = min(EB, legacy), so never looser than the old gate).
    """
    eligible = [nm for nm in cand_names
                if promotion_eligible(rec_stats.get(nm), ages.get(nm, 0.0))]
    groups = defaultdict(list)
    for nm in eligible:
        groups[trade_fingerprint(rec_stats.get(nm))].append(nm)
    reps, clones = {}, {}
    for fp, names in groups.items():
        names = sorted(names)
        reps[names[0]] = names
        for other in names[1:]:
            clones[other] = names[0]
    # both binding (review M1): the larger of the cluster p and the HAC p
    pvals = {nm: _p_prom(rec_stats.get(nm)) for nm in reps}
    q = float(_c("PROMOTE_FDR_Q", 0.05))
    m_min = int(_c("PROMOTE_FDR_MIN_TESTS", 20))
    passed = bh_select(pvals, q, m_min)
    t_min = float(_c("PROMOTE_MIN_TSTAT", 2.0))
    promote = []
    for nm in sorted(passed):
        m = rec_stats.get(nm) or {}
        if (_t_prom(m) >= t_min
                and float(m.get("expectancy_bps") or 0.0) > 0
                and (_shrunk_of(m) or 0.0) > 0):
            promote.append(nm)
    info = {"eligible": len(eligible), "hypotheses": len(reps), "clones": len(clones),
            "m": max(len(reps), m_min), "q": q, "bh_passed": len(passed),
            "promoted": len(promote), "t_min": t_min,
            "min_span_h": float(_c("PROMOTE_MIN_SPAN_HOURS", 24.0)),
            "min_clusters": int(_c("PROMOTE_MIN_CLUSTERS", 8))}
    return promote, info


def own_shrunk_bps(m):
    """The strategy's OWN shrunk mean (legacy K=30 / -11): independent of the pool,
    so a pool-level EB re-estimate can never demote a strategy (review M2)."""
    m = m or {}
    n = int(m.get("trades") or 0)
    if n <= 0:
        return None
    return _shrink_raw(n, float(m.get("expectancy_bps") or 0.0), SHRINK_K, SHRINK_PRIOR_BPS)


def active_keeps_evidence(m_post, m_recent=None, prev_streak=0):
    """(keep, new_streak) for an active strategy (review M2: hysteresis).

    Demote only on the strategy's own evidence, never because of a pool-level K:
      * its UNSHRUNK clustered t on trades since its promotion (``m_post``; the 72 h
        record when no promotion time is known) is below ACTIVE_DEMOTE_POST_TSTAT (0)
        on >= ACTIVE_DEMOTE_MIN_TRADES trades, or
      * its own shrunk mean (legacy K, ``own_shrunk_bps``) over the recent record is
        below 0 on ACTIVE_DEMOTE_STREAK (2) consecutive cycles.
    keep is None when there is nothing to judge.
    """
    m_post = m_post or {}
    m_recent = m_post if m_recent is None else (m_recent or {})
    min_n = int(_c("ACTIVE_DEMOTE_MIN_TRADES", 20))
    streak = int(prev_streak or 0)
    judged = False
    if int(m_recent.get("trades") or 0) >= min_n:
        judged = True
        s = own_shrunk_bps(m_recent)
        streak = streak + 1 if (s is not None and s < 0) else 0
    if int(m_post.get("trades") or 0) >= min_n:
        judged = True
        if float(m_post.get("t_cl") or 0.0) < float(_c("ACTIVE_DEMOTE_POST_TSTAT", 0.0)):
            return False, streak
    if streak >= int(_c("ACTIVE_DEMOTE_STREAK", 2)):
        return False, streak
    return (True if judged else None), streak


def plan_pool_ops(current, rec_stats, ages, pool_class, gen, activity=None,
                  promo_stats=None, post_stats=None, state=None):
    """Retire / demote / cull / promote decisions for this cycle, as operations.

    ``rec_stats`` = 72 h records of the corrected simulator only (performance
    decisions); ``activity`` = 72 h records over every trade (default rec_stats),
    used only for the zero-signal cull, which is about activity, not performance —
    so a fill-model switch cannot mass-cull candidates that are trading.

    ``promo_stats`` = per-candidate record judged for promotion (default rec_stats;
    main() widens the window for long-hold strategies, review M3); ``post_stats`` =
    actives' records since promotion and ``state`` = {name: {"neg_streak": n}} for the
    demotion hysteresis (review M2).

    Returns {"retired", "demoted", "promoted", "protected", "ops", "promotion",
    "state"}; ``state`` = per-strategy updates committed with the ops.
    ``ops`` = [(name, new_status, note)] in the order they must be applied.
    The retire cap (MAX_RETIRE_PER_CYCLE) bounds retirements only; promotion is a
    separate pass over every candidate and can never be starved by it (D6).
    """
    status = {s["name"]: s for s in current}
    active_n = sum(1 for s in current if s["status"] == "active")
    retired, demoted, promoted, protected_cands, ops = [], [], [], [], []
    gone = set()

    def _retire_key(kv):
        nm, m = kv
        return (0 if pool_class.get(nm) == "scalp" else 1, m["expectancy_bps"])

    # ---- 3. retire statistically negative actives (unchanged rule: per-trade t)
    for name, m in sorted(rec_stats.items(), key=_retire_key):
        if name not in status or status[name]["status"] != "active":
            continue
        if len(retired) >= config.MAX_RETIRE_PER_CYCLE:
            break
        if (m["trades"] >= config.MIN_TRADES_FOR_RANK
                and m["expectancy_bps"] < config.RETIRE_EXPECTANCY_BPS
                and m["tstat"] <= config.RETIRE_MAX_TSTAT):
            # review minor 2: no floor - noise actives are not kept to meet
            # MIN_ACTIVE_STRATEGIES (the parent fallback covers a thin pool instead)
            retired.append({"name": name, "recent": m})
            gone.add(name)
            ops.append((name, "retired", "retired gen%d: exp %.2f bps over %d trades"
                        % (gen, m["expectancy_bps"], m["trades"])))
    # ---- 3a. demote actives whose own evidence is gone (hysteresis, review M2)
    post_stats = post_stats or {}
    state = state or {}
    new_state = {}
    for s in current:
        nm = s["name"]
        if s["status"] != "active" or nm in gone:
            continue
        m_recent = rec_stats.get(nm)
        m_post = post_stats.get(nm, m_recent)
        keep, streak = active_keeps_evidence(m_post, m_recent,
                                             (state.get(nm) or {}).get("neg_streak", 0))
        new_state[nm] = {"neg_streak": streak}
        if keep is False:
            m = m_post or {}
            demoted.append({"name": nm, "recent": m_recent or {}})
            gone.add(nm)
            new_state[nm] = {"neg_streak": 0, "promoted_ts": None}
            ops.append((nm, "candidate",
                        "demoted gen%d: own evidence lost (post-promotion t_cl %.2f over %d "
                        "trades, negative own-shrunk streak %d)"
                        % (gen, float(m.get("t_cl") or 0.0), int(m.get("trades") or 0),
                           streak)))
    # ---- 3b. candidate hygiene (same rules as before; protection unchanged)
    cand_names = [s["name"] for s in current if s["status"] == "candidate"]
    cand_names.sort(key=lambda nm: (0 if pool_class.get(nm) == "scalp" else 1,
                                    rec_stats.get(nm, {}).get("expectancy_bps", 0.0)))
    act = rec_stats if activity is None else activity
    for nm in cand_names:
        m = rec_stats.get(nm, {})
        age_h = ages.get(nm, 999.0)
        trades = m.get("trades", 0)
        act_trades = (act.get(nm) or {}).get("trades", 0)
        protected = (age_h < config.CANDIDATE_PROTECT_HOURS
                     or trades < config.CANDIDATE_PROTECT_MIN_TRADES)
        if protected and not (act_trades < 5 and age_h >= config.CANDIDATE_MAX_IDLE_HOURS):
            protected_cands.append(nm)
        if len(retired) >= config.MAX_RETIRE_PER_CYCLE:
            continue
        if act_trades < 5 and age_h >= config.CANDIDATE_MAX_IDLE_HOURS:
            retired.append({"name": nm, "recent": m or {"expectancy_bps": 0.0, "trades": 0}})
            gone.add(nm)
            ops.append((nm, "retired", "culled gen%d: no signal in %.0f h" % (gen, age_h)))
        elif (not protected
              and m.get("expectancy_bps", 0.0) < config.RETIRE_EXPECTANCY_BPS
              and m.get("tstat", 0.0) <= config.RETIRE_MAX_TSTAT):
            retired.append({"name": nm, "recent": m})
            gone.add(nm)
            ops.append((nm, "retired",
                        "culled gen%d: candidate exp %.2f bps over %d trades after %.0f h"
                        % (gen, m["expectancy_bps"], trades, age_h)))
    # ---- 3c. promotion: its own pass, protection applies, retire cap does not
    # BH denominator = every candidate (outcome-independent); a candidate culled above
    # still counts as a hypothesis but cannot be promoted
    pstats = rec_stats if promo_stats is None else promo_stats
    promote, pinfo = judge_promotions(cand_names, pstats, ages)
    promote = [nm for nm in promote if nm not in gone]
    if config.arena_scope_active():       # ARENA_SCOPE: out-of-scope is never promoted
        # (the BH denominator is left as it was; filtering afterwards can only be stricter)
        promote = [nm for nm in promote if nm in status and config.arena_family_in_scope(
            status[nm]["family"], status[nm].get("params"))]
    pinfo["promoted"] = len(promote)
    for nm in promote:
        m = pstats.get(nm) or {}
        new_state[nm] = {"neg_streak": 0, "promoted_ts": "now"}
        promoted.append({"name": nm, "recent": m})
        ops.append((nm, "active",
                    "promoted gen%d: exp %.2f bps (shrunk %.2f) t_cl %.2f over %d trades, "
                    "%d clusters, %.0f h" % (gen, m.get("expectancy_bps", 0.0),
                                             _shrunk_of(m) or 0.0, m.get("t_cl", 0.0),
                                             m.get("trades", 0), m.get("clusters", 0),
                                             m.get("span_h", 0.0))))
    return {"retired": retired, "demoted": demoted, "promoted": promoted,
            "protected": protected_cands, "ops": ops, "promotion": pinfo,
            "state": new_state}


STATE_TABLE_SQL = """CREATE TABLE IF NOT EXISTS evo_strategy_state (
    name        TEXT PRIMARY KEY,
    promoted_ts INTEGER,            -- ms; trades from here on are post-promotion
    neg_streak  INTEGER DEFAULT 0,  -- consecutive cycles with own shrunk mean < 0
    gen         INTEGER,
    updated_ts  INTEGER
)"""


def load_strategy_state(con=None):
    """{name: {"promoted_ts", "neg_streak"}} - evolve's own table (review M2)."""
    own = con is None
    con = con or ledger.connect()
    try:
        con.execute(STATE_TABLE_SQL)
        rows = con.execute("SELECT name, promoted_ts, neg_streak FROM evo_strategy_state").fetchall()
        return {r[0]: {"promoted_ts": r[1], "neg_streak": int(r[2] or 0)} for r in rows}
    finally:
        if own:
            con.close()


def post_promotion_stats(state, names):
    """name -> metrics of corrected-simulator trades opened since its promotion."""
    want = {nm: (state.get(nm) or {}).get("promoted_ts") for nm in names}
    want = {nm: ts for nm, ts in want.items() if ts}
    if not want:
        return {}
    rows = _trade_rows("strategy, net_bps, ts_open, ts_close", sim="cur")
    by = defaultdict(lambda: ([], [], []))
    for r in rows:
        ts0 = want.get(r["strategy"])
        if ts0 is None or int(r["ts_open"] or 0) < int(ts0):
            continue
        d = by[r["strategy"]]
        d[0].append(r["net_bps"] or 0.0)
        d[1].append(r["ts_close"] or 0)
        d[2].append(r["ts_open"] or 0)
    return {nm: metrics(*v) for nm, v in by.items()}


def virtual_pool(current, ops):
    """``current`` (active+candidate rows) with the planned status ops applied."""
    new_status = {}
    for nm, st, _note in ops:
        new_status[nm] = st
    out = []
    for s in current:
        st = new_status.get(s["name"], s["status"])
        if st in ("active", "candidate"):
            d = dict(s)
            d["status"] = st
            out.append(d)
    return out


def param_signature(family, params, scope=None):
    """Canonical genome identity: family + params (private keys dropped, floats rounded).

    Two children with the same signature are the same strategy (C3 made exit-only
    variants collapse to one genome); only the first is replayed (D13).
    """
    def norm(v):
        if isinstance(v, float):
            return float("%.6g" % v) if math.isfinite(v) else str(v)
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in v.items() if not str(k).startswith("_")}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        return v
    p = norm(dict(params or {}))
    if scope is not None:
        p["scope"] = scope
    elif "scope" not in p:
        p["scope"] = "all"
    return "%s|%s" % (family, json.dumps(p, sort_keys=True, default=str))


def dedup_child_jobs(jobs, known_signatures=()):
    """Drop jobs whose genome already exists (any status) or repeats an earlier job."""
    seen = set(known_signatures or ())
    out, dropped = [], 0
    for j in jobs:
        sig = param_signature(j[1], j[2], j[3])
        if sig in seen:
            dropped += 1
            continue
        seen.add(sig)
        out.append(j)
    return out, dropped


def all_strategy_names(con=None):
    """Every strategy name ever stored (active, candidate AND retired) — D8."""
    own = con is None
    con = con or ledger.connect()
    try:
        return {r[0] for r in con.execute("SELECT name FROM strategies").fetchall()}
    finally:
        if own:
            con.close()


def reseed_genomes():
    """Default seed genomes (A6/D7): breeding stock when the pool has no parent."""
    out = []
    # corrected definitions first (WP-B: *_v2 / *_h1 / *_f2 carry version markers)
    for fn_name in ("corrected_genomes", "default_genomes", "swing_genomes",
                    "new_family_genomes"):
        fn = getattr(strategies, fn_name, None)
        if fn is None:
            continue
        try:
            out.extend(fn())
        except Exception as exc:                        # noqa: BLE001
            log.warning("reseed: %s() failed: %r", fn_name, exc)
    seen, uniq = set(), []
    for g in out:
        if not config.arena_family_in_scope(g.get("family"), g.get("params")):   # ARENA_SCOPE
            continue
        if g.get("name") in seen:
            continue
        seen.add(g.get("name"))
        uniq.append(g)
    return uniq


def fallback_parents(pool, sel_stats, ages, taken, gen, rng, limit=10, seeds=None):
    """Parents when no active strategy can breed (감사 A6/D7).

    1. the best candidates past protection (>= 24 h, >= FITNESS_MIN_TRADES trades in
       the selection window) by shrunk expectancy, at most 2 per family;
    2. otherwise default seed genomes under FRESH names (``<seed>_rs<gen>``, never a
       retired name), which are also replayed themselves (op "reseed") and enter only
       through the same holdout admission as any child.
    Returns (parents, source) with source in {"candidates", "reseed", "none"}.
    """
    cands = []
    for s in pool:
        if s["status"] != "candidate":
            continue
        m = sel_stats.get(s["name"]) or {}
        if int(m.get("trades") or 0) < FITNESS_MIN_TRADES:
            continue
        if ages.get(s["name"], 0.0) < config.CANDIDATE_PROTECT_HOURS:
            continue
        if not config.arena_family_in_scope(s["family"], s.get("params")):   # ARENA_SCOPE
            continue
        cands.append((_shrunk_of(m) if _shrunk_of(m) is not None else -999.0, s))
    cands.sort(key=lambda x: (-x[0], x[1]["name"]))
    out, per_fam = [], defaultdict(int)
    for _v, s in cands:
        if per_fam[s["family"]] >= 2:
            continue
        per_fam[s["family"]] += 1
        out.append(s)
        if len(out) >= limit:
            break
    if out:
        return out, "candidates"
    seeds = list(reseed_genomes() if seeds is None else seeds)
    if not seeds:
        return [], "none"
    picks = list(seeds)
    rng.shuffle(picks)
    out = []
    for g in picks[:limit]:
        nm = _unique_name(taken, "%s_rs%d" % (str(g["name"]).split("_g")[0], gen))
        params = dict(g.get("params") or {})
        scope = g.get("scope") or params.get("scope", "all")
        out.append({"name": nm, "family": g["family"], "params": params, "scope": scope,
                    "status": "seed", "generation": gen, "parent": g["name"]})
    return out, "reseed"


def median_swing_hold_h(rows):
    """Median hold (h) of the swing-horizon strategies in the pool, None if none."""
    holds = []
    for s in rows or ():
        p = s.get("params") or {}
        if strategies.horizon_of(s.get("family"), p) != "swing":
            continue
        try:
            holds.append(float(p.get("hold")) / 3600.0)
        except (TypeError, ValueError):
            continue
    return round(float(np.median(holds)), 3) if holds else None


def child_min_trades(params, holdout_h):
    """Holdout trades a child needs (review M3; admission = paper-pool entry, not a
    promotion gate): max(3, min(CHILD_MIN_TRADES, ceil(2 x holdout_h / hold_h)))."""
    try:
        hold_h = max(1.0 / 60.0, float((params or {}).get("hold") or 300.0) / 3600.0)
    except (TypeError, ValueError):
        hold_h = 300.0 / 3600.0
    return int(max(3, min(int(config.CHILD_MIN_TRADES),
                          int(math.ceil(2.0 * float(holdout_h) / hold_h)))))


LAST_SELECTION = {"end_ms": None}


def selection_tables(holdout_start):
    """(sel_stats, sel_all, sel_reg): parent-selection records from trades closed
    BEFORE the child holdout (A5/D4).  Per strategy the corrected-simulator record
    when it has enough trades, else the legacy one - never pooled."""
    LAST_SELECTION["end_ms"] = holdout_start
    sel_stats = prefer_sim(recent_table(72, end_ms=holdout_start, sim="cur"),
                           recent_table(72, end_ms=holdout_start, sim="legacy"),
                           FITNESS_MIN_TRADES)
    sel_all = prefer_sim(strategy_table(end_ms=holdout_start, sim="cur"),
                         strategy_table(end_ms=holdout_start, sim="legacy"),
                         FITNESS_MIN_TRADES)
    apply_shrinkage([sel_stats, sel_all])
    sel_reg = prefer_sim(regime_table(72, end_ms=holdout_start, sim="cur"),
                         regime_table(72, end_ms=holdout_start, sim="legacy"),
                         FITNESS_MIN_TRADES, count=lambda d: int((d or {}).get("n") or 0))
    return sel_stats, sel_all, sel_reg


def promotion_window_stats(rec_stats, ages, long_stats=None):
    """Per candidate the record judged for promotion (review M3).

    The 72 h record when it is eligible on its own (the existing gate, unchanged);
    otherwise - typically a long-hold strategy that cannot reach 8 clusters of >= 2
    holds in 72 h - the window grows with its track record: the corrected-simulator
    record over PROMOTE_MAX_WINDOW_HOURS (default 336 h).  The choice depends on counts
    only (trades / span / clusters), never on returns; the same 8-cluster, HAC (lag
    growing with the span), BH and t requirements apply.  A strategy that is eligible
    on 72 h is never re-judged on a longer window (no second, easier path).
    Returns (stats, {"long_window": n, "72h": n}).
    """
    if long_stats is None:
        long_stats = recent_table(float(_c("PROMOTE_MAX_WINDOW_HOURS", 336.0)), sim="cur")
        apply_shrinkage([long_stats])
    out, win = {}, {}
    for nm in set(rec_stats) | set(long_stats):
        m72 = rec_stats.get(nm)
        ml = long_stats.get(nm)
        if m72 is not None and promotion_eligible(m72, ages.get(nm, 0.0)):
            out[nm], win[nm] = m72, 72
        elif ml is not None:
            out[nm], win[nm] = ml, float(_c("PROMOTE_MAX_WINDOW_HOURS", 336.0))
        elif m72 is not None:
            out[nm], win[nm] = m72, 72
    return out, {"long_window": sum(1 for v in win.values() if v != 72), "72h": sum(
        1 for v in win.values() if v == 72)}


def plan_holdout(hist_end_ms, hours, policy, swing_hold_h=None):
    """Child holdout split of the replay window (감사 A5/D4/D5).

    holdout = the last EVOLVE_HOLDOUT_FRAC of the window, and never earlier than the
    end of the data exittune used (``policy["data_end_ms"]`` + EVOLVE_HOLDOUT_EMBARGO_MIN):
    children are scored on time that picked no parent and tuned no exit.  A policy
    without that marker (old exittune) or one that leaves < EVOLVE_HOLDOUT_MIN_HOURS
    of holdout is not applied this cycle.  Returns (holdout_start_ms, info, policy).
    """
    frac = float(_c("EVOLVE_HOLDOUT_FRAC", 1.0 / 3.0))
    min_h = float(_c("EVOLVE_HOLDOUT_MIN_HOURS", 2.0))
    emb_ms = float(_c("EVOLVE_HOLDOUT_EMBARGO_MIN", 0.0)) * 60e3
    end = float(hist_end_ms)
    ho_h = frac * float(hours)
    # review M3: swing children need a holdout long enough to trade in - max(base,
    # EVOLVE_SWING_HOLDOUT_MULT x the pool's median swing hold), capped by the history
    # (EVOLVE_HOLDOUT_MAX_FRAC of the window).  Parents are still picked before it.
    if swing_hold_h:
        ho_h = max(ho_h, float(_c("EVOLVE_SWING_HOLDOUT_MULT", 8.0)) * float(swing_hold_h))
    ho_h = min(ho_h, float(_c("EVOLVE_HOLDOUT_MAX_FRAC", 0.75)) * float(hours))
    ho_h = max(ho_h, min(frac * float(hours), float(hours)))
    start = end - ho_h * 3600e3
    info = {"frac": frac, "end_ms": int(end), "policy_applied": bool(policy),
            "policy_end_ms": None, "reason": None, "swing_hold_h": swing_hold_h}
    if policy:
        pend = policy.get("data_end_ms")
        try:
            pend = float(pend) if pend is not None else None
        except (TypeError, ValueError):
            pend = None
        if pend is None:
            policy = None
            info.update(policy_applied=False,
                        reason="exit policy has no data_end_ms marker (pre-split exittune)")
        else:
            info["policy_end_ms"] = int(pend)
            if pend + emb_ms > start:
                if end - (pend + emb_ms) >= min_h * 3600e3:
                    start = pend + emb_ms
                else:
                    policy = None
                    info.update(policy_applied=False,
                                reason="exit policy data overlaps the child holdout")
    info["start_ms"] = int(start)
    info["hours"] = round((end - start) / 3600e3, 3)
    return int(start), info, policy


def select_champions(all_stats, live_names):
    """Champion flag (display only; nothing is deployed) — 감사 D2/A2.

    Needs a REAL time span of >= CHAMPION_MIN_DAYS (first entry to last exit, not
    distinct calendar dates), >= CHAMPION_MIN_TRADES, the old per-trade t >= 2 AND the
    time-clustered t >= CHAMPION_MIN_TSTAT, positive mean and shrunk mean, and BH-FDR
    across every eligible live strategy (clones = one hypothesis).
    """
    min_days = float(config.CHAMPION_MIN_DAYS)
    eligible = [nm for nm, m in all_stats.items()
                if nm in live_names
                and int(m.get("trades") or 0) >= config.CHAMPION_MIN_TRADES
                and float(m.get("span_days") or 0.0) >= min_days
                and int(m.get("clusters") or 0) >= int(_c("PROMOTE_MIN_CLUSTERS", 8))]
    groups = defaultdict(list)
    for nm in eligible:
        groups[trade_fingerprint(all_stats[nm])].append(nm)
    reps = [sorted(v)[0] for v in groups.values()]
    passed = bh_select({nm: _p_prom(all_stats[nm]) for nm in reps},
                       float(_c("CHAMPION_FDR_Q", 0.05)), int(_c("CHAMPION_FDR_MIN_TESTS", 20)))
    out = []
    for nm in sorted(passed):
        m = all_stats[nm]
        if (m["expectancy_bps"] > 0 and m["tstat"] >= config.CHAMPION_MIN_TSTAT
                and _t_prom(m) >= config.CHAMPION_MIN_TSTAT
                and (_shrunk_of(m) or 0.0) > 0):
            out.append(nm)
    return out, {"eligible": len(eligible), "hypotheses": len(reps), "bh_passed": len(passed)}


def commit_cycle(ops, admits, gen, con=None, state_updates=None):
    """Apply every status change and child insert of one cycle in ONE transaction (D14).

    ``admits`` = [(name, family, params, scope, parent, note)].  Children are inserted
    with a plain INSERT: a name that already exists (any status, also retired) is
    skipped, never overwritten, so a retired strategy cannot be revived by a name
    collision and inherit its old trades / created_at (D8).
    Returns {"status_changes", "inserted", "skipped"}.
    """
    import sqlite3
    own = con is None
    con = con or ledger.connect()
    inserted, skipped, stale = [], [], []
    try:
        con.execute("BEGIN IMMEDIATE")
        for nm, st, note in ops:
            # a strategy retired by someone else during the replay stays retired: a
            # planned promotion/demotion can never bring it back
            cur = con.execute("UPDATE strategies SET status=?, note=COALESCE(?,note) "
                              "WHERE name=? AND status IN ('active','candidate')",
                              (st, note, nm))
            if cur.rowcount == 0:
                stale.append(nm)
        if state_updates:
            con.execute(STATE_TABLE_SQL)
            now_ms = int(time.time() * 1000)
            for nm, upd in state_updates.items():
                if nm in stale:
                    continue
                cur = con.execute("SELECT promoted_ts FROM evo_strategy_state WHERE name=?",
                                  (nm,)).fetchone()
                pts = cur[0] if cur else None
                if "promoted_ts" in upd:
                    pts = now_ms if upd["promoted_ts"] == "now" else upd["promoted_ts"]
                con.execute("INSERT OR REPLACE INTO evo_strategy_state(name,promoted_ts,"
                            "neg_streak,gen,updated_ts) VALUES(?,?,?,?,?)",
                            (nm, pts, int(upd.get("neg_streak") or 0), gen, now_ms))
        for nm, family, params, scope, parent, note in admits:
            clean = {k: v for k, v in (params or {}).items() if not str(k).startswith("_")}
            try:
                con.execute(
                    "INSERT INTO strategies(name,family,params,scope,generation,status,parent,note)"
                    " VALUES(?,?,?,?,?,?,?,?)",
                    (nm, family, json.dumps(clean, sort_keys=True), scope or "all", gen,
                     "candidate", parent, note))
                inserted.append(nm)
            except sqlite3.IntegrityError:
                skipped.append(nm)
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        if own:
            con.close()
    return {"status_changes": len(ops) - len(stale), "inserted": inserted,
            "skipped": skipped, "stale_ops": stale}


def _unique_name(taken, name):
    """A child name not yet used in the pool (crossover pairs can repeat)."""
    if name not in taken:
        taken.add(name)
        return name
    i = 2
    while "%s_%d" % (name, i) in taken:
        i += 1
    name = "%s_%d" % (name, i)
    taken.add(name)
    return name


def _cross_group(strat):
    """Crossover compatibility group: feed families share one group, hybrids group
    by their entry family (a child must keep one valid entry), others by family.

    2026-11-15: 보유 기간도 그룹의 일부다.  같은 패밀리의 스윙 부모와 단타 부모를
    교배하면 자식의 보유 기간이 어느 쪽으로도 정해지지 않아, 단타 상한(12 %)이
    교배 자식으로 우회된다.  보유 기간이 같은 부모끼리만 교배한다.
    """
    fam = strat.get("family")
    if fam in strategies.FEED_FAMILIES:
        grp = "feed"
    elif fam in strategies.CONTEXT_FAMILIES:
        grp = "%s:%s" % (fam, (strat.get("params") or {}).get("entry") or "")
    else:
        grp = fam
    return "%s|%s" % (grp, strategies.horizon_of(fam, strat.get("params")))


# --------------------------------------------------------- child allocation
def _fitness_table(names, rec_stats, all_stats, reg=None):
    """name -> (shrunk_bps, trades, window); 72 h when it has enough trades,
    otherwise the all-time record.  A name with no usable record is absent (it is
    neither elite nor weighted - it only gets exploration slots).

    2026-11-15 (Opus 합의 ①): 적합도는 표본 축소 기대값이고, 최소 거래 수는
    20건이다(5 → 20).  거래 2건 +441 bps 같은 노이즈가 elite 가중치(값 + 30)를
    독식하지 못한다.

    축 2 (2026-11-15): 손절 편중 벌점. 목표보다 넓은 손절로 -90 bps 씩 쌓는
    게놈은 기대값이 우연히 플러스여도 번식 가중치를 받지 않는다 — sl 비중이
    ``SL_SHARE_TARGET`` 을 넘은 만큼 ``SL_SHARE_PENALTY`` 를 뺀다.
    """
    out = {}
    for nm in names:
        r = rec_stats.get(nm) or {}
        a = all_stats.get(nm) or {}
        trades = 0
        if int(r.get("trades") or 0) >= FITNESS_MIN_TRADES:
            val, trades, window = (_shrunk_of(r) or 0.0), int(r.get("trades") or 0), "72h"
        elif int(a.get("trades") or 0) >= FITNESS_MIN_TRADES:
            val, trades, window = (_shrunk_of(a) or 0.0), int(a.get("trades") or 0), "all"
        else:
            continue
        if reg:
            d = reg.get(nm)
            if d and d["n"] >= 10:
                sl_share = d["sl"] / float(d["n"])
                val -= config.SL_SHARE_PENALTY * max(0.0, sl_share - config.SL_SHARE_TARGET)
        out[nm] = (round(val, 3), trades, window)
    return out


def _split_budget(total, weights):
    """Integer split of ``total`` children proportional to ``weights``.

    Largest-remainder rounding, and when the budget allows it every parent keeps
    at least one child (so a low-weight elite is never silently dropped).
    """
    keys = [k for k in weights]
    if not keys or total <= 0:
        return {k: 0 for k in keys}
    s = sum(max(0.0, weights[k]) for k in keys) or float(len(keys))
    raw = {k: total * max(0.0, weights[k]) / s for k in keys}
    out = {k: int(math.floor(raw[k])) for k in keys}
    left = total - sum(out.values())
    for k in sorted(keys, key=lambda x: -(raw[x] - out[x]))[:max(0, left)]:
        out[k] += 1
    if total >= len(keys):
        for k in keys:
            if out[k] == 0:
                donor = max(keys, key=lambda x: out[x])
                if out[donor] > 1:
                    out[donor] -= 1
                    out[k] = 1
    return out


def plan_allocation(parents, fitness, need, elite_share=None, top_fraction=None, priority=()):
    """성적 비례 집중 번식 (fitness-weighted allocation).

    Elite = 72 h 기대값이 플러스이거나, 기록 있는 부모 중 기대값 상위 25 %.
    자식 예산의 ``CHILD_ELITE_SHARE``(67.5 %)를 elite 부모에 (기대값 + 30) 비례로
    나눈 뒤, 나머지를 탐색 몫으로 모든 부모(신규 축·비우량 패밀리 포함)에
    균등하게 돌린다.  Elite 가 없으면 전부 탐색으로, 탐색 부모가 없으면 전부
    elite 로 넘긴다(사이클이 멈추지 않게).
    """
    elite_share = float(config.CHILD_ELITE_SHARE if elite_share is None else elite_share)
    top_fraction = float(config.ELITE_TOP_FRACTION if top_fraction is None else top_fraction)
    fit = {p["name"]: fitness.get(p["name"]) for p in parents}
    scored = [p for p in parents if fit[p["name"]] is not None]
    scored.sort(key=lambda p: -fit[p["name"]][0])
    cut = max(1, int(math.ceil(len(scored) * top_fraction))) if scored else 0
    top = {p["name"] for p in scored[:cut]}
    elite = [p for p in parents if p["name"] in top
             or (fit[p["name"]] is not None and fit[p["name"]][0] > 0)]
    elite_names = {p["name"] for p in elite}
    explore = [p for p in parents if p["name"] not in elite_names]
    # 신규 축·피드 조합 부모(성적 기록이 없어 elite 가 될 수 없는 부모)는 탐색 몫의
    # 앞자리를 먼저 받는다: 자식 예산이 작아도 그 패밀리에 진화 압력이 걸린다.
    pri = set(priority or ())
    if pri:
        explore.sort(key=lambda p: 0 if p["name"] in pri else 1)
    if not elite:
        n_elite = 0
    elif not explore:
        n_elite = need
    else:
        n_elite = min(need, max(0, int(round(need * elite_share))))
    n_explore = max(0, need - n_elite)
    ew = {p["name"]: max(0.1, (fit[p["name"]][0] if fit[p["name"]] else -30.0) + 30.0)
          for p in elite}
    xw = {p["name"]: 1.0 for p in explore}
    n_cx = min(n_explore, max(0, int(round(n_explore * getattr(config, "CROSSOVER_SHARE", 0.35)))))
    return {
        "elite_share": elite_share, "top_fraction": top_fraction,
        "budget": need, "elite_budget": n_elite, "explore_budget": n_explore,
        "cx_budget": n_cx,
        "elite": [(p, _split_budget(n_elite, ew).get(p["name"], 0)) for p in elite],
        "explore": [(p, _split_budget(n_explore, xw).get(p["name"], 0)) for p in explore],
        "elite_names": elite_names,
    }


def lineage_key(name):
    """계보 키 (2026-11-15 Opus 합의 ①-b).

    세대 접미(`_g12`)를 벗긴 다음, 생성 태그(`_burst`)와 교배 접두(`cx_`)를 제거한다.
    그래서 `v133_swing_cvd`, `v133_swing_cvd_burst`, `cx_v133_swing_cvd_x_...` 는
    한 계보로 묶인다 — 실제로 표본축소 상위 15개가 전부 cvd 클론이었다.
    """
    base = (name or "").split("_g")[0]
    if base.endswith("_burst"):
        base = base[:-len("_burst")]
    if base.startswith("cx_"):
        base = base[3:].split("_x_")[0]
    return base


def _apply_lineage_cap(pairs, budget, cap):
    """pairs [(parent, children)] 에서 한 계보의 합이 ``budget·cap`` 를 넘지 않게
    재분배한다.  넘친 몫은 같은 그룹의 다른 계보(먼저 자식을 받고 있는 부모 →
    그다음 아무 부모)에게 하나씩 돌린다.

    계보 수가 적어 상한이 산술적으로 불가능하면(예산 > 계보 수 × 상한) 남은 몫은
    가장 적게 받은 계보부터 고르게 나누고 ``spilled`` 로 보고한다 — 예산을 줄이거나
    한 곳에 몰아주거나 사이클을 멈추지 않는다.
    """
    counts = [[p, int(n)] for p, n in pairs]
    empty = {"limit": None, "capped": False, "lineages": 0, "moved": 0, "spilled": 0}
    if budget <= 0 or cap <= 0 or not counts:
        return [(p, n) for p, n in counts], empty
    limit = max(1, int(math.floor(budget * float(cap))))

    def totals():
        t = defaultdict(int)
        for p, n in counts:
            t[lineage_key(p.get("name"))] += n
        return t

    tot = totals()
    over = {k: v for k, v in tot.items() if v > limit}
    if not over:
        return [(p, n) for p, n in counts], {"limit": limit, "capped": False,
                                             "lineages": len(tot), "moved": 0, "spilled": 0}
    moved = 0
    for lin, t in over.items():
        cut = t - limit
        idxs = [i for i, (p, _n) in enumerate(counts)
                if lineage_key(p.get("name")) == lin and counts[i][1] > 0]
        while cut > 0 and idxs:
            j = max(idxs, key=lambda i: counts[i][1])
            counts[j][1] -= 1
            cut -= 1
            moved += 1
            idxs = [i for i in idxs if counts[i][1] > 0]
    moved_out = moved
    spilled = 0
    while moved > 0:
        t = totals()
        cand = [i for i, (p, _n) in enumerate(counts) if t[lineage_key(p.get("name"))] < limit]
        if cand:
            # 자식을 받고 있는 부모를 먼저, 그 안에서 많이 받은 쪽부터 (비율 유지)
            cand.sort(key=lambda i: (0 if counts[i][1] > 0 else 1, -counts[i][1]))
            i = cand[0]
        else:
            # 상한이 산술적으로 불가능(예산 > 계보 수 × 상한): 한 곳에 몰아주지 않고
            # 계보 총합이 가장 작은 순서로 고르게 나눈다.
            cand = list(range(len(counts))) or None
            if not cand:
                break
            cand.sort(key=lambda i: (t[lineage_key(counts[i][0].get("name"))], counts[i][1]))
            i = cand[0]
            spilled += 1
        counts[i][1] += 1
        moved -= 1
    return [(p, n) for p, n in counts], {"limit": limit, "capped": True,
                                         "lineages": len(tot), "moved": moved_out,
                                         "spilled": spilled}


def _cap_lineage(alloc, budget, cap):
    """plan_allocation 결과(elite+explore)에 계보 상한을 걸고 같은 형태로 돌려준다."""
    merged = [(p, n) for p, n in alloc.get("elite", [])] + \
             [(p, n) for p, n in alloc.get("explore", [])]
    capped, info = _apply_lineage_cap(merged, budget, cap)
    got = {p["name"]: n for p, n in capped}
    alloc["elite"] = [(p, got.get(p["name"], 0)) for p, _n in alloc.get("elite", [])]
    alloc["explore"] = [(p, got.get(p["name"], 0)) for p, _n in alloc.get("explore", [])]
    return alloc, info


def plan_horizon_allocation(parents, fitness, need, elite_share=None, top_fraction=None,
                            priority=()):
    """보유 기간(스윙 또는 단타)으로 나눈 성적 비례 자식 배분 (2026-11-15).

    실측 근거: hold < 30 m 77,480 건 -11.40 bps / 30 m-2 h +71.10 bps /
    2 h-12 h +126.29 bps.  그래서 한 사이클의 자식 예산을 두 그룹으로 나눈다:

      * 단타 그룹(hold < 30 m 또는 단타 패밀리)은 ``SCALP_CHILD_CAP``(12 %)까지만,
      * 스윙·중기 보유 그룹이 나머지(>= ``SWING_CHILD_FLOOR`` = 80 %)를 받는다.
      * 스윙 그룹 안에서는 한 계보가 ``LINEAGE_CHILD_CAP``(15 %)를 넘지 못한다.

    각 그룹 안에서는 기존 ``plan_allocation``(elite 67.5 % + 탐색, 2 부모 교배)을
    그대로 쓴다.  한쪽 그룹이 비면(전멸 또는 신규 시드) 그 그룹 몫은 다른 쪽으로
    넘어가 사이클이 멈추지 않는다.  반환값은 두 배분안의 합쳐진 형태라 호출부
    (``make_child_jobs``, 교배 예산)는 바뀌지 않는다.
    """
    swing, scalp = [], []
    scoped = config.arena_scope_active()
    for p in parents:
        if not config.arena_family_in_scope(p.get("family"), p.get("params")):
            continue                     # ARENA_SCOPE: out-of-scope families breed nothing
        cls = strategies.horizon_of(p.get("family"), p.get("params"))
        (swing if (cls == "swing" or scoped) else scalp).append(p)   # scoped: no scalp group
    cap = float(getattr(config, "SCALP_CHILD_CAP", 0.12))
    floor = float(getattr(config, "SWING_CHILD_FLOOR", 0.80))
    if scoped:
        cap = 0.0                        # ARENA_SCOPE: effective scalp budget is 0
    if not scalp:
        n_scalp, n_swing = 0, need
    elif not swing:
        n_scalp, n_swing = need, 0
        log.warning("no swing parent in the pool; this cycle breeds scalp only")
    else:
        n_scalp = min(int(math.floor(need * cap)), max(0, need - 1))
        n_swing = need - n_scalp
        if not scoped and n_swing < int(math.ceil(need * floor)):        # cap <= 1-floor 이면 자동 충족
            n_swing = min(need, int(math.ceil(need * floor)))
            n_scalp = need - n_swing
    ps = plan_allocation(swing, fitness, n_swing, elite_share, top_fraction, priority)
    pc = plan_allocation(scalp, fitness, n_scalp, elite_share, top_fraction, priority)
    # 2026-11-15 (Opus 합의 ①-b): 같은 계보가 스윙 자식 예산의 LINEAGE_CHILD_CAP(15 %)
    # 를 넘지 못한다.  측정에서 표본축소 상위 15개가 전부 v133_swing_cvd 클론이었다 —
    # 방향 문제이기 전에 다양성 붕괴 문제다.  스윙 그룹에만 건다(단타는 상한 12 %가 있다).
    ps, lin = _cap_lineage(ps, n_swing, LINEAGE_CHILD_CAP)
    out = {k: ps[k] + pc[k] for k in
           ("budget", "elite_budget", "explore_budget", "cx_budget")}
    out["elite"] = ps["elite"] + pc["elite"]
    out["explore"] = ps["explore"] + pc["explore"]
    out["elite_names"] = set(ps["elite_names"]) | set(pc["elite_names"])
    out["elite_share"] = ps["elite_share"]
    out["top_fraction"] = ps["top_fraction"]
    out["horizons"] = {
        "swing": {"parents": len(swing), "children": n_swing,
                  "share": round(n_swing / float(need), 3) if need else 0.0},
        "scalp": {"parents": len(scalp), "children": n_scalp,
                  "share": round(n_scalp / float(need), 3) if need else 0.0},
        "scalp_cap": cap, "swing_floor": floor,
        "lineage_cap": LINEAGE_CHILD_CAP, "lineage": lin,
    }
    return out


def make_child_jobs(plan, fitness, taken, gen, rng, limit=None):
    """배분안 -> 리플레이 job 목록.  Elite 는 국소 격자 버스트 먼저, 그다음
    무작위 변이; 탐색 몫은 부모를 돌아가며 단일 변이(크로스오버는 따로 생성)."""
    jobs = []
    burst_total = 0
    mut_total = 0

    def scope_of(p):
        return (p.get("params") or {}).get("scope", p.get("scope"))

    def add(p, params, op, tag):
        base = p["name"].split("_g")[0]
        nm = _unique_name(taken, "%s%s_g%d" % (base, tag, gen))
        params = strategies.apply_exit_policy(params, p["family"], EXIT_POLICY)
        jobs.append((nm, p["family"], params, scope_of(p), p["name"], op))

    for p, n in plan["elite"]:
        if n <= 0:
            continue
        fam = p["family"]
        n_burst = min(n, int(getattr(config, "ELITE_BURST_PER_PARENT", 24)))
        kids = strategies.grid_burst(p["params"], rng, family=fam, n=n_burst) if n_burst else []
        for k, c in enumerate(kids):
            add(p, c, "burst", "_burst")
            burst_total += 1
        for _k in range(max(0, n - len(kids))):
            add(p, strategies.mutate(p["params"], rng, family=fam), "mutate", "")
            mut_total += 1
    # 탐색: 부모를 돌아가며 한 개씩 (모든 패밀리가 최소 한 번은 자식을 낸다)
    explore = plan["explore"]
    if explore and plan["explore_budget"] > 0:
        left = plan["explore_budget"] - plan["cx_budget"]
        i = 0
        while left > 0 and explore:
            p, _n = explore[i % len(explore)]
            add(p, strategies.mutate(p["params"], rng, family=p["family"]), "mutate", "")
            mut_total += 1
            left -= 1
            i += 1
    # 크로스오버가 예산보다 적게 만들어졌으면 남는 자리를 탐색 변이로 채운다
    if limit is not None and len(jobs) < limit and explore:
        i = 0
        while len(jobs) < limit:
            p, _n = explore[i % len(explore)]
            add(p, strategies.mutate(p["params"], rng, family=p["family"]), "mutate", "")
            mut_total += 1
            i += 1
    if limit is not None:
        jobs = jobs[:limit]
    return jobs, {"burst": burst_total, "mutate": mut_total}


# ----------------------------------------------------------------- evolution

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=config.EVOLVE_HOURS,
                    help="feature history hours for child replay (memory bound)")
    ap.add_argument("--children", type=int, default=config.MAX_CHILDREN_PER_CYCLE,
                    help="max mutations admitted per cycle")
    ap.add_argument("--no-mutate", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="score + report only, no DB strategy changes")
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4)))
    args = ap.parse_args()

    setup_logging()
    config.ensure_dirs()
    ledger.init()
    strategies.load_plugins()
    global EXIT_POLICY
    EXIT_POLICY = load_exit_policy()
    t0 = time.time()
    log.info("evolution run start (workers=%d hours=%d children=%d dry=%s exit_policy=%s)",
             args.workers, args.hours, args.children, args.dry_run,
             bool(EXIT_POLICY))
    con = ledger.connect()
    row = con.execute("SELECT COALESCE(MAX(generation),0) FROM strategies").fetchone()
    gen = int(row[0]) + 1
    con.close()

    global CURRENT_SHRINK, HOLDOUT_START
    # seam SIM_VERSION (WP-A): decisions are scored on corrected-simulator trades only;
    # older trades are reported separately and never pooled into one statistic
    all_stats = strategy_table(sim="cur")
    all_legacy = strategy_table(sim="legacy")
    rec_stats = recent_table(72, sim="cur")
    rec_any = recent_table(72)          # activity only (zero-signal cull)
    # 2026-11-21 (WP-C, D3): empirical-Bayes shrinkage estimated from this pool
    CURRENT_SHRINK = {"k": SHRINK_K, "prior": SHRINK_PRIOR_BPS, "method": "legacy"}
    shrink_info = estimate_shrinkage(list(rec_stats.values()))
    CURRENT_SHRINK = {"k": shrink_info["k"], "prior": shrink_info["prior"],
                      "method": shrink_info["method"]}
    apply_shrinkage([all_stats, rec_stats, all_legacy])
    log.info("shrinkage (%s): K=%.1f prior=%.2f bps from %d strategies (raw K %s, raw prior %s)",
             shrink_info["method"], shrink_info["k"], shrink_info["prior"],
             shrink_info["strategies"], shrink_info.get("k_raw"), shrink_info.get("prior_raw"))
    reg = regime_table(72)
    hist = load_history(args.hours)
    hist_end = max([rows[-1]["ts"] for rows in hist.values() if rows] or [time.time() * 1000])
    feed_hist, feed_info = load_feed_history(args.hours)
    strategies.set_feed_history(feed_hist, v133_bridge.resolve)
    # 2026-11-21 (WP-C, A5/D4/D5): children are scored on the later part of the window
    holdout_start, holdout_info, EXIT_POLICY = plan_holdout(
        hist_end, args.hours, EXIT_POLICY,
        swing_hold_h=median_swing_hold_h(ledger.load_strategies(("active", "candidate"))))
    HOLDOUT_START = holdout_start
    if holdout_info.get("reason"):
        log.warning("exit policy not applied this cycle: %s", holdout_info["reason"])
    log.info("child holdout: last %.1f h of the replay window (parents picked on trades "
             "closed before it)", holdout_info["hours"])
    # parent selection sees only trades closed before the holdout starts
    # (breeding: per strategy the corrected-simulator record when it has enough
    # trades, else the legacy record - one or the other, never pooled)
    sel_stats, sel_all, sel_reg = selection_tables(holdout_start)
    selection_end_ms = LAST_SELECTION["end_ms"]
    pool_before = pool_counts()

    payload = {
        "generation": gen,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "limits": {"max_live_strategies": config.MAX_LIVE_STRATEGIES,
                   "max_children_per_cycle": args.children,
                   "candidate_protect_hours": config.CANDIDATE_PROTECT_HOURS,
                   "candidate_protect_min_trades": config.CANDIDATE_PROTECT_MIN_TRADES,
                   "min_active_strategies": config.MIN_ACTIVE_STRATEGIES,
                   "fitness_min_trades": FITNESS_MIN_TRADES,
                   "fitness_shrink": {"k": CURRENT_SHRINK["k"], "prior_bps": CURRENT_SHRINK["prior"],
                                      "legacy_k": SHRINK_K, "legacy_prior_bps": SHRINK_PRIOR_BPS,
                                      "rule": "min(EB, legacy)"},
                   "promotion": {"fdr_q": float(_c("PROMOTE_FDR_Q", 0.05)),
                                 "fdr_min_tests": int(_c("PROMOTE_FDR_MIN_TESTS", 20)),
                                 "min_tstat_cl": float(_c("PROMOTE_MIN_TSTAT", 2.0)),
                                 "min_span_h": float(_c("PROMOTE_MIN_SPAN_HOURS", 24.0)),
                                 "min_clusters": int(_c("PROMOTE_MIN_CLUSTERS", 8)),
                                 "demote_post_tstat_cl": float(_c("ACTIVE_DEMOTE_POST_TSTAT", 0.0))},
                   "lineage_child_cap": LINEAGE_CHILD_CAP,
                   "evolve_hours": args.hours, "workers": args.workers},
        "shrinkage": shrink_info,
        "selection_end_ms": selection_end_ms,
        "sim": {"version": int(getattr(config, "SIM_VERSION", 2)),
                "decisions": "COALESCE(sim_ver,1) >= SIM_VERSION only",
                "strategies_cur": len(all_stats), "strategies_legacy": len(all_legacy),
                "trades_72h_cur": sum(m["trades"] for m in rec_stats.values()),
                "trades_72h_all": sum(m["trades"] for m in rec_any.values())},
        "holdout": holdout_info,
        "cost_model": {"fee_bps_round_trip": config.FEE_BPS_ROUND_TRIP,
                       "slip_bps_per_side": config.SLIP_BPS_FIXED,
                       "paper_notional_usd": config.PAPER_NOTIONAL_USD},
        "history": {"symbols": len(hist), "rows": sum(len(v) for v in hist.values()),
                    "hours": args.hours, "book": history_book_info(hist)},
        "v133_feed_replay": feed_info,
        "regime": {"before": regime_summary(reg),
                   "thresholds": {"trend_bps": config.REGIME_TREND_BPS,
                                  "vol_x": config.REGIME_VOL_X,
                                  "sl_share_target": config.SL_SHARE_TARGET,
                                  "sl_share_penalty": config.SL_SHARE_PENALTY},
                   "parents": [], "after": None},
        "exit_policy": ({"loaded": bool(EXIT_POLICY),
                         "global": (EXIT_POLICY or {}).get("global"),
                         "families": sorted(((EXIT_POLICY or {}).get("by_family") or {}).keys())}
                        if EXIT_POLICY else {"loaded": False,
                                             "reason": holdout_info.get("reason")}),
        "pool_before": pool_before,
        "dry_run": args.dry_run,
    }

    # ---- 1. score strategies
    def _rank_key(x):
        r = _shrunk_of(x["recent72h"])
        a = _shrunk_of(x["all"])
        return (-(r if r is not None else -999.0), -(a if a is not None else -999.0))

    ranked = [{"name": name, "all": m, "recent72h": rec_stats.get(name, {})}
              for name, m in all_stats.items()]
    # 2026-11-15 (Opus 합의 ①): 순위도 원시 기대값이 아니라 표본 축소값으로 매긴다.
    ranked.sort(key=_rank_key)
    payload["strategies_scored"] = len(ranked)
    payload["leaderboard"] = ranked[:15]
    ranked_legacy = [{"name": name, "all": m, "recent72h": {}} for name, m in all_legacy.items()]
    ranked_legacy.sort(key=_rank_key)
    payload["leaderboard_legacy_sim"] = ranked_legacy[:15]
    # breeding ranks on the pre-holdout record only (A5/D4)
    ranked_sel = [{"name": name, "all": m, "recent72h": sel_stats.get(name, {})}
                  for name, m in sel_all.items()]
    ranked_sel.sort(key=_rank_key)

    # ---- family roll-up (5대 축 포함): how each family class is doing
    all_rows = ledger.load_strategies(("active", "candidate", "retired"))
    fam_map = {s["name"]: s["family"] for s in all_rows}
    pool_rows = [s for s in all_rows if s["status"] in ("active", "candidate")]
    payload["horizon_mix_before"] = horizon_mix(pool_rows, rec_stats)
    log.info("pool horizon mix before: swing %d (%.0f%%) / scalp %d (%.0f%%) "
             "| 72h exp swing %+.2f bps, scalp %+.2f bps",
             payload["horizon_mix_before"]["swing"],
             100.0 * payload["horizon_mix_before"]["swing_share"],
             payload["horizon_mix_before"]["scalp"],
             100.0 * payload["horizon_mix_before"]["scalp_share"],
             payload["horizon_mix_before"]["swing_exp_bps"],
             payload["horizon_mix_before"]["scalp_exp_bps"])
    families = {}
    for name, m in all_stats.items():
        fam = fam_map.get(name, "?")
        d = families.setdefault(fam, {"strategies": 0, "trades": 0, "_sum": 0.0})
        d["strategies"] += 1
        d["trades"] += m["trades"]
        d["_sum"] += m["expectancy_bps"] * m["trades"]
    for _f, d in families.items():
        d["expectancy_bps"] = round(d.pop("_sum") / d["trades"], 3) if d["trades"] else 0.0
    payload["families"] = families          # corrected-simulator trades only
    fam_legacy = {}
    for name, m in all_legacy.items():
        d = fam_legacy.setdefault(fam_map.get(name, "?"), {"strategies": 0, "trades": 0, "_sum": 0.0})
        d["strategies"] += 1
        d["trades"] += m["trades"]
        d["_sum"] += m["expectancy_bps"] * m["trades"]
    for _f, d in fam_legacy.items():
        d["expectancy_bps"] = round(d.pop("_sum") / d["trades"], 3) if d["trades"] else 0.0
    payload["families_legacy_sim"] = fam_legacy

    # ---- 2. meta filter
    try:
        meta = train_meta_filter(write=not args.dry_run)
    except Exception as exc:
        log.exception("meta filter failed")
        meta = {"status": "error", "error": repr(exc)[:400]}
    payload["meta_filter"] = meta

    # ---- 3. retire / demote / cull / promote  (planned now, committed after replay)
    current = ledger.load_strategies(("active", "candidate"))
    status = {s["name"]: s for s in current}
    pool_class = {s["name"]: strategies.horizon_of(s["family"], s.get("params"))
                  for s in current}
    age_cache = {}
    ages = {s["name"]: _age_hours(s["name"], age_cache) for s in current}
    evo_state = load_strategy_state()
    post_stats = post_promotion_stats(evo_state, [s["name"] for s in current
                                                  if s["status"] == "active"])
    apply_shrinkage([post_stats])
    promo_stats, promo_windows = promotion_window_stats(rec_stats, ages)
    payload["promotion_windows"] = promo_windows
    pool_plan = plan_pool_ops(current, rec_stats, ages, pool_class, gen, activity=rec_any,
                              promo_stats=promo_stats, post_stats=post_stats,
                              state=evo_state)
    retired = pool_plan["retired"]
    promoted = pool_plan["promoted"]
    demoted = pool_plan["demoted"]
    protected_cands = pool_plan["protected"]
    ops = list(pool_plan["ops"])
    payload["promotion"] = pool_plan["promotion"]
    for nm, st, note in ops:
        log.info("planned %s -> %s (%s)", nm, st, note)
    log.info("promotion test: %d eligible, %d hypotheses (%d clones), m=%d, BH q=%.2f -> %d "
             "pass, %d promoted; %d demoted",
             pool_plan["promotion"]["eligible"], pool_plan["promotion"]["hypotheses"],
             pool_plan["promotion"]["clones"], pool_plan["promotion"]["m"],
             pool_plan["promotion"]["q"], pool_plan["promotion"]["bh_passed"],
             len(promoted), len(demoted))
    vpool = virtual_pool(current, ops)

    # ---- 3c. pool management: keep the pool dynamic at MAX_LIVE_STRATEGIES
    # (virtual: nothing is written before the replay finished; see commit_cycle)
    live = len(vpool)
    budget = max(0, min(args.children, config.MAX_CHILDREN_PER_CYCLE))
    room_target = min(max(0, config.MAX_RETIRE_PER_CYCLE - len(retired)),
                      max(0, live - config.MIN_ACTIVE_STRATEGIES))
    need = max(0, min(budget, config.MAX_LIVE_STRATEGIES - live + room_target))
    evicted = []
    free_now = max(0, config.MAX_LIVE_STRATEGIES - live)
    if not args.dry_run and need > free_now:
        room = min(need - free_now, room_target,
                   max(1, config.MAX_RETIRE_PER_CYCLE - len(retired)))

        def _evictable(sname):
            age_h = ages.get(sname, _age_hours(sname, age_cache))
            tr = rec_stats.get(sname, {}).get("trades", 0)
            return (age_h >= max(config.CANDIDATE_MIN_AGE_EVICT_H, config.CANDIDATE_PROTECT_HOURS)
                    and (tr >= config.CANDIDATE_PROTECT_MIN_TRADES
                         or age_h >= config.CANDIDATE_MAX_IDLE_HOURS))
        cands = [s for s in vpool if s["status"] == "candidate" and _evictable(s["name"])]
        cands.sort(key=lambda s: (0 if pool_class.get(s["name"]) == "scalp" else 1,
                                  rec_stats.get(s["name"], {}).get("expectancy_bps", -99.0),
                                  rec_stats.get(s["name"], {}).get("trades", 0)))
        for s in cands[:room]:
            evicted.append({"name": s["name"],
                            "recent": rec_stats.get(s["name"], {"expectancy_bps": 0.0, "trades": 0})})
            ops.append((s["name"], "retired", "evicted gen%d: weakest candidate, pool full" % gen))
        if evicted:
            vpool = virtual_pool(current, ops)
            live = len(vpool)
        if room and not evicted:
            log.info("pool full but every candidate is still protected; no room made this cycle")
    payload["evicted"] = evicted
    payload["demoted"] = demoted
    payload["candidate_protection"] = {
        "hours": config.CANDIDATE_PROTECT_HOURS,
        "min_trades": config.CANDIDATE_PROTECT_MIN_TRADES,
        "protected_count": len(protected_cands)}
    payload["promoted"] = promoted
    free_slots = max(0, config.MAX_LIVE_STRATEGIES - live)
    if need > free_slots:
        log.info("pool has only %d free slot(s) for a %d-child cycle; breeding %d",
                 free_slots, need, free_slots)
        need = free_slots
    payload["free_slots"] = free_slots

    # ---- 4. mutate winners, replay children in parallel on all cores
    children = []
    keep = []
    admits = []
    feed_children = []
    feed_children_traded = []
    axis_parents = []
    winners = []
    parent_source = "active"
    crossover_info = {"budget": 0, "groups": 0, "failed": 0, "pairs": [], "partners": [],
                      "replayed": 0, "traded": 0, "spawned": [],
                      "best_replay_bps": None}
    dedup_info = {"dropped": 0}
    child_shrink = None
    if not args.no_mutate and not args.dry_run and free_slots > 0 and need > 0:
        # review minor 1: parent ELIGIBILITY uses the statuses from before this
        # cycle's ops (a promotion decided on the holdout trades must not make a
        # parent); strategies retired/evicted this cycle are excluded.
        pre_status = {s["name"]: s["status"] for s in ledger.load_strategies(("active", "candidate"))}
        current = [dict(s, status=pre_status.get(s["name"], s["status"])) for s in vpool]
        status_v = {s["name"]: s for s in current}
        pool_names = {s["name"] for s in current if s["status"] == "active"}
        seen_family = defaultdict(int)
        scalp_winners = 0
        for item in ranked_sel:
            nm = item["name"]
            if nm not in pool_names:
                continue
            fam = status_v[nm]["family"]
            if seen_family[fam] >= 2:
                continue
            if item["recent72h"].get("trades", 0) < FITNESS_MIN_TRADES \
                    and item["all"].get("trades", 0) < FITNESS_MIN_TRADES:
                continue
            # 단타 부모는 사이클당 1개까지만 (2026-11-15: 번식 압력을 스윙으로 옮긴다)
            if pool_class.get(nm) == "scalp":
                if scalp_winners >= 1:
                    continue
                scalp_winners += 1
            winners.append(nm)
            seen_family[fam] += 1
            if len(winners) >= 10:
                break
        rng = random.Random(int(time.time()) // 60)
        # D8: every name ever stored (also retired) is taken
        taken = all_strategy_names()
        parent_rows = {s["name"]: s for s in current}
        reseed_jobs = []
        # A6/D7: no ACTIVE parent -> best unprotected candidates, else default seeds.
        # Checked before the exploration side doors below, so a pool of a few
        # thin side-door candidates (e.g. 17 pair_arb) cannot suppress the restart.
        if len(pool_names) < int(config.MIN_ACTIVE_STRATEGIES) and len(winners) < 10:
            fb, parent_source = fallback_parents(current, sel_stats, ages, taken, gen, rng,
                                                 limit=10 - len(winners))
            fb = [s for s in fb if s["name"] not in winners]
            for s in fb:
                parent_rows[s["name"]] = s
                winners.append(s["name"])
            if parent_source == "reseed":
                for s in fb:
                    p = dict(s["params"])
                    p = strategies.apply_exit_policy(p, s["family"], EXIT_POLICY)
                    # a seed genome identical to a stored (e.g. retired) one is dropped
                    # by the signature dedup below: it was already judged; its
                    # mutations are new genomes and are replayed
                    reseed_jobs.append((s["name"], s["family"], p,
                                        p.get("scope", s.get("scope", "all")),
                                        "seed:%s" % s.get("parent"), "reseed"))
            log.warning("%d active parent(s) < MIN_ACTIVE_STRATEGIES %d: adding %d %s parent(s)",
                        len(pool_names), config.MIN_ACTIVE_STRATEGIES, len(fb), parent_source)
            if not fb and pool_names:
                parent_source = "active"
        # Combination evolution: the best protected-expired feed candidate
        # (>= 24 h, >= 20 trades) joins the parents as one extra slot.  Its children
        # still have to clear the holdout floor below.
        feed_parent = None
        for s in current:
            if s["status"] != "candidate" or not strategies.feed_aware(s["family"]):
                continue
            if s["name"] in winners:
                continue
            m = sel_stats.get(s["name"], {})
            if m.get("trades", 0) < config.CANDIDATE_PROTECT_MIN_TRADES:
                continue
            if ages.get(s["name"], 0.0) < config.CANDIDATE_PROTECT_HOURS:
                continue
            if feed_parent is None or m.get("expectancy_bps", -99.0) > feed_parent[1]:
                feed_parent = (s["name"], m.get("expectancy_bps", -99.0))
        if feed_parent:
            winners.append(feed_parent[0])
            log.info("feed candidate %s joins as combination parent (pre-holdout exp %.2f bps)",
                     feed_parent[0], feed_parent[1])

        # --- 신규 5대 축 부모 (exploration side door; children face the same holdout)
        axes = [f for f in strategies.NEW_AXIS_FAMILIES]
        have_fam = {}
        for nm in winners:
            f = status_v[nm]["family"] if nm in status_v else None
            if f:
                have_fam[f] = have_fam.get(f, 0) + 1
        for fam in axes:
            if fam in have_fam:
                continue
            best = None
            for s in current:
                if s["family"] != fam:
                    continue
                m = sel_stats.get(s["name"], {})
                # review minor 8: no 2-trade parents - CHILD_MIN_TRADES of evidence
                if m.get("trades", 0) < config.CHILD_MIN_TRADES:
                    continue
                if best is None or m.get("expectancy_bps", -99.0) > best[1]:
                    best = (s["name"], m.get("expectancy_bps", -99.0))
            if best:
                winners.append(best[0])
                have_fam[fam] = 1
                axis_parents.append({"family": fam, "name": best[0],
                                     "exp_bps": best[1]})
                log.info("axis parent %s (%s) joins for evolutionary pressure", best[0], fam)
        # gated modes (축 2) are one v133_ext_src family, so pick the best gated one
        if not any((status_v.get(nm, {}).get("params") or {}).get("mode") in ("sequence", "veto")
                   for nm in winners):
            best = None
            for s in current:
                if s["family"] not in strategies.FEED_FAMILIES:
                    continue
                if (s["params"] or {}).get("mode") not in ("sequence", "veto"):
                    continue
                m = sel_stats.get(s["name"], {})
                if m.get("trades", 0) < config.CHILD_MIN_TRADES:
                    continue
                if best is None or m.get("expectancy_bps", -99.0) > best[1]:
                    best = (s["name"], m.get("expectancy_bps", -99.0))
            if best:
                winners.append(best[0])
                axis_parents.append({"family": "gated_mode", "name": best[0],
                                     "exp_bps": best[1]})
                log.info("axis parent %s (sequence/veto) joins for evolutionary pressure",
                         best[0])
        # 축 2: 레짐 x 방향 셀마다 대표 부모가 번식에 참여한다 (하락장 숏 독점 방지)
        try:
            bp = bucket_parents(sel_reg, status_v, sel_stats, limit=8)
        except Exception as exc:
            log.warning("regime bucket parents failed: %r", exc)
            bp = []
        bp = [x for x in bp if (sel_stats.get(x["name"]) or {}).get("trades", 0)
              >= config.CHILD_MIN_TRADES]
        for item in bp:
            if item["name"] in winners:
                continue
            winners.append(item["name"])
        payload["regime"]["parents"] = bp
        if bp:
            log.info("regime parents: %s", ", ".join("%s(%s %+.1f bps)"
                     % (x["name"], x["bucket"], x["exp_bps"]) for x in bp[:6]))
        payload["axis_parents"] = axis_parents
        payload["parent_source"] = parent_source
        jobs = []
        if winners:
            parents = [parent_rows[w] for w in winners if w in parent_rows
                       and config.arena_family_in_scope(parent_rows[w]["family"],
                                                        parent_rows[w].get("params"))]
            # ---- 3d. 성적 비례 집중 번식: 자식 예산을 elite / 탐색으로 나눈다
            fitness = _fitness_table([p["name"] for p in parents], sel_stats, sel_all, sel_reg)
            priority = [a["name"] for a in axis_parents]
            if feed_parent:
                priority.append(feed_parent[0])
            plan = plan_horizon_allocation(parents, fitness, need, priority=priority)
            allocation = {
                "budget": plan["budget"], "elite_budget": plan["elite_budget"],
                "explore_budget": plan["explore_budget"], "cx_budget": plan["cx_budget"],
                "cx_share_of_budget": (round(plan["cx_budget"] / float(plan["budget"]), 3)
                                       if plan["budget"] else 0.0),
                "elite_share": plan["elite_share"], "top_fraction": plan["top_fraction"],
                "horizons": plan["horizons"],
                "elite": [{"name": p["name"], "family": p["family"], "children": n,
                           "exp_bps": (fitness.get(p["name"]) or (None, 0, ""))[0],
                           "window": (fitness.get(p["name"]) or (None, 0, ""))[2]}
                          for p, n in plan["elite"]],
                "explore": [{"name": p["name"], "family": p["family"], "children": n,
                             "exp_bps": (fitness.get(p["name"]) or (None, 0, ""))[0]}
                            for p, n in plan["explore"]],
            }
            payload["allocation"] = allocation
            log.info("child budget %d -> elite %d (%s parents) / explore %d (%s parents), "
                     "crossover %d; horizon swing %d (%.0f%%) / scalp %d (%.0f%%)",
                     plan["budget"], plan["elite_budget"], len(plan["elite"]),
                     plan["explore_budget"], len(plan["explore"]), plan["cx_budget"],
                     plan["horizons"]["swing"]["children"],
                     100.0 * plan["horizons"]["swing"]["share"],
                     plan["horizons"]["scalp"]["children"],
                     100.0 * plan["horizons"]["scalp"]["share"])
            # ---- 4a. 2-parent crossover (same family / horizon group only)
            cx_budget = plan["cx_budget"]
            crossover_info.update({"budget": cx_budget, "groups": 0, "failed": 0, "pairs": []})
            cx_parents = list(parents)
            have = defaultdict(int)
            for s in parents:
                have[_cross_group(s)] += 1
            for fam_key, n_active in have.items():
                if n_active >= 2:
                    continue
                best = None
                for s in current:
                    if s["status"] != "candidate" or _cross_group(s) != fam_key:
                        continue
                    if s["name"] in winners:
                        continue
                    m = sel_stats.get(s["name"], {})
                    if m.get("trades", 0) < config.CANDIDATE_PROTECT_MIN_TRADES:
                        continue
                    if ages.get(s["name"], 0.0) < config.CANDIDATE_PROTECT_HOURS:
                        continue
                    if best is None or m.get("expectancy_bps", -99.0) > best[1]:
                        best = (s, m.get("expectancy_bps", -99.0))
                if best:
                    cx_parents.append(best[0])
                    crossover_info.setdefault("partners", []).append(
                        {"name": best[0]["name"], "family": best[0]["family"],
                         "exp_bps": best[1]})
                    log.info("crossover partner %s joins for family %s (pre-holdout exp %.2f bps)",
                             best[0]["name"], best[0]["family"], best[1])
            groups = defaultdict(list)
            for rank_i, s in enumerate(cx_parents):
                groups[_cross_group(s)].append((rank_i, s))
            pairable = {g: v for g, v in groups.items() if len(v) >= 2}
            crossover_info["groups"] = len(pairable)
            tries, max_tries = 0, max(0, cx_budget) * 6
            gkeys = sorted(pairable, key=lambda g: pairable[g][0][0])
            used_pairs = defaultdict(set)
            gi = 0
            while parents and len(jobs) < cx_budget and pairable and tries < max_tries:
                tries += 1
                group = gkeys[gi % len(gkeys)]
                gi += 1
                pool = [s for _i, s in pairable[group]]
                fresh = [(x, y) for xi, x in enumerate(pool) for y in pool[xi + 1:]
                         if (x["name"], y["name"]) not in used_pairs[group]]
                a, b = rng.choice(fresh) if fresh else tuple(rng.sample(pool, 2))
                used_pairs[group].add((a["name"], b["name"]))
                child_params = strategies.crossover(a["params"], b["params"], rng,
                                                    family=a["family"])
                if child_params is None:            # incompatible pair, try another
                    crossover_info["failed"] += 1
                    continue
                base = "%s_x_%s" % (a["name"].split("_g")[0][:16],
                                    b["name"].split("_g")[0][:16])
                child_name = _unique_name(taken, "cx_%s_g%d" % (base, gen))
                crossover_info["pairs"].append({"name": child_name, "a": a["name"],
                                                "b": b["name"], "family": a["family"],
                                                "sources": child_params.get("sources"),
                                                "mode": child_params.get("mode")})
                child_params = strategies.apply_exit_policy(child_params, a["family"], EXIT_POLICY)
                jobs.append((child_name, a["family"], child_params,
                             child_params.get("scope", a["params"].get("scope", a["scope"])),
                             "%s x %s" % (a["name"], b["name"]), "crossover"))
            if cx_budget and not pairable and parents:
                log.info("crossover skipped: no family has 2 parents among %d winners" % len(parents))
            # ---- 4b. 성적 비례 자식 생성: elite 는 국소 격자 버스트 + 변이
            slots = max(0, need - len(jobs))
            if parents and slots > 0:
                extra, _kinds = make_child_jobs(plan, fitness, taken, gen, rng, limit=slots)
                jobs.extend(extra)
                allocation["burst"] = len([1 for j in jobs if j[5] == "burst"])
                allocation["mutate"] = len([1 for j in jobs if j[5] == "mutate"])
        jobs = reseed_jobs + jobs
        if config.arena_scope_active():       # ARENA_SCOPE: final guard, no out-of-scope child
            jobs = [j for j in jobs if config.arena_family_in_scope(j[1], j[2])]
        # D13: a child identical to a stored genome (any status) or to an earlier job
        # is the same strategy; replaying it again only inflates the hypothesis count
        known_sigs = {param_signature(s["family"], s.get("params"), s.get("scope"))
                      for s in all_rows}
        jobs, n_dup = dedup_child_jobs(jobs, known_sigs)
        dedup_info = {"dropped": n_dup}
        if n_dup:
            log.info("child dedup: %d duplicate genome(s) dropped before replay", n_dup)
        if jobs:
            log.info("replaying %d candidate children over %.0f h history on %d workers "
                     "(scored on the last %.1f h)", len(jobs), args.hours, args.workers,
                     holdout_info["hours"])
            t_replay = time.time()
            try:
                mp_ctx = multiprocessing.get_context("fork")   # COW-share the history
            except ValueError:
                mp_ctx = multiprocessing.get_context()
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                     initargs=(hist, feed_hist, holdout_start),
                                     mp_context=mp_ctx) as ex:
                futures = [ex.submit(backtest_child, j[:4]) for j in jobs]
                results = {}
                for fut in futures:
                    try:
                        nm, m, err = fut.result()
                        results[nm] = (m, err)
                    except Exception as exc:
                        log.warning("child future failed: %r", exc)
            payload["replay_seconds"] = round(time.time() - t_replay, 1)
            for child_name, family, child_params, scope, parent, op in jobs:
                m, err = results.get(child_name, (None, "missing"))
                children.append({"name": child_name, "family": family, "parent": parent,
                                 "op": op, "params": child_params, "backtest": m, "error": err})
            # D4: winner's curse — rank on holdout expectancy shrunk toward the
            # children's own pool (EB), never looser than the legacy shrinkage
            child_shrink = estimate_shrinkage([c["backtest"] for c in children if c["backtest"]])
            for c in children:
                b = c["backtest"]
                if not b or not b.get("trades"):
                    continue
                n_c, mu = int(b["trades"]), float(b["expectancy_bps"])
                b["shrunk_bps"] = round(min(
                    _shrink_raw(n_c, mu, child_shrink["k"], child_shrink["prior"]),
                    _shrink_raw(n_c, mu, SHRINK_K, SHRINK_PRIOR_BPS)), 3)

            def _child_key(c):
                b = c["backtest"] or {}
                s = b.get("shrunk_bps")
                return (-(s if s is not None else -1e9), -(b.get("expectancy_bps", -99.0)))
            children.sort(key=_child_key)
            feed_children = [c for c in children if strategies.feed_aware(c["family"])]
            feed_children_traded = [c for c in feed_children
                                    if (c["backtest"] or {}).get("trades", 0) > 0]
            if feed_children:
                log.info("feed children: %d replayed, %d produced trades from the V133 "
                         "history (%.1f h coverage)", len(feed_children),
                         len(feed_children_traded), (feed_info or {}).get("span_hours", 0.0))
            # admission: holdout trades >= CHILD_MIN_TRADES and holdout expectancy above
            # the floor, best shrunk first, inside the per-cycle cap
            admit_cap = min(need, free_slots, config.CHILD_ADMIT_MAX_PER_CYCLE)
            keep = [c for c in children if c["backtest"]
                    and c["backtest"]["trades"] >= child_min_trades(c["params"],
                                                                    holdout_info["hours"])
                    and c["backtest"]["expectancy_bps"] > config.CHILD_MIN_EXPECTANCY_BPS
                    ][:admit_cap]
            cx_kids = [c for c in children if c.get("op") == "crossover"]
            crossover_info["replayed"] = len(cx_kids)
            crossover_info["traded"] = sum(1 for c in cx_kids
                                           if (c["backtest"] or {}).get("trades", 0) > 0)
            crossover_info["spawned"] = [c["name"] for c in keep if c.get("op") == "crossover"]
            crossover_info["best_replay_bps"] = max(
                [(c["backtest"] or {}).get("expectancy_bps", -99.0) for c in cx_kids] or [-99.0])
            if cx_kids:
                log.info("crossover children: %d replayed (%d traded), %d admitted, "
                         "best holdout %.2f bps", len(cx_kids), crossover_info["traded"],
                         len(crossover_info["spawned"]), crossover_info["best_replay_bps"])
            for c in keep:
                parent_scope = c["params"].get("scope", "all")
                op = c.get("op", "mutate")
                note = ("%s gen%d holdout exp %.2f bps (shrunk %.2f, %d trades, %.1f h)" % (
                    {"crossover": "crossover", "reseed": "reseed"}.get(op, "mutated"), gen,
                    c["backtest"]["expectancy_bps"], c["backtest"].get("shrunk_bps") or 0.0,
                    c["backtest"]["trades"], holdout_info["hours"]))
                admits.append((c["name"], c["family"], c["params"], parent_scope,
                               c["parent"], note))
        payload["mutation"] = {"winners": winners, "candidates": children[:12],
                               "replayed": [c["name"] for c in children],
                               "admit_cap": min(need, free_slots, config.CHILD_ADMIT_MAX_PER_CYCLE),
                               "replay_floor_bps": config.CHILD_MIN_EXPECTANCY_BPS,
                               "scored_window": "holdout",
                               "child_shrinkage": child_shrink,
                               "dedup": dedup_info,
                               "parent_source": parent_source,
                               "feed_children": len(feed_children),
                               "feed_children_traded": len(feed_children_traded),
                               "crossover": crossover_info,
                               "axis_parents": axis_parents,
                               "spawned": [c["name"] for c in keep]}
    else:
        payload["mutation"] = {"winners": [], "candidates": [], "replayed": [], "spawned": [],
                               "feed_children": 0, "feed_children_traded": 0,
                               "crossover": crossover_info, "axis_parents": axis_parents,
                               "skipped": "pool full" if free_slots <= 0 else "mutations disabled"}

    # ---- 4c. ONE transaction: status changes + child inserts (D14 / D8)
    if not args.dry_run:
        res = commit_cycle(ops, admits, gen, state_updates=pool_plan.get("state"))
        if res.get("stale_ops"):
            log.warning("%d planned status change(s) skipped: strategy left the pool during "
                        "the replay (%s)", len(res["stale_ops"]), ", ".join(res["stale_ops"][:10]))
        payload["commit"] = {"status_changes": res["status_changes"],
                             "stale_ops": res.get("stale_ops", []),
                             "inserted": len(res["inserted"]),
                             "skipped_existing_names": res["skipped"]}
        inserted = set(res["inserted"])
        keep = [c for c in keep if c["name"] in inserted]
        payload["mutation"]["spawned"] = [c["name"] for c in keep]
        if (payload["mutation"].get("crossover") or {}).get("spawned"):
            payload["mutation"]["crossover"]["spawned"] = [
                n for n in payload["mutation"]["crossover"]["spawned"] if n in inserted]
        for nm, st, note in ops:
            log.info("%s -> %s: %s", nm, st, note)
        for c in keep:
            log.info("spawned %s from %s (%s, holdout exp %.2f bps, %d trades)",
                     c["name"], c["parent"], c.get("op"), c["backtest"]["expectancy_bps"],
                     c["backtest"]["trades"])
        if res["skipped"]:
            log.warning("child name(s) already stored, not overwritten: %s",
                        ", ".join(res["skipped"][:10]))

    # ---- 5. champions (display only)
    live_now = {s["name"] for s in (ledger.load_strategies(("active", "candidate"))
                                    if not args.dry_run else vpool)}
    champ_names, champ_info = select_champions(all_stats, live_now)
    champions = []
    for name in champ_names:
        m = all_stats[name]
        champions.append({"name": name, **{k: m[k] for k in
                          ("trades", "days", "expectancy_bps", "sharpe",
                           "profit_factor", "max_dd_bps", "tstat", "win_rate")},
                          "span_days": m.get("span_days"), "t_cl": m.get("t_cl"),
                          "clusters": m.get("clusters"), "p_cl": m.get("p_cl")})
    champions.sort(key=lambda c: -c["t_cl"])
    payload["champions"] = champions
    payload["champion_test"] = champ_info
    payload["pool_after"] = pool_counts()
    try:
        live_after = {s["name"] for s in ledger.load_strategies(("active", "candidate"))}
        payload["regime"]["after"] = regime_summary(reg, live_after)
    except Exception as exc:
        log.warning("regime after-summary failed: %r", exc)
    payload["horizon_mix_after"] = horizon_mix(
        ledger.load_strategies(("active", "candidate")), rec_stats)
    log.info("pool horizon mix after: swing %d (%.0f%%) / scalp %d (%.0f%%)",
             payload["horizon_mix_after"]["swing"],
             100.0 * payload["horizon_mix_after"]["swing_share"],
             payload["horizon_mix_after"]["scalp"],
             100.0 * payload["horizon_mix_after"]["scalp_share"])
    if not args.dry_run:
        con = ledger.connect()
        now = datetime.now(timezone.utc).isoformat()
        con.execute("DELETE FROM champions")
        for c in champions:
            # stored columns keep their old meaning: days = calendar dates, tstat =
            # per-trade t (span_days / t_cl are in the report payload)
            con.execute("""INSERT INTO champions(strategy,since,expectancy_bps,sharpe,profit_factor,
                                                 trades,days,tstat,updated_at,span_days,t_cl)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (c["name"], now, c["expectancy_bps"], c["sharpe"], c["profit_factor"],
                         c["trades"], c["days"], c["tstat"], now, c.get("span_days"),
                         c.get("t_cl")))
        con.execute("DELETE FROM strategy_scores")
        status_now = {s["name"]: s["status"] for s in ledger.load_strategies(
            ("active", "candidate", "retired"))}
        # one record per strategy: corrected-simulator trades when it has any, else legacy
        for name, m in prefer_sim(all_stats, all_legacy, 1).items():
            con.execute("""INSERT INTO strategy_scores(strategy,ts,trades,expectancy_bps,win_rate,
                              sharpe,profit_factor,max_dd_bps,tstat,days,status,sim_ver)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (name, int(time.time() * 1000), m["trades"], m["expectancy_bps"],
                         m["win_rate"], m["sharpe"], m["profit_factor"], m["max_dd_bps"],
                         m["tstat"], m["days"], status_now.get(name, "?"), sim_ver_of(m)))
        con.commit()
        con.close()

    payload["retired"] = retired
    payload["duration_s"] = round(time.time() - t0, 1)
    payload["ok"] = True
    if not args.dry_run:
        try:
            con = ledger.connect()
            con.execute("INSERT INTO evolution_runs(ts,generation,duration_s,ok,payload,report_md,error)"
                        " VALUES(?,?,?,?,?,?,?)",
                        (int(time.time() * 1000), gen, payload["duration_s"], 1,
                         json.dumps(payload, default=float), json.dumps(payload, default=float)[:200000], None))
            con.commit()
            con.close()
        except Exception as exc:
            log.warning("evolution_runs insert failed: %r", exc)
    write_report(payload)
    log.info("evolution done in %.1fs: %d scored, %d retired, %d promoted, %d spawned, %d champions",
             payload["duration_s"], len(ranked), len(retired), len(promoted), len(keep),
             len(champions))
    ledger.log_event("evolve", "gen%d done in %.0fs: %d scored, %d retired, %d promoted, "
                     "%d spawned, %d champions, meta=%s"
                     % (gen, payload["duration_s"], len(ranked), len(retired), len(promoted),
                        len(keep), len(champions), meta.get("status")))
    return payload


def _feed_line(info):
    """One report line about the V133 feed replay coverage."""
    if not info or not info.get("exists"):
        return "이력 없음 — 피드 조합 자식은 재생 채점 불가(채택 안 됨)"
    return "%d사이클 · %d샘플 · %.1f시간 · %d종목%s" % (
        info.get("cycles", 0), info.get("samples", 0), info.get("span_hours", 0.0),
        info.get("symbols", 0),
        " (6시간 미만: 커버 구간만 재생)" if info.get("short_history") else "")


def write_report(p):
    write_json_atomic(REPORT_JSON, p)
    ts = datetime.now(timezone.utc).astimezone()
    lines = ["# V133 Evo — 진화 리포트 (gen %d)" % p["generation"], "",
             "- 실행 시각: %s" % ts.strftime("%Y-%m-%d %H:%M:%S %Z"),
             "- 모드: %s" % ("dry-run — 채점/리포트만, DB 전략·퇴출/승격 변경 없음"
                             if p.get("dry_run") else "정규 진화 (전략 풀 변경 적용)"),
             "- 소요: %s초 / 평가 전략 %d개" % (p.get("duration_s"), p.get("strategies_scored", 0)),
             "- 비용 모델: 왕복 수수료 %.2f bps + 슬리피지 %.1f bps/체결" %
             (p["cost_model"]["fee_bps_round_trip"], p["cost_model"]["slip_bps_per_side"]),
             "- 특징 이력: %d종목 %d행 (%.0f시간)" %
             (p["history"]["symbols"], p["history"]["rows"], p["history"]["hours"]),
             "- 전략 풀: live %s / 상한 %s (활성 %s, 후보 %s)" %
             ((p.get("pool_after") or {}).get("live"), p["limits"]["max_live_strategies"],
              (p.get("pool_after") or {}).get("active"), (p.get("pool_after") or {}).get("candidate")),
             "- V133 피드 리플레이: %s" % _feed_line(p.get("v133_feed_replay") or {}),
             "- 실계좌 실행: 꺼짐 (paper only)",
             "- 신규 후보 보호: %d시간·%d거래 전까지 성과(t≤-2) 퇴출 제외 (보호 중 %d개)" %
             (p["limits"].get("candidate_protect_hours", config.CANDIDATE_PROTECT_HOURS),
              p["limits"].get("candidate_protect_min_trades", config.CANDIDATE_PROTECT_MIN_TRADES),
              (p.get("candidate_protection") or {}).get("protected_count", 0)), ""]
    m = p.get("meta_filter", {})
    lines += ["## 메타 필터 (LightGBM, 2시간 블록 워크포워드 · 그림자)", ""]
    if m.get("status") == "trained":
        lines.append("- 워크포워드: %.0f시간 블록 %s개 / 엠바고 %.0f시간 / 제외 특징: %s" %
                     (float(m.get("block_hours") or META_FOLD_BLOCK_HOURS), m.get("blocks"),
                      float(m.get("embargo_hours") or META_EMBARGO_HOURS),
                      ", ".join(m.get("excluded_features") or []) or "-"))
        if m.get("mean_fold_auc") is None:
            lines += ["- 학습 표본 %d건 / %d일 — 워크포워드 폴드 없음 (2시간 블록이 쌓이면 AUC 산출)" %
                      (m["rows"], m["days"])]
        else:
            lines += ["- 학습 표본 %d건 / %d일, 폴드 평균 AUC: %.3f" %
                      (m["rows"], m["days"], m["mean_fold_auc"]),
                      "- OOS 원시 기대값: %s bps → 필터 통과 시: %s bps (통과율 %s)" %
                      (m.get("pooled_oos_raw_expectancy_bps"),
                       m.get("pooled_oos_filtered_expectancy_bps"),
                       m.get("pooled_oos_filtered_share"))]
        for f in m.get("folds", [])[-5:]:
            lines.append("  - %s: AUC %s, 원시 %s bps → 필터 %s bps" %
                         (f.get("test_block") or f.get("test_day"), f["auc"],
                          f["raw_expectancy_bps"], f["filtered_expectancy_bps"]))
        if m.get("top_features"):
            lines.append("- 주요 특징: " + ", ".join("%s(%.0f)" % (x["feature"], x["gain"])
                                                   for x in m["top_features"][:6]))
    else:
        lines.append("- 상태: %s (필요 표본 %s건)" % (m.get("status"), m.get("need", "-")))
    lines += ["", "## 전략 순위 (축소 기대값 순, 수수료 차감 후)", "",
              "| # | 전략 | 최근72h 거래 | 최근 기대(bps) | 축소(bps) | 전체 거래 | 전체 기대(bps) | 승률 | PF | MDD | t |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(p.get("leaderboard", [])[:15], 1):
        a, rc = r["all"], r["recent72h"]
        shr = rc.get("shrunk_bps")
        lines.append("| %d | %s | %d | %.2f | %s | %d | %.2f | %.1f%% | %.2f | %.0f | %.2f |" % (
            i, r["name"], rc.get("trades", 0), rc.get("expectancy_bps", 0.0),
            ("%.2f" % shr) if shr is not None else "-",
            a["trades"], a["expectancy_bps"], a["win_rate"] * 100, a["profit_factor"],
            a["max_dd_bps"], a["tstat"]))
    lines += ["", "## 패밀리별 성적 (수수료 차감 후, 신규 축 포함)", "",
              "| 패밀리 | 전략 | 거래 | 기대(bps) |", "|---|---|---|---|"]
    for fam, d in sorted((p.get("families") or {}).items(), key=lambda kv: -kv[1]["trades"])[:20]:
        lines.append("| %s | %d | %d | %.2f |" % (fam, d["strategies"], d["trades"],
                                              d.get("expectancy_bps", 0.0)))
    if p.get("champions"):
        lines += ["", "## 챔피언 후보 (여러 날 순양수, 실계좌 아님)", ""]
        for c in p["champions"]:
            lines.append("- **%s**: %d거래/경과 %.1f일(달력 %d일), 기대 %.2f bps, t=%.2f "
                         "(군집 t=%.2f, 군집 %s개), PF %.2f, MDD %.0f bps" %
                         (c["name"], c["trades"], float(c.get("span_days") or 0.0), c["days"],
                          c["expectancy_bps"], c["tstat"], float(c.get("t_cl") or 0.0),
                          c.get("clusters"), c["profit_factor"], c["max_dd_bps"]))
    pr = p.get("promotion") or {}
    sh = p.get("shrinkage") or {}
    ho = p.get("holdout") or {}
    lines += ["", "## 승격 검정 · 축소 · 홀드아웃 (2026-11-21)", "",
              "- 승격 검정: 대상 %s개 → 가설 %s개(클론 %s개 합침), m=%s, BH q=%s → 통과 %s, 승격 %s"
              " / 강등 %s개" % (pr.get("eligible"), pr.get("hypotheses"), pr.get("clones"),
                              pr.get("m"), pr.get("q"), pr.get("bh_passed"), pr.get("promoted"),
                              len(p.get("demoted") or [])),
              "- 축소(%s): K=%s, prior=%s bps (추정 K %s, 추정 prior %s, 전략 %s개; legacy K=30/-11 과의 min)"
              % (sh.get("method"), sh.get("k"), sh.get("prior"), sh.get("k_raw"),
                 sh.get("prior_raw"), sh.get("strategies")),
              "- 자식 홀드아웃: 마지막 %s시간(진입 기준), 청산 정책 %s%s" %
              (ho.get("hours"), "적용" if ho.get("policy_applied") else "미적용",
               (" — " + ho["reason"]) if ho.get("reason") else "")]
    if p.get("retired"):
        lines += ["", "## 퇴출", ""]
        for r in p["retired"]:
            lines.append("- %s (72h 기대 %.2f bps, %d거래)" %
                         (r["name"], r["recent"]["expectancy_bps"], r["recent"]["trades"]))
    if p.get("evicted"):
        lines += ["", "## 풀 정리 (후보 중 최하위 퇴출)", ""]
        for r in p["evicted"]:
            lines.append("- %s (72h 기대 %.2f bps)" %
                         (r["name"], r["recent"]["expectancy_bps"]))
    if p.get("promoted"):
        lines += ["", "## 후보→활성 승격", ""]
        for r in p["promoted"]:
            lines.append("- %s (72h 기대 %.2f bps, %d거래)" %
                         (r["name"], r["recent"]["expectancy_bps"], r["recent"]["trades"]))
    if p.get("allocation"):
        al = p["allocation"]
        elite = al.get("elite") or []
        lines += ["", "## 자식 예산 배분 (성적 비례 집중 번식)", "",
                  "- 예산 %s개 = elite %s개(%.0f%%) + 탐색 %s개" %
                  (al.get("budget"), al.get("elite_budget"),
                   100.0 * float(al.get("elite_share") or 0.0), al.get("explore_budget")),
                  "- elite 부모 %s개 (축소 기대값 플러스 또는 상위 %.0f%%): %s" %
                  (len(elite), 100.0 * float(al.get("top_fraction") or 0.0),
                   " · ".join("%s[%s] %s개" % (e["name"], e.get("exp_bps"), e["children"])
                             for e in elite[:8]) or "(없음)"),
                  "- 탐색 부모 %s개 (신규 축·다른 패밀리 포함): %s" %
                  (len(al.get("explore") or []),
                   " · ".join("%s %s개" % (e["name"], e["children"])
                             for e in (al.get("explore") or [])[:8]) or "(없음)"),
                  "- 생성 내역: 국소 격자 버스트 %s개 / 무작위 변이 %s개 / 교배 %s개" %
                  (al.get("burst", 0), al.get("mutate", 0), al.get("cx_budget", 0)),
                  "- 교배 실효 비중: 전체 자식 예산의 %.1f%% (CROSSOVER_SHARE %.0f%% 는 탐색 몫 "
                  "기준이다 — README 의 '35 %%' 는 이 값으로 고쳐야 한다)" %
                  (100.0 * float(al.get("cx_share_of_budget") or 0.0),
                   100.0 * float(getattr(config, "CROSSOVER_SHARE", 0.35)))]
        hz = al.get("horizons") or {}
        if hz:
            lines.append("- 보유 기간 배분: 스윙·중기 **%s개 (%.0f%%)** / 단타 %s개 (%.0f%%) "
                         "— 단타 상한 %.0f%%, 스윙 하한 %.0f%%" %
                         (hz["swing"]["children"], 100.0 * hz["swing"]["share"],
                          hz["scalp"]["children"], 100.0 * hz["scalp"]["share"],
                          100.0 * hz.get("scalp_cap", 0.0), 100.0 * hz.get("swing_floor", 0.0)))
            lin = hz.get("lineage") or {}
            if lin.get("limit"):
                lines.append("- 계보 상한: 스윙 예산의 %.0f%% (계보당 최대 %s개) — 계보 %s개, "
                             "초과분 재분배 %s개%s" %
                             (100.0 * float(hz.get("lineage_cap") or 0.0), lin["limit"],
                              lin.get("lineages"), lin.get("moved"),
                              " (계보가 적어 %s개는 상한 초과)" % lin["spilled"]
                              if lin.get("spilled") else ""))
    if p.get("mutation"):
        mut = p["mutation"]
        cx = mut.get("crossover") or {}
        lines += ["", "## 변이/신규 후보", "",
                  "- 부모: " + ", ".join(mut.get("winners", []) or ["(없음)"]),                  "- 신규 축 부모: " + (" · ".join("%s(%s)" % (a["name"], a["exp_bps"])
                                            for a in (mut.get("axis_parents") or [])) or "(없음)"),
                  "- 생성: " + (", ".join(mut.get("spawned", [])) or "(채택 없음)"),
                  "- 2부모 교배(크로스오버): %s개 재생 / %s개 거래 / %s개 채택 "
                  "(사이클 예산 %s개, 교배 가능 가족 %s개, 불가쌍 %s)" %
                  (cx.get("replayed", 0), cx.get("traded", 0), len(cx.get("spawned") or []),
                   cx.get("budget", 0), cx.get("groups", 0), cx.get("failed", 0)),
                  "- V133 피드 조합 자식: %s개 재생 / %s개 거래 발생" %
                  (mut.get("feed_children", 0), mut.get("feed_children_traded", 0))]
        for c in (cx.get("pairs") or [])[:6]:
            lines.append("  - 교배 %s = %s × %s" % (c["name"], c["a"], c["b"]))
        for c in mut.get("candidates", [])[:8]:
            b = c.get("backtest") or {}
            lines.append("  - %s ← %s%s : 재생 기대 %s bps, %s거래" %
                         (c["name"], c["parent"],
                          " (교배)" if c.get("op") == "crossover" else "",
                          b.get("expectancy_bps"), b.get("trades")))
    md = "\n".join(lines)
    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write(md + "\n")
    with open(os.path.join(config.REPORTS, "evolution_%s.md"
                           % ts.strftime("%Y%m%d_%H%M%S")), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    write_json_atomic(os.path.join(config.REPORTS, "evolution_%s.json"
                                   % ts.strftime("%Y%m%d_%H%M%S")), p)
    write_json_atomic(STATUS, {"ts": int(time.time() * 1000), "generation": p["generation"],
                               "ok": p.get("ok", False), "duration_s": p.get("duration_s"),
                               "strategies_scored": p.get("strategies_scored", 0),
                               "champions": len(p.get("champions", [])),
                               "retired": len(p.get("retired", [])),
                               "spawned": len((p.get("mutation") or {}).get("spawned", []) or []),
                               "pool": p.get("pool_after"),
                               "replay_seconds": p.get("replay_seconds"),
                               "meta_status": (p.get("meta_filter") or {}).get("status")})


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        log.error("evolution failed:\n%s", err)
        try:
            con = ledger.connect()
            con.execute("INSERT INTO evolution_runs(ts,generation,duration_s,ok,payload,report_md,error)"
                        " VALUES(?,?,?,?,?,?,?)",
                        (int(time.time() * 1000), 0, 0.0, 0, None, None, err[:4000]))
            con.commit()
            con.close()
            write_json_atomic(STATUS, {"ts": int(time.time() * 1000), "ok": False, "error": err[-800:]})
        except Exception:
            pass
        sys.exit(1)
