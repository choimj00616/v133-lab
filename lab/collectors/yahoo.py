"""Yahoo Finance daily-bar collector (SPEC sections 2 and 7).

Fetches the chart API with plain ``requests`` and converts the answer to the lab store contract:
``bars/<sid>.parquet`` holds **as-traded, unadjusted** OHLCV and ``events/<sid>.parquet`` holds splits
(``value`` = new shares per old share) and cash dividends **as traded on the ex-date**.

Conversion rule (checked empirically against live AAPL/NVDA/TSLA/GOOGL data, see the pilot report):
the chart API returns ``quote`` OHLC split-adjusted *as of fetch time* but not dividend-adjusted, ``quote`` volume
split-adjusted, and dividend amounts split-adjusted. With ``F(d) = prod(split ratios whose ex-date > d)``::

    as-traded price(d)    = yahoo price(d)    * F(d)
    as-traded volume(d)   = yahoo volume(d)   / F(d)
    as-traded dividend(e) = yahoo dividend(e) * F(e)        # splits strictly after the dividend ex-date

A split with ex-date ``d`` does not scale the bar of ``d`` itself (that bar is already post-split), and a dividend
whose ex-date equals a split's ex-date stays per *pre-split* share (not scaled by that split).
Because ``F`` needs *every* split after a bar, the fetch always runs to "now"; ``--end`` only filters the stored
bars afterwards (otherwise splits after ``--end`` would be missing and the bars would stay silently adjusted).

Dates: Yahoo daily timestamps are the session open in UTC; they are converted to the exchange-local date with
``meta.exchangeTimezoneName`` (fallback: fixed ``meta.gmtoffset``). The current exchange-local day's bar is
dropped until ``CLOSE_MARGIN_MIN`` minutes after the regular close (it would be an unfinished bar).

Volume caveat: Yahoo's split-adjusted volume is an integer, so before a reverse split the reconstructed volume is
quantized in steps of 1/F shares (TNXP: 3.2 M shares, WKHS: 30 k) and can be 0 on bars that traded (status field
``zero_volume_range_bars`` counts zero-volume bars with high > low; ``volume_quantum_max`` is the coarsest step).
Forward splits are exact (the step is < 1 share).

Data hygiene, all counted in the status record (never hidden, never fabricated):
rows with null close, null O/H/L or null volume are dropped; duplicate dates keep the last row; OHLC inconsistencies
up to ``CLIP_REL_TOL`` (relative, 0.01 %) are clipped (high raised to max(open, close) / low lowered to
min(open, close)). Yahoo serves prices as float32, so as-traded prices are rounded to 7 significant digits after the
split scaling to remove that noise; split-scaled dividends are rounded to 4 decimals (Yahoo's ~6-decimal split-adjusted
amounts times F would otherwise show e.g. 2.650004 for AAPL's 2.65).

Bad bars (policy since the 2,421-ticker backfill): a *bad bar* is a row with non-positive/non-finite prices, a
negative volume, or an OHLC inconsistency beyond ``CLIP_REL_TOL``. If there are at most
``max(BAD_BAR_MIN_ALLOWED, BAD_BAR_FRACTION * raw_rows)`` of them they are DROPPED (never repaired) and reported as
``dropped_bad_bars`` + ``dropped_bad_bar_dates`` (first 20); above that the ticker FAILS (``bad_bars``).

Bad events: a split with non-finite/non-positive numerator or denominator, or an unreadable date, and a dividend whose
amount is non-finite/<= 0 or whose stored (split-scaled, rounded, summed per date) value is not > 0 are dropped and
reported as ``dropped_bad_events`` + ``dropped_bad_event_dates``. A dropped SPLIT makes the as-traded reconstruction
of the earlier bars uncertain, so it is only tolerated (status ``ok`` + ``warning: 'split_event_dropped'``) when the
final as-traded closes show no jump above ``SPLIT_DROP_JUMP`` (40 %) between the rows i-1, i, i+1 around the event
date (i = first bar on/after it); otherwise the ticker FAILS (``bad_events``).

Failure classes (``failure_class`` in the status entry; ``reason`` keeps the human text):
``no_history_at_source`` (Yahoo answers HTTP 200/404 but has no usable history: error "Not Found", no timestamps, or
at most ``STUB_MAX_ROWS`` raw rows none of which is usable -- the delisted-ticker stub rows; a later retry will not
help), ``transport`` (retries exhausted: retry later), ``http_error``, ``malformed_payload``, ``symbol_mismatch``,
``bad_bars``, ``bad_events``, ``no_valid_bars`` (many raw rows, none usable), ``store_error``, ``other``.

Fetch paths (``fetch_path`` in the status entry): ``query1_period`` is the normal request (query1 host,
period1=--start). If it returns at most ``THIN_RAW_ROWS`` rows (HTTP 200) one fallback request is made, ``query2_period0``
(query2 host, period1=0, daily granularity required, bars/events then cut to ``>= --start``) and used when it returns
more rows. ``range=max`` is NOT used: with interval=1d Yahoo silently coarsens it to 3-month bars.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from urllib.parse import quote as urlquote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from lab import labcfg, store

log = logging.getLogger(__name__)

SOURCE = "yahoo_chart"
BASE_URL = "https://{host}.finance.yahoo.com/v8/finance/chart/{ticker}"
HOST_PRIMARY = "query1"
HOST_FALLBACK = "query2"
PATH_PRIMARY = "query1_period"
PATH_FALLBACK = "query2_period0"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0 Safari/537.36")
TIMEOUT = (10.0, 60.0)          # (connect, read) seconds
MAX_RETRIES = 5                 # retries after the first attempt (429 / 5xx / timeouts)
BACKOFF_BASE = 1.0              # seconds; doubles each retry
BACKOFF_CAP = 60.0
CLIP_REL_TOL = 1e-4             # OHLC rounding tolerance (relative to the violated bound)
DIV_DECIMALS_SPLIT_ADJ = 4      # Yahoo stores split-adjusted dividends with ~6 decimals; scaling back amplifies that noise
CLOSE_MARGIN_MIN = 20           # minutes after the regular close before today's bar is considered final
DEFAULT_CLOSE_LOCAL = dtime(16, 0)
BAD_BAR_MIN_ALLOWED = 3         # bad bars tolerated (dropped) = max(this, BAD_BAR_FRACTION * raw rows)
BAD_BAR_FRACTION = 0.002        # 0.2 % of the raw rows
SPLIT_DROP_JUMP = 0.40          # |close ratio - 1| above this near a dropped split makes the ticker fail
STUB_MAX_ROWS = 5               # raw rows at or below which "nothing usable" means no_history_at_source
THIN_RAW_ROWS = 1               # a 200 answer with at most this many rows triggers the fallback request
LIST_CAP = 20                   # dates listed per dropped_* status field
STATUS_NAME = "collect_yahoo_status.json"
TEST_SID_PREFIX = "US:TEST:"


# failure classes (CollectError.kind -> status ``failure_class``)
NO_HISTORY = "no_history_at_source"
TRANSPORT = "transport"
HTTP_ERROR = "http_error"
MALFORMED = "malformed_payload"
SYMBOL_MISMATCH = "symbol_mismatch"
BAD_BARS = "bad_bars"
BAD_EVENTS = "bad_events"
NO_VALID_BARS = "no_valid_bars"
STORE_ERROR = "store_error"
OTHER = "other"


class CollectError(Exception):
    """A fetch or conversion failure. Always recorded as a failure of the ticker; nothing is written.

    ``kind`` is the failure class (module constants above); ``stats`` carries the counters known at that point."""

    def __init__(self, msg: str, *, kind: str = OTHER, stats: dict[str, Any] | None = None):
        super().__init__(msg)
        self.kind = kind
        self.stats = dict(stats or {})


@dataclass
class Converted:
    """Result of ``convert_chart``: store-ready frames plus counters describing what was dropped/clipped."""

    bars: pd.DataFrame
    events: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------------------
# fetch
# --------------------------------------------------------------------------------------------------------
def yahoo_symbol(ticker: str) -> str:
    """Return the symbol Yahoo expects (share-class dots become dashes: ``BRK.B`` -> ``BRK-B``)."""
    return ticker.strip().upper().replace(".", "-")


def _unix(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def _error_text(resp: requests.Response) -> str:
    try:
        err = resp.json().get("chart", {}).get("error")
        if err:
            return f"{err.get('code')}: {err.get('description')}"
    except (ValueError, AttributeError):
        pass
    return resp.text[:200].replace("\n", " ")


def _is_not_found(resp: requests.Response) -> bool:
    """True for Yahoo's "no such symbol / no data" answer (HTTP 404, ``chart.error.code == 'Not Found'``)."""
    if resp.status_code == 404:
        return True
    try:
        err = resp.json().get("chart", {}).get("error")
        return isinstance(err, dict) and err.get("code") == "Not Found"
    except (ValueError, AttributeError):
        return False


def fetch_chart(ticker: str, start: date, *, session: requests.Session | None = None,
                now: datetime | None = None, sleep: Callable[[float], None] | None = None,
                max_retries: int = MAX_RETRIES, host: str = HOST_PRIMARY,
                period1: int | None = None) -> dict[str, Any]:
    """Download the raw chart JSON of ``ticker`` from ``start`` (or epoch ``period1``) to now+1 day (always to now,
    see module doc) from ``host``.

    Retries with exponential backoff on HTTP 429/5xx, timeouts and connection errors (at most ``max_retries``
    retries; exhausted -> kind ``transport``). "Not Found" -> kind ``no_history_at_source``; any other non-200
    status -> ``http_error``; an unparsable body -> ``malformed_payload``.
    """
    now = now or datetime.now(timezone.utc)
    sleep = sleep or time.sleep               # looked up at call time (tests patch time.sleep)
    sess = session or requests.Session()
    url = BASE_URL.format(host=host, ticker=urlquote(yahoo_symbol(ticker), safe="^="))
    params = {"period1": _unix(start) if period1 is None else int(period1),
              "period2": int((now + timedelta(days=1)).timestamp()), "interval": "1d",
              "events": "div,splits", "includeAdjustedClose": "true"}
    last = "no attempt"
    for attempt in range(max_retries + 1):
        wait = min(BACKOFF_CAP, BACKOFF_BASE * (2 ** attempt))
        try:
            resp = sess.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        else:
            if resp.status_code == 429 or resp.status_code >= 500:
                last = f"HTTP {resp.status_code}"
                ra = resp.headers.get("Retry-After", "")
                if ra.isdigit():
                    wait = min(BACKOFF_CAP, max(wait, float(ra)))
            elif resp.status_code != 200:
                kind = NO_HISTORY if _is_not_found(resp) else HTTP_ERROR
                prefix = f"{NO_HISTORY}: " if kind == NO_HISTORY else ""
                raise CollectError(f"{prefix}HTTP {resp.status_code} for {ticker}: {_error_text(resp)}", kind=kind)
            else:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise CollectError(f"unparsable JSON for {ticker}: {exc}", kind=MALFORMED) from exc
        if attempt < max_retries:
            log.warning("%s: %s, retry %d/%d in %.1fs", ticker, last, attempt + 1, max_retries, wait)
            sleep(wait)
    raise CollectError(f"giving up on {ticker} after {max_retries + 1} attempts: {last}", kind=TRANSPORT)


def raw_rows(payload: Any) -> int:
    """Number of timestamps in the first chart result (0 for error/empty/malformed payloads)."""
    try:
        return len(payload["chart"]["result"][0].get("timestamp") or [])
    except (KeyError, IndexError, TypeError, AttributeError):
        return 0


def _daily_granularity(payload: Any) -> bool:
    try:
        return payload["chart"]["result"][0]["meta"].get("dataGranularity") == "1d"
    except (KeyError, IndexError, TypeError, AttributeError):
        return False


def fetch_with_fallback(ticker: str, start: date, *, session: requests.Session | None = None,
                        now: datetime | None = None, sleep: Callable[[float], None] | None = None,
                        pause_s: float = 0.4, fallback: bool = True) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Primary request; if it answers (HTTP 200) with at most ``THIN_RAW_ROWS`` rows, one fallback request
    (query2 host, period1=0) after ``pause_s``. Returns ``(payload, fetch_path, info)``; the fallback payload is used
    only if it has strictly more rows and daily granularity, otherwise the primary payload is kept and ``info`` records
    ``fallback_tried`` plus ``fallback_rows`` or ``fallback_error``. A "Not Found" or transport failure of the primary
    raises without a fallback (one call only)."""
    payload = fetch_chart(ticker, start, session=session, now=now, sleep=sleep)
    n = raw_rows(payload)
    info: dict[str, Any] = {}
    if fallback and n <= THIN_RAW_ROWS:
        info["fallback_tried"] = PATH_FALLBACK
        if pause_s > 0:
            time.sleep(pause_s)
        try:
            fb = fetch_chart(ticker, start, session=session, now=now, sleep=sleep, host=HOST_FALLBACK, period1=0)
        except CollectError as exc:
            info["fallback_error"] = f"{exc.kind}: {exc}"
        else:
            info["fallback_rows"] = raw_rows(fb)
            if raw_rows(fb) > n and _daily_granularity(fb):
                return fb, PATH_FALLBACK, info
    return payload, PATH_PRIMARY, info


# --------------------------------------------------------------------------------------------------------
# conversion (pure, no network)
# --------------------------------------------------------------------------------------------------------
def _exchange_tz(meta: dict[str, Any]) -> tzinfo:
    name = meta.get("exchangeTimezoneName")
    if isinstance(name, str) and name:
        try:
            return ZoneInfo(name)
        except Exception as exc:  # unknown zone / missing tzdata: fall through to the fixed offset
            log.warning("unknown exchange timezone %r (%s); using gmtoffset", name, exc)
    off = meta.get("gmtoffset")
    if isinstance(off, (int, float)):
        return timezone(timedelta(seconds=int(off)))
    raise CollectError("meta has neither a usable exchangeTimezoneName nor gmtoffset", kind=MALFORMED)


def _local_date(t: Any, tz: tzinfo) -> date:
    return datetime.fromtimestamp(int(t), tz=timezone.utc).astimezone(tz).date()


def _num(x: Any) -> float:
    """float(x) or NaN for None / non-numeric."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


PRICE_SIG_DIGITS = 7


def _round_price(x: np.ndarray) -> np.ndarray:
    """Round positive prices to ``PRICE_SIG_DIGITS`` significant digits (removes Yahoo's float32 noise, whose
    relative size is ~6e-8 whatever the split factor; e.g. 111.77749634 * 20 -> 2235.5499 becomes 2235.55)."""
    dec = np.clip(PRICE_SIG_DIGITS - 1 - np.floor(np.log10(np.abs(x))), 0, 10)
    scale = 10.0 ** dec
    return np.round(x * scale) / scale


def _result0(payload: Any, ticker: str) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("chart"), dict):
        raise CollectError(f"{ticker}: payload has no 'chart' object", kind=MALFORMED)
    chart = payload["chart"]
    err = chart.get("error")
    if err:
        code = err.get("code") if isinstance(err, dict) else err
        desc = err.get("description") if isinstance(err, dict) else ""
        kind = NO_HISTORY if code == "Not Found" else HTTP_ERROR
        prefix = f"{NO_HISTORY}: " if kind == NO_HISTORY else ""
        raise CollectError(f"{prefix}{ticker}: chart.error {code}: {desc}", kind=kind)
    res = chart.get("result")
    if not isinstance(res, list) or not res or not isinstance(res[0], dict):
        raise CollectError(f"{ticker}: chart.result is empty", kind=MALFORMED)
    return res[0]


def _regular_close(meta: dict[str, Any], day: date, tz: tzinfo) -> datetime:
    """UTC instant of the regular close on ``day``: meta.currentTradingPeriod.regular.end when it belongs to
    ``day``, otherwise 16:00 exchange-local (half days close earlier; the margin makes this conservative)."""
    try:
        end_dt = datetime.fromtimestamp(int(meta["currentTradingPeriod"]["regular"]["end"]), tz=timezone.utc)
        if end_dt.astimezone(tz).date() == day:
            return end_dt
    except (KeyError, TypeError, ValueError):
        pass
    return datetime.combine(day, DEFAULT_CLOSE_LOCAL, tzinfo=tz).astimezone(timezone.utc)


def _event_date(rec: Any, tz: tzinfo) -> date | None:
    """Exchange-local date of an event record, or None when the record has no usable ``date``."""
    try:
        return _local_date(rec["date"], tz)
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None


Dropped = list  # of (date | None, kind, reason)


def _split_events(ev: dict[str, Any], tz: tzinfo, stats: dict[str, Any], dropped: Dropped) -> list[tuple[date, float]]:
    """Valid splits ``[(ex-date, ratio)]`` sorted by date; records with a non-finite/non-positive numerator or
    denominator, or without a usable date, are appended to ``dropped`` (never fabricated)."""
    out: dict[date, float] = {}
    for rec in (ev.get("splits") or {}).values():
        if not isinstance(rec, dict):
            dropped.append((None, "split", "not a record"))
            continue
        num, den = _num(rec.get("numerator")), _num(rec.get("denominator"))
        d = _event_date(rec, tz)
        if not (math.isfinite(num) and math.isfinite(den) and num > 0 and den > 0):
            dropped.append((d, "split", f"invalid ratio {rec.get('numerator')!r}/{rec.get('denominator')!r}"))
            continue
        if d is None:
            dropped.append((None, "split", "no usable date"))
            continue
        if d in out:
            stats["split_same_day_merged"] = stats.get("split_same_day_merged", 0) + 1
        out[d] = out.get(d, 1.0) * (num / den)
    return sorted(out.items())


def _max_jump_near(dates: np.ndarray, close: np.ndarray, d: date) -> float:
    """Largest ``|close[k]/close[k-1] - 1|`` among the rows i-1, i, i+1, where i is the first row dated on/after ``d``
    (the day-to-day moves touching row i); 0.0 when fewer than two rows fall into that window."""
    i = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(d), "ns"), side="left"))
    lo, hi = max(0, i - 1), min(len(close) - 1, i + 1)
    w = close[lo:hi + 1]
    if len(w) < 2:
        return 0.0
    return float(np.max(np.abs(w[1:] / w[:-1] - 1.0)))


def _fmt_dates(ds: Iterable[Any]) -> list[str]:
    return [str(pd.Timestamp(d).date()) for d in ds]


def _no_usable_bars(ticker: str, stats: dict[str, Any]) -> CollectError:
    """The error for "nothing left after cleaning": a stub (few raw rows: the delisted-ticker leftovers) is
    ``no_history_at_source`` unless only today's unfinished bar was removed."""
    if stats.get("raw_rows", 0) <= STUB_MAX_ROWS and not stats.get("partial_bar_excluded"):
        return CollectError(f"{NO_HISTORY}: {ticker}: Yahoo returned {stats.get('raw_rows')} raw row(s), none usable "
                            f"(stats {stats})", kind=NO_HISTORY, stats=stats)
    return CollectError(f"{ticker}: no valid bars after cleaning (stats {stats})", kind=NO_VALID_BARS, stats=stats)


def convert_chart(payload: Any, *, ticker: str, now: datetime | None = None,
                  fetched_at: datetime | None = None) -> Converted:
    """Convert one chart payload to as-traded bars and events (module docstring has the rules).

    ``now`` (UTC) decides whether the current exchange-local day's bar is final; ``fetched_at`` is stored in the
    bars. Raises ``CollectError`` (with ``kind``) for an error/empty payload, an unusable timezone, a symbol mismatch,
    no usable bars, too many bad bars, or a dropped split next to a price discontinuity. Pure function: no network,
    no disk.
    """
    now = now or datetime.now(timezone.utc)
    fetched_at = fetched_at or now
    res = _result0(payload, ticker)
    meta = res.get("meta") or {}
    sym = str(meta.get("symbol", "")).upper()
    if sym and sym != yahoo_symbol(ticker):
        raise CollectError(f"{ticker}: payload is for symbol {sym!r}", kind=SYMBOL_MISMATCH)
    tz = _exchange_tz(meta)
    ts = res.get("timestamp")
    quote = ((res.get("indicators") or {}).get("quote") or [None])[0]
    if not ts or not isinstance(quote, dict):
        raise CollectError(f"{NO_HISTORY}: {ticker}: payload has no timestamps/quotes (empty history)",
                           kind=NO_HISTORY, stats={"raw_rows": 0})
    cols = {k: quote.get(k) for k in ("open", "high", "low", "close", "volume")}
    if any(not isinstance(v, list) or len(v) != len(ts) for v in cols.values()):
        raise CollectError(f"{ticker}: quote arrays missing or length-mismatched with timestamps", kind=MALFORMED)

    stats: dict[str, Any] = {"raw_rows": len(ts)}
    df = pd.DataFrame({"date": pd.to_datetime([_local_date(t, tz) for t in ts]),
                       **{k: pd.Series([_num(x) for x in v], dtype="float64") for k, v in cols.items()}})
    bad_dates: list[pd.Timestamp] = []                 # dates of every bad bar (dropped below, never repaired)

    # --- missing rows (never fabricated)
    m = df["close"].isna()
    stats["null_close"] = int(m.sum())
    df = df[~m]
    m = df[["open", "high", "low"]].isna().any(axis=1)
    stats["null_ohl"] = int(m.sum())
    df = df[~m]
    m = df["volume"].isna()
    stats["null_volume"] = int(m.sum())
    df = df[~m]
    # --- bad bars, part 1: non-positive prices / negative volume
    pxa = df[["open", "high", "low", "close"]].to_numpy()
    m = ~((np.isfinite(pxa)) & (pxa > 0)).all(axis=1)
    stats["nonpositive_price"] = int(m.sum())
    bad_dates += list(df["date"][m])
    df = df[~m]
    m = ~(np.isfinite(df["volume"]) & (df["volume"] >= 0))
    stats["bad_volume"] = int(m.sum())
    bad_dates += list(df["date"][m])
    df = df[~m]

    # --- duplicates / unfinished current day
    dup = df["date"].duplicated(keep="last")
    stats["duplicate_dates"] = int(dup.sum())
    df = df[~dup].sort_values("date", kind="stable").reset_index(drop=True)
    today = now.astimezone(tz).date()
    stats["partial_bar_excluded"] = 0
    if len(df) and df["date"].iloc[-1].date() == today and \
            now < _regular_close(meta, today, tz) + timedelta(minutes=CLOSE_MARGIN_MIN):
        df = df.iloc[:-1].reset_index(drop=True)
        stats["partial_bar_excluded"] = 1
    if df.empty:
        stats.update(dropped_bad_bars=len(bad_dates), dropped_bad_bar_dates=_fmt_dates(sorted(bad_dates))[:LIST_CAP])
        raise _no_usable_bars(ticker, stats)

    # --- events and the split factor F(d) = prod(ratios with ex-date > d)
    ev = res.get("events") or {}
    dropped_events: Dropped = []
    splits = _split_events(ev, tz, stats, dropped_events)
    split_dates = np.array([pd.Timestamp(d) for d, _ in splits], dtype="datetime64[ns]")
    ratios = np.array([r for _, r in splits], dtype="float64")
    suffix = np.ones(len(ratios) + 1)
    for i in range(len(ratios) - 1, -1, -1):
        suffix[i] = suffix[i + 1] * ratios[i]

    def factor(dates: np.ndarray) -> np.ndarray:
        return suffix[np.searchsorted(split_dates, dates, side="right")]

    f_bars = factor(df["date"].to_numpy(dtype="datetime64[ns]"))
    px = _round_price(df[["open", "high", "low", "close"]].to_numpy() * f_bars[:, None])

    # --- bad bars, part 2: OHLC consistency. Tiny rounding violations are clipped, bigger ones are bad bars.
    hi_need, lo_need = np.maximum(px[:, 0], px[:, 3]), np.minimum(px[:, 0], px[:, 3])
    hi_rel = np.where(px[:, 1] < hi_need, (hi_need - px[:, 1]) / hi_need, 0.0)
    lo_rel = np.where(px[:, 2] > lo_need, (px[:, 2] - lo_need) / lo_need, 0.0)
    viol = (hi_rel > CLIP_REL_TOL) | (lo_rel > CLIP_REL_TOL)
    stats["ohlc_violations"] = int(viol.sum())
    stats["ohlc_violation_max_rel"] = float(max(hi_rel.max(), lo_rel.max())) if viol.any() else 0.0
    bad_dates += list(df["date"][viol])
    n_bad = len(bad_dates)
    allowed = max(BAD_BAR_MIN_ALLOWED, BAD_BAR_FRACTION * stats["raw_rows"])
    stats["dropped_bad_bars"] = n_bad
    stats["dropped_bad_bar_dates"] = _fmt_dates(sorted(bad_dates))[:LIST_CAP]
    stats["bad_bars_allowed"] = float(allowed)
    if n_bad > allowed:
        raise CollectError(f"{ticker}: {n_bad} bad bars (non-positive {stats['nonpositive_price']}, negative volume "
                           f"{stats['bad_volume']}, OHLC beyond {CLIP_REL_TOL:.0e}: {stats['ohlc_violations']}, worst "
                           f"rel {stats['ohlc_violation_max_rel']:.3g}) exceed the allowed {allowed:.1f} of "
                           f"{stats['raw_rows']} rows, e.g. {', '.join(stats['dropped_bad_bar_dates'][:5])}",
                           kind=BAD_BARS, stats=stats)
    keep = ~viol
    df, f_bars, px = df[keep].reset_index(drop=True), f_bars[keep], px[keep]
    hi_rel, lo_rel, hi_need, lo_need = hi_rel[keep], lo_rel[keep], hi_need[keep], lo_need[keep]
    if df.empty:
        raise _no_usable_bars(ticker, stats)
    stats["ohlc_clips"] = int(((hi_rel > 0) | (lo_rel > 0)).sum())
    stats["ohlc_clip_max_rel"] = float(max(hi_rel.max(), lo_rel.max()))
    o, c = px[:, 0].copy(), px[:, 3].copy()
    h = np.maximum(px[:, 1], hi_need)
    l = np.minimum(px[:, 2], lo_need)

    vol = df["volume"].to_numpy() / f_bars
    vol_int = np.round(vol)
    stats["max_volume_rounding"] = float(np.max(np.abs(vol - vol_int)))
    # Yahoo's split-adjusted volume is an INTEGER (measured: TNXP/WKHS raw volumes are integer-valued, and their
    # range bars with volume 0 are exactly the bars where the adjusted volume rounded to 0). After a reverse split the
    # as-traded volume of earlier bars is therefore quantized in steps of 1/F shares and may be 0 for a bar that did
    # trade. Both numbers are exported so that consumers can discount those bars.
    stats["volume_quantum_max"] = float(np.max(1.0 / f_bars))
    stats["zero_volume_range_bars"] = int(((vol_int == 0) & (px[:, 1] > px[:, 2])).sum())

    fa = pd.Timestamp(fetched_at)
    fa = fa.tz_localize("UTC") if fa.tzinfo is None else fa.tz_convert("UTC")
    bars = pd.DataFrame({"date": df["date"].to_numpy(dtype="datetime64[ns]"), "open": o, "high": h, "low": l,
                         "close": c, "volume": vol_int, "source": SOURCE, "fetched_at": fa})

    # --- events frame (dividends in as-traded terms on the ex-date)
    rows: list[tuple[pd.Timestamp, str, float]] = [(pd.Timestamp(d), "split", float(r)) for d, r in splits]
    divs: dict[date, float] = {}
    stats["nonpositive_dividends_dropped"] = 0
    for rec in (ev.get("dividends") or {}).values():
        d = _event_date(rec, tz) if isinstance(rec, dict) else None
        if d is None:
            dropped_events.append((None, "dividend", "no usable date"))
            continue
        amt = _num(rec.get("amount"))
        if not math.isfinite(amt) or amt <= 0:
            stats["nonpositive_dividends_dropped"] += 1
            dropped_events.append((d, "dividend", f"amount {rec.get('amount')!r} not finite and > 0"))
            continue
        f = float(factor(np.array([pd.Timestamp(d)], dtype="datetime64[ns]"))[0])
        divs[d] = divs.get(d, 0.0) + round(amt * f, DIV_DECIMALS_SPLIT_ADJ if f != 1.0 else 6)
    for d in [d for d, v in divs.items() if not (math.isfinite(v) and v > 0)]:
        # the STORED value (split-scaled, rounded, summed per ex-date) must be > 0: e.g. SUNE 2021-09-29, yahoo 3.5 x
        # F(1/600000) = 5.8e-6 rounds to 0.0 at 4 decimals and the store rejects a 0 dividend
        dropped_events.append((d, "dividend", "stored value rounds to 0 after split scaling"))
        del divs[d]
    rows += [(pd.Timestamp(d), "dividend", v) for d, v in divs.items()]
    # A dividend on a split's ex-date is NOT scaled by that split: Yahoo's amount is per pre-split share (checked on
    # VXRT 2012-11-09: (1.80 - 1.108) / ratio 1/6 = 4.15 ~ the 4.12 close after the split) which is also what
    # lab.panel assumes. Counted so that consumers can see how many such cases exist.
    stats["div_on_split_date"] = len(set(divs) & {d for d, _ in splits})
    rows.sort(key=lambda r: (r[0], r[1]))
    events = pd.DataFrame({"date": pd.Series([r[0] for r in rows], dtype="datetime64[ns]"),
                           "kind": [r[1] for r in rows], "value": pd.Series([r[2] for r in rows], dtype="float64")})

    # --- dropped events: counted; a dropped SPLIT is only tolerated without a price discontinuity next to it
    stats["dropped_bad_events"] = len(dropped_events)
    stats["dropped_bad_event_dates"] = [{"date": str(d) if d else None, "kind": k, "reason": why}
                                        for d, k, why in dropped_events[:LIST_CAP]]
    dropped_splits = [(d, why) for d, k, why in dropped_events if k == "split"]
    if dropped_splits:
        dates_arr = bars["date"].to_numpy(dtype="datetime64[ns]")
        closes = bars["close"].to_numpy()
        for d, why in dropped_splits:
            jump = None if d is None else _max_jump_near(dates_arr, closes, d)
            if jump is None:
                msg = "date unknown, a price discontinuity cannot be ruled out"
            elif jump > SPLIT_DROP_JUMP:
                msg = (f"as-traded close jumps {jump:.1%} within one row of it (limit {SPLIT_DROP_JUMP:.0%}); "
                       f"the as-traded bars before it may be mis-scaled")
            else:
                continue
            raise CollectError(f"{ticker}: dropped split event ({why}) dated {d}: {msg}", kind=BAD_EVENTS, stats=stats)
        stats["warning"] = "split_event_dropped"
    stats.update(rows=len(bars), first_date=str(bars["date"].iloc[0].date()),
                 last_date=str(bars["date"].iloc[-1].date()), n_splits=len(splits), n_dividends=len(divs),
                 exchange_tz=str(getattr(tz, "key", tz)), exchange=str(meta.get("fullExchangeName", "")),
                 instrument_type=str(meta.get("instrumentType", "")))
    return Converted(bars=bars, events=events, stats=stats)


# --------------------------------------------------------------------------------------------------------
# collection (network + store)
# --------------------------------------------------------------------------------------------------------
def collect_one(sid: str, ticker: str, start: date, end: date | None, *, session: requests.Session | None = None,
                now: datetime | None = None, pause_s: float = 0.4, fallback: bool = True) -> dict[str, Any]:
    """Fetch (with the fallback request of ``fetch_with_fallback``), convert and store one security; return its
    status record. ``CollectError``/``StoreError`` become ``ok=False`` with ``reason`` and ``failure_class``; nothing
    is written on failure (a previous file stays intact). ``pause_s`` separates the fallback request from the primary."""
    now = now or datetime.now(timezone.utc)
    rec: dict[str, Any] = {"ticker": ticker, "ok": False, "fetched_at": now.isoformat(timespec="seconds")}
    try:
        payload, path, info = fetch_with_fallback(ticker, start, session=session, now=now, pause_s=pause_s,
                                                  fallback=fallback)
        rec["fetch_path"] = path
        rec.update(info)
        conv = convert_chart(payload, ticker=ticker, now=now, fetched_at=now)
        bars, events = conv.bars, conv.events
        # --start is enforced here as well (the fallback request asks for everything since 1970)
        bars = bars[bars["date"] >= pd.Timestamp(start)].reset_index(drop=True)
        events = events[events["date"] >= pd.Timestamp(start)].reset_index(drop=True)
        if bars.empty:
            raise CollectError(f"{ticker}: no bars on or after --start {start}", kind=NO_VALID_BARS)
        if end is not None:
            bars = bars[bars["date"] <= pd.Timestamp(end)].reset_index(drop=True)
            events = events[events["date"] <= pd.Timestamp(end)].reset_index(drop=True)
            if bars.empty:
                raise CollectError(f"{ticker}: no bars on or before --end {end}", kind=NO_VALID_BARS)
        store.write_bars(sid, bars)
        store.write_events(sid, events)
        rec.update(conv.stats)
        rec.update(ok=True, rows=len(bars), first_date=str(bars["date"].iloc[0].date()),
                   last_date=str(bars["date"].iloc[-1].date()),
                   n_splits=int((events["kind"] == "split").sum()),
                   n_dividends=int((events["kind"] == "dividend").sum()))
    except CollectError as exc:
        rec["failure_class"] = exc.kind
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        if exc.stats:
            rec["detail"] = exc.stats
        log.error("%s (%s) failed [%s]: %s", sid, ticker, exc.kind, rec["reason"])
    except store.StoreError as exc:
        rec["failure_class"] = STORE_ERROR
        rec["reason"] = f"{type(exc).__name__}: {exc}"
        log.error("%s (%s) failed [%s]: %s", sid, ticker, STORE_ERROR, rec["reason"])
    return rec


def summarize(status: dict[str, Any], sids: Iterable[str]) -> dict[str, Any]:
    """Counts over the status entries of ``sids`` (entries that are missing are ignored): dropped bars/events, the
    number of ok entries with a warning, and ``{failure_class: n}`` over the failed ones."""
    out: dict[str, Any] = {"dropped_bad_bars": 0, "dropped_bad_events": 0, "warnings": 0, "fallback_used": 0,
                           "failure_classes": {}}
    for sid in sids:
        rec = status.get(sid)
        if not isinstance(rec, dict):
            continue
        if rec.get("ok"):
            out["dropped_bad_bars"] += int(rec.get("dropped_bad_bars", 0) or 0)
            out["dropped_bad_events"] += int(rec.get("dropped_bad_events", 0) or 0)
            out["warnings"] += 1 if rec.get("warning") else 0
            out["fallback_used"] += 1 if rec.get("fetch_path") == PATH_FALLBACK else 0
        else:
            fc = str(rec.get("failure_class", OTHER))
            out["failure_classes"][fc] = out["failure_classes"].get(fc, 0) + 1
    return out


def status_path() -> Path:
    """Path of the checkpoint/status JSON (in the data dir)."""
    return labcfg.data_dir() / STATUS_NAME


def load_status() -> dict[str, Any]:
    """Read the status file (``{}`` when absent; a corrupt file raises, it is never silently reset)."""
    p = status_path()
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CollectError(f"cannot read status file {p}: {exc}") from exc
    if not isinstance(doc, dict):
        raise CollectError(f"malformed status file {p}")
    return doc


def save_status(doc: dict[str, Any]) -> None:
    """Atomically write the status JSON."""
    p = status_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str), encoding="utf-8")
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()


def pairs_from_identity() -> list[tuple[str, str]]:
    """``(sid, ticker)`` for the currently open ticker of each sid in ``tickers.parquet`` (latest ``from_date``)."""
    t = store.read_tickers()
    t = t[t["to_date"].isna()].sort_values(["sid", "from_date"], kind="stable").drop_duplicates("sid", keep="last")
    return [(str(r.sid), str(r.ticker)) for r in t.itertuples()]


def pairs_from_file(path: str) -> list[tuple[str, str]]:
    """Read a CSV with columns ``sid,ticker``."""
    df = pd.read_csv(path, dtype=str)
    if not {"sid", "ticker"} <= set(df.columns):
        raise CollectError(f"{path}: need columns sid,ticker, got {list(df.columns)}")
    return [(str(a).strip(), str(b).strip()) for a, b in zip(df["sid"], df["ticker"])]


def run(pairs: Sequence[tuple[str, str]], start: date, end: date | None, *, sleep_s: float = 0.4,
        resume: bool = False, limit: int | None = None, session: requests.Session | None = None,
        fallback: bool = True) -> tuple[int, int, int]:
    """Collect ``pairs`` sequentially with ``sleep_s`` between requests; checkpoint after every security.

    Returns ``(n_ok, n_failed, n_skipped)``. ``resume`` skips sids already recorded ok in the status file.
    """
    status = load_status()
    sess = session or requests.Session()
    todo = [(s, t) for s, t in pairs if not (resume and status.get(s, {}).get("ok"))]
    skipped = len(pairs) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    n_ok = n_fail = 0
    for i, (sid, ticker) in enumerate(todo):
        if i:
            time.sleep(sleep_s)
        rec = collect_one(sid, ticker, start, end, session=sess, pause_s=sleep_s, fallback=fallback)
        status[sid] = rec
        save_status(status)
        if rec["ok"]:
            n_ok += 1
        else:
            n_fail += 1
        log.info("[%d/%d] %s %s", i + 1, len(todo), sid, "ok" if rec["ok"] else "FAILED")
    return n_ok, n_fail, skipped


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exit code 1 if any security failed in this run (or on abort), else 0."""
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.yahoo", description="Yahoo daily-bar collector")
    ap.add_argument("--start", required=True, type=_parse_date, help="first date YYYY-MM-DD")
    ap.add_argument("--end", type=_parse_date, default=None, help="last stored date (fetch always runs to now)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--sids-from-identity", action="store_true", help="open ticker of each sid in tickers.parquet")
    src.add_argument("--tickers", help="comma list; sid = US:TEST:<TICKER> (pilot use)")
    src.add_argument("--pairs-file", help="CSV with columns sid,ticker")
    ap.add_argument("--sleep", type=float, default=0.4, help="seconds between requests (>= 0.4 recommended)")
    ap.add_argument("--resume", action="store_true", help="skip sids already ok in the status file")
    ap.add_argument("--limit", type=int, default=None, help="process at most N securities")
    ap.add_argument("--no-fallback", action="store_true", help="never issue the query2/period1=0 fallback request")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.tickers:
            pairs = [(TEST_SID_PREFIX + t.strip().upper(), t.strip().upper())
                     for t in args.tickers.split(",") if t.strip()]
        elif args.pairs_file:
            pairs = pairs_from_file(args.pairs_file)
        else:
            pairs = pairs_from_identity()
        if not pairs:
            raise CollectError("no securities to collect")
        n_ok, n_fail, n_skip = run(pairs, args.start, args.end, sleep_s=args.sleep, resume=args.resume,
                                   limit=args.limit, fallback=not args.no_fallback)
        summ = summarize(load_status(), [sid for sid, _ in pairs])
    except (CollectError, store.StoreError) as exc:
        print(f"yahoo collector aborted: {exc}", file=sys.stderr)
        return 1
    classes = ",".join(f"{k}={v}" for k, v in sorted(summ["failure_classes"].items())) or "none"
    print(f"yahoo collector: ok={n_ok} failed={n_fail} skipped={n_skip} dropped_bad_bars={summ['dropped_bad_bars']} "
          f"dropped_bad_events={summ['dropped_bad_events']} warnings={summ['warnings']} "
          f"fallback_used={summ['fallback_used']} failure_classes={classes} status={status_path()}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
