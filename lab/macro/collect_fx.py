"""Free daily FX / short-rate collector for the macro lab (raw layer, no performance code).

CLI
---
    python -m lab.macro.collect_fx [--out /opt/v133_lab/lab_data_macro/raw/fx]
                                   [--skip-yahoo] [--skip-oecd] [--qa-only] [--no-qa]

Universe (fixed ex-ante, never filtered by looking at data)
    G10 : EUR JPY GBP CHF CAD AUD NZD SEK NOK   (all against USD)
    EM  : KRW MXN ZAR BRL TRY PLN HUF CZK SGD INR ILS CLP COP THB IDR PHP TWD

QUOTE CONVENTION (one convention everywhere)
    ``ccy_per_usd`` = units of the currency per 1 US dollar.
    A HIGHER number means a WEAKER currency / stronger dollar.  This also holds for
    EUR, GBP, AUD, NZD, which the market usually quotes the other way round
    (EURUSD 1.08 is stored here as ccy_per_usd = 0.9259).

Outputs (all under --out)
    spot_bis/<CCY>.parquet     date, ccy_per_usd
        Source: BIS dataflow WS_XRU ("US dollar exchange rates"), FREQ=D, COLLECTION=A,
        bulk file https://data.bis.org/static/bulk/WS_XRU_csv_flat.zip
        (fallback: SDMX API https://stats.bis.org/api/v2/data/dataflow/BIS/WS_XRU/1.0/D.<AREA>.<CCY>.A?format=csv).
        BIS already quotes local currency per USD, so no conversion is applied.
        One observation per business day (a daily reference/fixing-type rate, NOT a
        tradable close and not time-stamped).  Rows BIS marks as missing (NaN) are dropped.
        EUR uses reference area XM (euro area).  Extra file ``EUR_legacy_DE.parquet`` is
        reference area DE (Deutsche Mark history expressed in euro at the fixed
        conversion rate 1.95583); it is an extra, not part of the universe.
    spot_yahoo/<CCY>.parquet   date, open, high, low, close, ccy_per_usd, symbol
        Source: https://query1.finance.yahoo.com/v8/finance/chart/<CCY>=X  (interval=1d).
        Yahoo symbol ``<CCY>=X`` is USD/<CCY>, i.e. already currency per 1 USD, so
        ccy_per_usd == close (raw columns are kept untouched).  ``yahoo_to_ccy_per_usd``
        also supports inverted symbols (e.g. EURUSD=X) should the symbol map ever change.
        ``date`` is the Europe/London calendar date of the bar start.  Rows without a close
        are dropped.  The last row can be an unfinished bar.
    policy_rate/<CCY>.parquet (+ USD.parquet)   date, rate
        Source: BIS dataflow WS_CBPOL ("Central bank policy rates"), FREQ=D, percent per annum,
        bulk file https://data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip
        (fallback: https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.<AREA>?format=csv).
        Calendar-daily (weekends included, value carried by BIS).  EUR = area XM (from 1999);
        extra ``EUR_legacy_DE.parquet`` = Bundesbank rate until 1998-12-31.
    ir3m/<CCY>.parquet (+ USD.parquet)   date (month start), rate
        Source: OECD SDMX, OECD.SDD.STES,DSD_STES@DF_FINMARK, measure IR3TIB
        (3-month interbank rate), monthly, percent per annum.  Optional series.
    _cache/         the two downloaded BIS zip files (overwritten on each run).
    MANIFEST.json   sha256 / rows / first / last per file, collected timestamp, source URLs, errors.
    QA_REPORT.md    data-quality report (coverage, gaps, sanity, BIS-vs-Yahoo consistency).

This module computes DATA-QUALITY facts only.  It contains no return, performance or
ranking statistics, and none must be added here.

Exit code: 1 if any G10 (or USD policy-rate) series of spot_bis / spot_yahoo / policy_rate
failed; otherwise 0.  Emerging-market or optional (ir3m) failures are recorded in the
manifest but do not change the exit code.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

DEFAULT_OUT = "/opt/v133_lab/lab_data_macro/raw/fx"
USER_AGENT = "research-collector/1"
MIN_SLEEP_S = 0.5
TIMEOUT_S = 120

G10 = ["EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK"]
EM = ["KRW", "MXN", "ZAR", "BRL", "TRY", "PLN", "HUF", "CZK", "SGD", "INR", "ILS",
      "CLP", "COP", "THB", "IDR", "PHP", "TWD"]
UNIVERSE = G10 + EM

# currency -> BIS reference area (ISO-2; XM = euro area)
BIS_AREA = {
    "USD": "US", "EUR": "XM", "JPY": "JP", "GBP": "GB", "CHF": "CH", "CAD": "CA", "AUD": "AU",
    "NZD": "NZ", "SEK": "SE", "NOK": "NO", "KRW": "KR", "MXN": "MX", "ZAR": "ZA", "BRL": "BR",
    "TRY": "TR", "PLN": "PL", "HUF": "HU", "CZK": "CZ", "SGD": "SG", "INR": "IN", "ILS": "IL",
    "CLP": "CL", "COP": "CO", "THB": "TH", "IDR": "ID", "PHP": "PH", "TWD": "TW",
}
LEGACY_EUR_AREA = "DE"          # extra pre-1999 history
LEGACY_EUR_NAME = "EUR_legacy_DE"

# currency -> OECD reference area (ISO-3; EA20 = euro area)
OECD_AREA = {
    "USD": "USA", "EUR": "EA20", "JPY": "JPN", "GBP": "GBR", "CHF": "CHE", "CAD": "CAN",
    "AUD": "AUS", "NZD": "NZL", "SEK": "SWE", "NOK": "NOR", "KRW": "KOR", "MXN": "MEX",
    "ZAR": "ZAF", "BRL": "BRA", "TRY": "TUR", "PLN": "POL", "HUF": "HUN", "CZK": "CZE",
    "INR": "IND", "ILS": "ISR", "CLP": "CHL", "COP": "COL", "IDR": "IDN",
}

# currency -> (yahoo symbol, inverted?)  inverted=True means the symbol is USD per currency.
YAHOO_SYMBOL = {c: (f"{c}=X", False) for c in UNIVERSE}

URL_BIS_XRU_BULK = "https://data.bis.org/static/bulk/WS_XRU_csv_flat.zip"
URL_BIS_CBPOL_BULK = "https://data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip"
URL_BIS_XRU_API = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_XRU/1.0/D.{area}.{ccy}.A?format=csv"
URL_BIS_CBPOL_API = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.{area}?format=csv"
URL_YAHOO = ("https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
             "?period1=0&period2={period2}&interval=1d")
URL_OECD_IR3M = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK,/"
                 "{areas}.M.IR3TIB.PA.....?format=csvfile")

LONDON = ZoneInfo("Europe/London")


# --------------------------------------------------------------------------- pure helpers

def _code(s: str) -> str:
    """'JP: Japan' -> 'JP'; 'JP' -> 'JP'.  Used for header names and coded values."""
    return s.split(":", 1)[0].strip()


def parse_bis_flat(lines, wanted_areas, freq="D", collection=None):
    """Parse a BIS flat CSV (bulk 'CODE: label' style or API plain-code style).

    lines: iterable of text lines.  wanted_areas: set of REF_AREA codes.
    collection: if given (e.g. 'A') and the file has a COLLECTION column, filter on it.
    Returns (data, n_missing): data = {area: [(iso_date, float), ...]} in file order,
    n_missing = {area: count of rows dropped because the value was empty/NaN}.
    """
    reader = csv.reader(lines)
    try:
        header = [_code(h) for h in next(reader)]
    except StopIteration:
        return {}, {}
    idx = {h: i for i, h in enumerate(header)}
    for need in ("FREQ", "REF_AREA", "TIME_PERIOD", "OBS_VALUE"):
        if need not in idx:
            raise ValueError(f"BIS csv: column {need} missing (header={header[:12]})")
    i_f, i_a, i_t, i_v = idx["FREQ"], idx["REF_AREA"], idx["TIME_PERIOD"], idx["OBS_VALUE"]
    i_c = idx.get("COLLECTION") if collection else None
    wanted = set(wanted_areas)
    data, missing = {}, {}
    for row in reader:
        if len(row) <= i_v or _code(row[i_f]) != freq:
            continue
        area = _code(row[i_a])
        if area not in wanted:
            continue
        if i_c is not None and _code(row[i_c]) != collection:
            continue
        raw = row[i_v].strip()
        try:
            val = float(raw)
        except ValueError:
            val = float("nan")
        if raw == "" or val != val:
            missing[area] = missing.get(area, 0) + 1
            continue
        data.setdefault(area, []).append((row[i_t].strip(), val))
    return data, missing


def series_frame(pairs, value_col):
    """[(iso_date, value)] -> DataFrame(date datetime64[s], value) sorted, last duplicate wins."""
    if not pairs:
        return pd.DataFrame({"date": pd.Series([], dtype="datetime64[s]"),
                             value_col: pd.Series([], dtype="float64")})
    df = pd.DataFrame(pairs, columns=["date", value_col])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[s]")
    df[value_col] = df[value_col].astype("float64")
    df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return df


def yahoo_to_ccy_per_usd(values, inverted):
    """Convert a Yahoo price to currency-per-USD.  inverted=True: symbol is USD per currency."""
    arr = np.asarray(values, dtype="float64")
    if not inverted:
        return arr.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 1.0 / arr
    out[~np.isfinite(out)] = np.nan
    return out


def parse_yahoo_chart(payload, symbol, inverted=False):
    """Yahoo v8 chart JSON (dict) -> DataFrame(date, open, high, low, close, ccy_per_usd, symbol).

    Raw OHLC are kept exactly as Yahoo quotes them.  Date = Europe/London calendar date of the
    bar timestamp.  Rows with a null close are dropped; duplicate dates keep the last bar.
    """
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"yahoo error for {symbol}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"yahoo: empty result for {symbol}")
    res = results[0]
    ts = res.get("timestamp") or []
    quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
    cols = {}
    for k in ("open", "high", "low", "close"):
        v = quote.get(k) or []
        if len(v) != len(ts):
            raise ValueError(f"yahoo: {symbol} column {k} length {len(v)} != {len(ts)}")
        cols[k] = pd.array(v, dtype="Float64").to_numpy(dtype="float64", na_value=np.nan)
    dates = [dt.datetime.fromtimestamp(t, LONDON).date().isoformat() for t in ts]
    df = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates, dtype="object")).astype("datetime64[s]"),
                       **cols})
    df = df[np.isfinite(df["close"])]
    df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    df["ccy_per_usd"] = yahoo_to_ccy_per_usd(df["close"].to_numpy(), inverted)
    df["symbol"] = symbol
    return df


def parse_oecd_csv(text):
    """OECD SDMX csvfile -> {REF_AREA: DataFrame(date month-start, rate)} (monthly rows only)."""
    out = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        if row.get("FREQ") != "M":
            continue
        try:
            val = float(row.get("OBS_VALUE", ""))
        except ValueError:
            continue
        if val != val:
            continue
        out.setdefault(row["REF_AREA"], []).append((row["TIME_PERIOD"] + "-01", val))
    return {a: series_frame(p, "rate") for a, p in out.items()}


def gap_stats(dates, max_gap_days=5):
    """Data-quality facts on a date index.

    Returns dict: n_gaps (consecutive observations more than max_gap_days calendar days apart),
    longest_gap_days, longest_gap_from/to, missing_weekdays (Mon-Fri days between first and
    last date with no row), duplicates.
    """
    d = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates))).sort_values()
    out = {"n_gaps": 0, "longest_gap_days": 0, "longest_gap_from": None, "longest_gap_to": None,
           "missing_weekdays": 0, "duplicates": int(d.duplicated().sum())}
    d = d.unique()
    if len(d) < 2:
        return out
    diffs = np.diff(d.values).astype("timedelta64[D]").astype(int)
    out["n_gaps"] = int((diffs > max_gap_days).sum())
    j = int(diffs.argmax())
    out["longest_gap_days"] = int(diffs[j])
    out["longest_gap_from"] = str(d[j].date())
    out["longest_gap_to"] = str(d[j + 1].date())
    n_bdays = int(np.busday_count(d[0].date(), d[-1].date())) + (1 if d[-1].weekday() < 5 else 0)
    out["missing_weekdays"] = max(0, n_bdays - int((d.day_of_week < 5).sum()))
    return out


def value_sanity(values, jump_factor=1.5):
    """Sanity facts: n, min, max, non_positive, non_finite, n_jumps (adjacent ratio outside
    [1/jump_factor, jump_factor] -- flags unit breaks / bad ticks; not a return statistic)."""
    v = np.asarray(values, dtype="float64")
    fin = v[np.isfinite(v)]
    out = {"n": int(v.size), "non_finite": int(v.size - fin.size),
           "non_positive": int((fin <= 0).sum()),
           "min": float(fin.min()) if fin.size else None,
           "max": float(fin.max()) if fin.size else None, "n_jumps": 0}
    pos = fin[fin > 0]
    if pos.size > 1:
        r = pos[1:] / pos[:-1]
        out["n_jumps"] = int(((r > jump_factor) | (r < 1.0 / jump_factor)).sum())
    return out


def median_abs_rel_diff(a: pd.DataFrame, b: pd.DataFrame, col_a, col_b):
    """Median |a/b - 1| over common dates (a data-consistency number).  Returns (n_common, median)."""
    m = a[["date", col_a]].merge(b[["date", col_b]], on="date", how="inner")
    m = m[(m[col_a] > 0) & (m[col_b] > 0)]
    if m.empty:
        return 0, None
    return int(len(m)), float(np.median(np.abs(m[col_a].to_numpy() / m[col_b].to_numpy() - 1.0)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- io helpers

_last_request = [0.0]


def http_get(url, retries=4, backoff=2.0, dest=None):
    """GET with retries + exponential backoff and a global politeness delay.

    dest=None -> returns bytes; dest=path -> streams to path atomically and returns path."""
    last = None
    for attempt in range(retries):
        wait = MIN_SLEEP_S - (time.monotonic() - _last_request[0])
        if wait > 0:
            time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                if dest is None:
                    return resp.read()
                tmp = dest + ".tmp"
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                os.replace(tmp, dest)
                return dest
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (400, 401, 403, 404):       # not worth retrying
                break
        except Exception as e:  # noqa: BLE001 - network errors are varied
            last = e
        finally:
            _last_request[0] = time.monotonic()
        if attempt < retries - 1:
            time.sleep(backoff * (2 ** attempt))
    raise RuntimeError(f"GET failed after retries: {url} :: {last!r}")


def write_parquet_atomic(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_text_atomic(text, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _log(msg):
    print(f"[collect_fx {dt.datetime.now(dt.timezone.utc):%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------- collectors

def _bis_bulk(url, cache_dir, wanted_areas, collection):
    os.makedirs(cache_dir, exist_ok=True)
    zpath = os.path.join(cache_dir, os.path.basename(url))
    http_get(url, dest=zpath)
    with zipfile.ZipFile(zpath) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise RuntimeError(f"no csv inside {zpath}")
        with zf.open(names[0]) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            return parse_bis_flat(text, wanted_areas, "D", collection)


def _collect_bis(kind, out, results, errors):
    """kind: 'spot_bis' or 'policy_rate'."""
    if kind == "spot_bis":
        bulk, api, col, coll = URL_BIS_XRU_BULK, URL_BIS_XRU_API, "ccy_per_usd", "A"
        targets = {c: BIS_AREA[c] for c in UNIVERSE}
    else:
        bulk, api, col, coll = URL_BIS_CBPOL_BULK, URL_BIS_CBPOL_API, "rate", None
        targets = {c: BIS_AREA[c] for c in ["USD"] + UNIVERSE}
    targets[LEGACY_EUR_NAME] = LEGACY_EUR_AREA
    data, missing, used = {}, {}, bulk
    try:
        _log(f"{kind}: bulk {bulk}")
        data, missing = _bis_bulk(bulk, os.path.join(out, "_cache"), set(targets.values()), coll)
    except Exception as e:  # noqa: BLE001
        _log(f"{kind}: bulk failed ({e!r}); falling back to per-area API")
        used = api
        for name, area in targets.items():
            ccy = "EUR" if name == LEGACY_EUR_NAME else name
            try:
                txt = http_get(api.format(area=area, ccy=ccy)).decode("utf-8", "replace")
                d, m = parse_bis_flat(io.StringIO(txt), {area}, "D", coll)
                data.update(d)
                missing.update(m)
            except Exception as e2:  # noqa: BLE001
                errors[f"{kind}/{name}"] = repr(e2)
    for name, area in targets.items():
        rel = f"{kind}/{name}.parquet"
        if f"{kind}/{name}" in errors:
            continue
        try:
            pairs = data.get(area)
            if not pairs:
                raise RuntimeError(f"no daily rows for BIS area {area}")
            df = series_frame(pairs, col)
            write_parquet_atomic(df, os.path.join(out, rel))
            results[rel] = {"source": used, "bis_area": area,
                            "dropped_missing_rows": int(missing.get(area, 0))}
        except Exception as e:  # noqa: BLE001
            errors[f"{kind}/{name}"] = repr(e)
            _log(f"{kind}/{name}: FAILED {e!r}")
    return used


def _collect_yahoo(out, results, errors):
    period2 = int(time.time()) + 86400
    for ccy in UNIVERSE:
        symbol, inverted = YAHOO_SYMBOL[ccy]
        url = URL_YAHOO.format(symbol=symbol, period2=period2)
        rel = f"spot_yahoo/{ccy}.parquet"
        try:
            payload = json.loads(http_get(url))
            df = parse_yahoo_chart(payload, symbol, inverted)
            if df.empty:
                raise RuntimeError("no rows")
            write_parquet_atomic(df, os.path.join(out, rel))
            results[rel] = {"source": url.split("?")[0], "symbol": symbol, "inverted": inverted}
        except Exception as e:  # noqa: BLE001
            errors[f"spot_yahoo/{ccy}"] = repr(e)
            _log(f"spot_yahoo/{ccy}: FAILED {e!r}")


def _collect_oecd(out, results, errors):
    areas = "+".join(sorted(set(OECD_AREA.values())))
    url = URL_OECD_IR3M.format(areas=areas)
    try:
        frames = parse_oecd_csv(http_get(url).decode("utf-8", "replace"))
    except Exception as e:  # noqa: BLE001
        for ccy in OECD_AREA:
            errors[f"ir3m/{ccy}"] = repr(e)
        _log(f"ir3m: FAILED {e!r}")
        return
    for ccy, area in OECD_AREA.items():
        rel = f"ir3m/{ccy}.parquet"
        try:
            df = frames.get(area)
            if df is None or df.empty:
                raise RuntimeError(f"no IR3TIB rows for OECD area {area}")
            write_parquet_atomic(df, os.path.join(out, rel))
            results[rel] = {"source": url, "oecd_area": area}
        except Exception as e:  # noqa: BLE001
            errors[f"ir3m/{ccy}"] = repr(e)


def build_manifest(out, results, errors, sources):
    files = {}
    for rel, extra in sorted(results.items()):
        path = os.path.join(out, rel)
        df = pd.read_parquet(path, columns=["date"])
        files[rel] = {"sha256": sha256_file(path), "rows": int(len(df)),
                      "first": str(df["date"].min().date()), "last": str(df["date"].max().date()),
                      **extra}
    return {
        "collected": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quote_convention": "ccy_per_usd = units of currency per 1 USD (higher = weaker currency)",
        "universe": {"g10": G10, "em": EM},
        "sources": sources,
        "files": files,
        "errors": errors,
    }


# --------------------------------------------------------------------------- QA report

CAVEATS = """\
## Caveats (documented, NOT fixed in the data)

General
- **BIS spot is not a tradable close.** WS_XRU daily = one reference observation per day
  ("average of observations through period"), mostly central-bank/ECB-style fixings, no time
  stamp. Yahoo `close` is an indicative vendor quote at the end of the Europe/London day.
  The two are different instants, so a non-zero BIS-vs-Yahoo difference is expected.
- **Yahoo FX is indicative, unaudited vendor data**: known bad ticks, stale/flat bars, bars on
  some weekends/holidays, and the last row may be an unfinished bar. Absurd single prints
  exist (e.g. CLP 5, TWD 1.8, IDR 888, COP 3.67 - see the jump list). SEK/NOK/IDR/COP have a
  ~7-month hole in 2003, BRL and TWD a ~19-month hole in 2004-2006. "bad OHLC" counts bars
  where open/close lie outside [low, high]. Jump and OHLC-consistency
  counts are in the tables below. Yahoo history starts 1996-2006 depending on the pair.
- **BIS history is back-cast into today's currency unit** (redenominations are already divided
  out by BIS), so very old values are tiny and carry few significant digits (e.g. TRY 3E-06 in
  the 1950s). Relative precision of early observations is poor.
- BIS bulk files are revised in place; MANIFEST.json sha256 will change between runs.
- Policy rate (WS_CBPOL) is calendar-daily (weekends included) for some countries and
  business-daily for others after dropping rows BIS marks missing. JPY has NO value from
  2001-03-19 to 2006-03-08 (quantitative-easing period without a rate target). Extreme values
  are in the source (BRL up to 790,799% in the hyperinflation years, SEK 500% in 1992-09,
  NZD >100% and AUD 85% in the 1980s cash-rate series). The EUR series is the main refinancing
  rate (floor 0), not the deposit facility rate. The instrument that BIS calls
  "policy rate" changes over time within one country (see BIS notes per country), and it is an
  announced/target rate, not a tradable deposit rate. BIS has no policy-rate series for SGD
  (MAS manages the exchange rate, not an interest rate) and TWD.
- OECD IR3TIB is monthly (monthly average), stored at month start; several series end early or
  start late (see table); not available for BRL, TRY, SGD, THB, PHP, TWD.

Euro legacy
- EUR did not exist before 1999-01-04. `spot_bis/EUR.parquet` (area XM) nevertheless starts in
  the 1970s: pre-1999 values are a BIS back-cast (synthetic euro / ECU-type proxy). Treat
  anything before 1999 as a proxy. `spot_bis/EUR_legacy_DE.parquet` is the Deutsche Mark history
  expressed in euro (DEM / 1.95583) - also a proxy, not a euro quote; from 1999 it equals EUR.
- `policy_rate/EUR.parquet` (area XM) starts 1999-01-01; `policy_rate/EUR_legacy_DE.parquet`
  is the Bundesbank rate to 1998-12-31. No euro-area 3-month rate exists before 1999 either
  (OECD EA20 series before 1999 is a synthetic aggregate).

Redenominations (BIS series are already rebased; Yahoo only starts after most of them)
- TRY: 2005-01-01, 1 new lira = 1,000,000 old lira (Yahoo TRY=X starts 2005-01-03).
- BRL: real introduced 1994-07-01 (after cruzeiro / cruzado / cruzeiro real, several cuts).
- MXN: 1993-01-01, 1 new peso = 1,000 old pesos.
- PLN: 1995-01-01, 1 new zloty = 10,000 old zloty.
- ILS: new shekel 1985-09-04 (1 = 1,000 old shekels; 1980 pound -> shekel 10:1).
- CLP: peso replaced escudo 1975 (before BIS daily history starts).
- Not redenominated but note: HUF forint since 1946; CZK starts 1993 (split of CSK); KRW won 1962.

Pegs / managed regimes (free-float carry or trend logic does not apply in these windows)
- Bretton Woods fixed parities for all G10 until 1971-73 (BIS history before that is a peg).
- GBP: ERM member 1990-10 to 1992-09. SEK: ECU peg 1991-05 to 1992-11; NOK: ECU peg 1990-10 to
  1992-12. CHF: EUR/CHF floor 1.20 from 2011-09-06 to 2015-01-15.
- AUD floated 1983-12; NZD floated 1985-03 (earlier values are managed/basket pegs).
- KRW: tightly managed until the free float of 1997-12. THB: basket peg until 1997-07-02.
  IDR: managed crawl until 1997-08-14. PHP: de-facto peg until 1997-07. MXN: crawling band
  until 1994-12-22. BRL: crawling peg 1994-07 to 1999-01-15. CZK: peg/band until 1997-05-27.
  PLN: crawling peg/band until 2000-04-12. HUF: crawling peg to 2001, +/-15% band to 2008-02.
  ILS: crawling band until 2005. CLP: band until 1999-09. COP: band until 1999-09-25.
  TRY: crawling peg 2000-01 to 2001-02-22. INR: managed; unified market rate from 1993-03.
  SGD: managed against an undisclosed basket (NEER band) throughout. TWD: heavily managed
  throughout. ZAR: dual (financial/commercial rand) system until 1995-03.
- Capital controls / non-deliverable markets (KRW, INR, IDR, PHP, TWD, BRL, CLP, COP, THB
  partly): onshore spot shown here is not what a foreign investor could trade; offshore NDF
  prices and implied yields differ from spot + onshore policy rate.
"""


def _fmt(x, nd=6):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def build_qa_report(out):
    """Read the collected parquet files and return the QA report (markdown). Data-quality only."""
    def load(kind, name):
        p = os.path.join(out, kind, f"{name}.parquet")
        return pd.read_parquet(p) if os.path.exists(p) else None

    L = ["# FX raw data QA report", "",
         f"Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC by `lab.macro.collect_fx`.",
         "Data-quality facts only: no returns, no performance, no ranking.", "",
         "Quote convention everywhere: `ccy_per_usd` = units of currency per 1 USD.", "",
         "Column legend: *gaps>5d* = consecutive observations more than 5 calendar days apart; "
         "*miss wkd* = Mon-Fri dates between first and last with no row; *jumps* = adjacent "
         "observations whose ratio is outside [1/1.5, 1.5] (unit break / bad tick flag); "
         "*<=0* = non-positive values.", ""]

    def spot_table(kind, col, names):
        L.extend([f"## {kind}", "",
                  "| ccy | first | last | rows | gaps>5d | longest gap | miss wkd | dup | <=0 | min | max | jumps |"
                  + (" bad OHLC | wkend rows |" if kind == "spot_yahoo" else ""),
                  "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"
                  + ("---:|---:|" if kind == "spot_yahoo" else "")])
        for n in names:
            df = load(kind, n)
            if df is None:
                L.append(f"| {n} | MISSING | | | | | | | | | | |" + (" | |" if kind == "spot_yahoo" else ""))
                continue
            g, s = gap_stats(df["date"]), value_sanity(df[col])
            lg = f"{g['longest_gap_days']}d ({g['longest_gap_from']} -> {g['longest_gap_to']})"
            row = (f"| {n} | {df['date'].min().date()} | {df['date'].max().date()} | {len(df)} | "
                   f"{g['n_gaps']} | {lg} | {g['missing_weekdays']} | {g['duplicates']} | "
                   f"{s['non_positive'] + s['non_finite']} | {_fmt(s['min'])} | {_fmt(s['max'])} | {s['n_jumps']} |")
            if kind == "spot_yahoo":
                o, h, lo, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
                bad = int(((h < lo) | (c > h * (1 + 1e-9)) | (c < lo * (1 - 1e-9))
                           | (o > h * (1 + 1e-9)) | (o < lo * (1 - 1e-9))).sum())
                row += f" {bad} | {int((df['date'].dt.day_of_week >= 5).sum())} |"
            L.append(row)
        L.append("")

    spot_table("spot_bis", "ccy_per_usd", UNIVERSE + [LEGACY_EUR_NAME])
    spot_table("spot_yahoo", "ccy_per_usd", UNIVERSE)

    L.extend(["## Dates of flagged jumps (adjacent ratio outside [1/1.5, 1.5])", "",
              "Listed so they can be inspected; nothing is corrected. `prev -> value`.", ""])
    any_jump = False
    for kind in ("spot_bis", "spot_yahoo"):
        for n in UNIVERSE:
            df = load(kind, n)
            if df is None or len(df) < 2:
                continue
            v = df["ccy_per_usd"].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                r = v[1:] / v[:-1]
            idx = np.nonzero((r > 1.5) | (r < 1 / 1.5))[0] + 1
            if len(idx):
                any_jump = True
                items = [f"{df['date'].iloc[i].date()} ({_fmt(float(v[i - 1]))} -> {_fmt(float(v[i]))})"
                         for i in idx[:12]]
                more = f" ... +{len(idx) - 12} more" if len(idx) > 12 else ""
                L.append(f"- `{kind}/{n}`: " + "; ".join(items) + more)
    if not any_jump:
        L.append("None.")
    L.append("")

    L.extend(["## BIS vs Yahoo consistency (overlap period)", "",
              "Median of |Yahoo ccy_per_usd / BIS ccy_per_usd - 1| over common dates; also the "
              "share of common dates where the two differ by more than 2% and 10%.", "",
              "| ccy | common dates | overlap first | overlap last | median abs rel diff | share >2% | share >10% |",
              "|---|---:|---|---|---:|---:|---:|"])
    PERIODS = [("<=2005", 0, 2005), ("2006-10", 2006, 2010), ("2011-15", 2011, 2015),
               ("2016-20", 2016, 2020), ("2021+", 2021, 9999)]
    by_period = {}
    for n in UNIVERSE:
        a, b = load("spot_yahoo", n), load("spot_bis", n)
        if a is None or b is None:
            L.append(f"| {n} | - | - | - | - | - | - |")
            continue
        m = a[["date", "ccy_per_usd"]].merge(b[["date", "ccy_per_usd"]], on="date", suffixes=("_y", "_b"))
        m = m[(m["ccy_per_usd_y"] > 0) & (m["ccy_per_usd_b"] > 0)]
        if m.empty:
            L.append(f"| {n} | 0 | - | - | - | - | - |")
            continue
        d = np.abs(m["ccy_per_usd_y"].to_numpy() / m["ccy_per_usd_b"].to_numpy() - 1.0)
        L.append(f"| {n} | {len(m)} | {m['date'].min().date()} | {m['date'].max().date()} | "
                 f"{np.median(d):.5f} | {(d > 0.02).mean():.4f} | {(d > 0.10).mean():.4f} |")
        yrs = m["date"].dt.year.to_numpy()
        for lab_, lo_, hi_ in PERIODS:
            sel = (yrs >= lo_) & (yrs <= hi_)
            by_period.setdefault(n, {})[lab_] = (int(sel.sum()), float(np.median(d[sel])) if sel.any() else None)
    L.extend(["", "Median abs rel diff by sub-period (same definition; shows where the two sources disagree):", "",
              "| ccy | " + " | ".join(p[0] for p in PERIODS) + " |", "|---|" + "---:|" * len(PERIODS)])
    for n in UNIVERSE:
        if n in by_period:
            L.append(f"| {n} | " + " | ".join(
                "-" if by_period[n][p[0]][1] is None else f"{by_period[n][p[0]][1]:.5f}" for p in PERIODS) + " |")
    L.append("")

    def rate_table(kind, names, title):
        L.extend([f"## {title}", "",
                  "| ccy | first | last | rows | gaps>5d | longest gap | dup | min | max | negative | >100 |",
                  "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|"])
        for n in names:
            df = load(kind, n)
            if df is None:
                L.append(f"| {n} | NO DATA | | | | | | | | | |")
                continue
            if kind == "ir3m":      # monthly: gap = more than 31 days between observations
                g = gap_stats(df["date"], max_gap_days=31)
            else:
                g = gap_stats(df["date"])
            v = df["rate"].to_numpy()
            lg = f"{g['longest_gap_days']}d ({g['longest_gap_from']} -> {g['longest_gap_to']})"
            L.append(f"| {n} | {df['date'].min().date()} | {df['date'].max().date()} | {len(df)} | "
                     f"{g['n_gaps']} | {lg} | {g['duplicates']} | {_fmt(float(np.nanmin(v)))} | "
                     f"{_fmt(float(np.nanmax(v)))} | {int((v < 0).sum())} | {int((v > 100).sum())} |")
        L.append("")

    rate_table("policy_rate", ["USD"] + UNIVERSE + [LEGACY_EUR_NAME],
               "policy_rate (BIS WS_CBPOL, % p.a., daily)")
    L.append("Negative policy rates are genuine for EUR/CHF/SEK/JPY in 2014-2022; values >100 are "
             "genuine high-inflation episodes (check per currency). For monthly ir3m, *gaps* = "
             "observations more than 31 days apart.\n")
    rate_table("ir3m", ["USD"] + UNIVERSE, "ir3m (OECD IR3TIB 3-month interbank, % p.a., monthly)")

    mpath = os.path.join(out, "MANIFEST.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            man = json.load(f)
        L.extend(["## Collection errors", ""])
        if man.get("errors"):
            L.extend(f"- `{k}`: {v}" for k, v in sorted(man["errors"].items()))
        else:
            L.append("None.")
        L.extend(["", "## Sources", ""])
        L.extend(f"- {k}: {v}" for k, v in man.get("sources", {}).items())
        L.append("")
    L.append(CAVEATS)
    return "\n".join(L)


# --------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--skip-yahoo", action="store_true")
    ap.add_argument("--skip-oecd", action="store_true")
    ap.add_argument("--qa-only", action="store_true", help="only rebuild QA_REPORT.md from existing files")
    ap.add_argument("--no-qa", action="store_true")
    args = ap.parse_args(argv)
    out = args.out
    os.makedirs(out, exist_ok=True)

    if args.qa_only:
        write_text_atomic(build_qa_report(out), os.path.join(out, "QA_REPORT.md"))
        _log("QA_REPORT.md rebuilt")
        return 0

    results, errors = {}, {}
    sources = {
        "spot_bis": _collect_bis("spot_bis", out, results, errors),
        "policy_rate": _collect_bis("policy_rate", out, results, errors),
    }
    if not args.skip_yahoo:
        _collect_yahoo(out, results, errors)
        sources["spot_yahoo"] = URL_YAHOO.replace("{period2}", "<now>")
    if not args.skip_oecd:
        _collect_oecd(out, results, errors)
        sources["ir3m"] = URL_OECD_IR3M.format(areas="<areas>")

    manifest = build_manifest(out, results, errors, sources)
    write_text_atomic(json.dumps(manifest, indent=1, sort_keys=True) + "\n",
                      os.path.join(out, "MANIFEST.json"))
    if not args.no_qa:
        write_text_atomic(build_qa_report(out), os.path.join(out, "QA_REPORT.md"))

    required = [f"spot_bis/{c}" for c in G10] + [f"policy_rate/{c}" for c in ["USD"] + G10]
    if not args.skip_yahoo:
        required += [f"spot_yahoo/{c}" for c in G10]
    g10_failed = sorted(k for k in required if k in errors)
    _log(f"files written: {len(results)}; errors: {len(errors)}; G10 failures: {g10_failed or 'none'}")
    for k, v in sorted(errors.items()):
        _log(f"  error {k}: {v}")
    return 1 if g10_failed else 0


if __name__ == "__main__":
    sys.exit(main())
