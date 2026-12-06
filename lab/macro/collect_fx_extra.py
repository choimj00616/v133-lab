"""Extra free macro "ingredients" for the FX lab (raw layer, no performance code).

CLI
---
    python -m lab.macro.collect_fx_extra [--out /opt/v133_lab/lab_data_macro/raw/fx_extra]
                                         [--only equity,global,...] [--qa-only] [--no-qa]

Areas: USD + the 26 currencies of ``lab.macro.collect_fx.UNIVERSE`` (27 areas).  Files are
named by currency code.  EUR = euro area (BIS ``XM``, OECD ``EA20`` / ``EA``); where a euro-area
series does not exist Germany is used and the file/manifest says so.

Outputs (all under --out).  ``date`` = daily calendar date, ``period`` = first day of the
reference month / quarter (the label is the REFERENCE period, never the publication date).

    equity/<CCY>.parquet            date, close
        Main local-currency equity index, Yahoo chart API, daily close.  For each currency the
        candidates in EQUITY_CANDIDATES are tried in order and the one with the EARLIEST first
        date (and >= MIN_DAILY_ROWS rows) is kept; the ticker is recorded in MANIFEST.json.
        No USD ETF is ever substituted: a currency without a usable local daily index is an error.
    equity/EUR_STOXX50E.parquet     extra: euro-area index (EUR.parquet itself is the German DAX).
    equity_lowfreq/<CCY>.parquet    date, close   (extra)
        Only for currencies whose Yahoo index has no daily history: Yahoo ``range=max`` bars
        (monthly or quarterly; granularity in the manifest).
    global/<NAME>.parquet           date, close
        ^VIX ^GSPC ^TNX ^IRX ^FVX ^TYX GC=F CL=F HG=F ^SPGSCI DX-Y.NYB (see GLOBAL_SYMBOLS).
    cpi/<CCY>.parquet               period, value
        BIS WS_LONG_CPI, monthly, unit 628 = INDEX LEVEL (2010 = 100).  EUR = XM;
        extra ``EUR_legacy_DE`` = Germany.
    yield10/<CCY>.parquet           period, value
        OECD DSD_STES@DF_FINMARK measure IRLT (long-term, ~10y government bond yield),
        monthly, percent per annum.  EUR = EA20; extra ``EUR_DE`` = Germany.
    reer/<CCY>.parquet              period, reer, neer
        BIS WS_EER monthly, BROAD basket (64 economies): reer = real (CPI based), neer = nominal.
        Index 2020 = 100; HIGHER = STRONGER currency (opposite sign to ``ccy_per_usd``).
    reer_narrow/<CCY>.parquet       period, reer, neer   (extra; narrow basket, from 1964)
    neer_daily/<CCY>.parquet        date, neer           (extra; BIS daily nominal broad)
    share_price_oecd/<CCY>.parquet  period, value        (extra; OECD FINMARK measure SHARE,
                                                          monthly share-price index 2015 = 100)
    credit_gdp/<CCY>.parquet        period, private_nonfin_pct_gdp, gov_pct_gdp   (extra)
        BIS WS_TC quarterly, % of GDP: credit to the private non-financial sector from all
        sectors at market value, and general-government credit at nominal value.
    current_account_gdp/<CCY>.parquet   period, value    (extra)
        OECD DSD_BOP@DF_BOP: current-account balance, % of GDP, quarterly, seasonally adjusted.
    _cache/          downloaded BIS zip files (overwritten each run)
    MANIFEST.json    sha256 / rows / first / last / source per file, ``collected``, errors
    QA_REPORT.md     coverage and data-quality tables

This module computes DATA-QUALITY facts only (coverage, gaps, duplicates, absurd values).
It contains no return, performance or ranking statistics, and none must be added here.

Exit code: 0 unless, in some dataset, more than half of the expected series failed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import os
import sys
import time
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from lab.macro.collect_fx import (BIS_AREA, UNIVERSE, _code, http_get, sha256_file,
                                  write_parquet_atomic, write_text_atomic)

DEFAULT_OUT = "/opt/v133_lab/lab_data_macro/raw/fx_extra"
CCYS = ["USD"] + list(UNIVERSE)            # 27 areas
MIN_DAILY_ROWS = 250
YAHOO_PERIOD1 = -2208988800                # 1900-01-01: Yahoo returns pre-1970 rows only if asked

URL_YAHOO = ("https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
             "?period1={period1}&period2={period2}&interval=1d")
URL_YAHOO_MAX = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=max&interval=1mo"
URL_BIS_BULK = "https://data.bis.org/static/bulk/{flow}_csv_flat.zip"
URL_OECD_FINMARK = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK,/"
                    "{areas}.M.IRLT+SHARE......?format=csvfile")
URL_OECD_BOP = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_BOP@DF_BOP,/"
                "{areas}.WXD.CA.B.T.Q.PT_B1GQ.Y?format=csvfile")

# Candidates per currency, tried in order; the earliest-starting usable one is kept.
EQUITY_CANDIDATES = {
    "USD": ["^GSPC"],
    "EUR": ["^GDAXI", "^STOXX50E"],      # DAX (Germany, a total-return index) is far longer
    "JPY": ["^N225"],
    "GBP": ["^FTSE"],
    "CHF": ["^SSMI"],
    "CAD": ["^GSPTSE"],
    "AUD": ["^AORD", "^AXJO"],
    "NZD": ["^NZ50"],
    "SEK": ["^OMX", "^OMXSPI"],
    "NOK": ["OBX.OL", "OSEBX.OL"],
    "KRW": ["^KS11"],
    "MXN": ["^MXX"],
    "ZAR": ["^J200.JO", "^J203.JO"],
    "BRL": ["^BVSP"],
    "TRY": ["XU100.IS"],
    "PLN": ["WIG20.WA", "WIG.WA"],
    "HUF": ["^BUX.BD"],
    "CZK": ["FPXAA.PR"],
    "SGD": ["^STI"],
    "INR": ["^BSESN", "^NSEI"],
    "ILS": ["^TA125.TA"],
    "CLP": ["^IPSA"],
    "COP": ["^SPCOSLCP"],
    "THB": ["^SET.BK"],
    "IDR": ["^JKSE"],
    "PHP": ["PSEI.PS"],
    "TWD": ["^TWII"],
}
EQUITY_EXTRA = {"EUR_STOXX50E": "^STOXX50E"}
EQUITY_NOTES = {
    "^GDAXI": "German DAX used for EUR (no long euro-area index on Yahoo); DAX is a TOTAL-RETURN "
              "(performance) index, unlike most others here which are price indices",
    "^NZ50": "S&P/NZX 50 GROSS (total-return) index",
    "OBX.OL": "OBX TOTAL-RETURN index (25 stocks)",
    "OSEBX.OL": "Oslo Bors Benchmark GROSS index",
    "^J200.JO": "FTSE/JSE Top 40 (not the All Share, whose Yahoo history only starts 2012)",
    "^AORD": "All Ordinaries (longer Yahoo history than S&P/ASX 200)",
    "^BSESN": "BSE Sensex (longer Yahoo history than Nifty 50)",
}
GLOBAL_SYMBOLS = {            # file name -> (yahoo symbol, description)
    "VIX": ("^VIX", "CBOE volatility index"),
    "GSPC": ("^GSPC", "S&P 500 price index"),
    "TNX": ("^TNX", "US 10-year Treasury yield, percent"),
    "IRX": ("^IRX", "US 13-week T-bill discount rate, percent"),
    "FVX": ("^FVX", "US 5-year Treasury yield, percent"),
    "TYX": ("^TYX", "US 30-year Treasury yield, percent"),
    "GC_F": ("GC=F", "gold front-month future (continuous, unadjusted rolls), USD/oz"),
    "CL_F": ("CL=F", "WTI crude front-month future (continuous, unadjusted rolls), USD/bbl"),
    "HG_F": ("HG=F", "copper front-month future (continuous, unadjusted rolls), USD/lb"),
    "SPGSCI": ("^SPGSCI", "S&P GSCI commodity index (spot/price version as quoted by Yahoo)"),
    "DXY": ("DX-Y.NYB", "ICE US dollar index"),
}

# currency -> OECD reference area for FINMARK (ISO-3; EA20 = euro area) and BOP (EA)
OECD_AREA = {
    "USD": "USA", "EUR": "EA20", "JPY": "JPN", "GBP": "GBR", "CHF": "CHE", "CAD": "CAN",
    "AUD": "AUS", "NZD": "NZL", "SEK": "SWE", "NOK": "NOR", "KRW": "KOR", "MXN": "MEX",
    "ZAR": "ZAF", "BRL": "BRA", "TRY": "TUR", "PLN": "POL", "HUF": "HUN", "CZK": "CZE",
    "SGD": "SGP", "INR": "IND", "ILS": "ISR", "CLP": "CHL", "COP": "COL", "THB": "THA",
    "IDR": "IDN", "PHP": "PHL", "TWD": "TWN",
}
OECD_BOP_AREA = dict(OECD_AREA, EUR="EA")
LEGACY_DE = "EUR_legacy_DE"       # BIS Germany extra
OECD_DE = "EUR_DE"                # OECD Germany extra

DATASETS = ["equity", "global", "cpi", "yield10", "reer", "share_price_oecd", "credit_gdp",
            "current_account_gdp"]
# datasets whose failures count toward the exit code -> expected series names
EXPECTED = {
    "equity": CCYS, "global": list(GLOBAL_SYMBOLS), "cpi": CCYS, "yield10": CCYS, "reer": CCYS,
    "reer_narrow": [], "neer_daily": CCYS, "share_price_oecd": CCYS, "credit_gdp": CCYS,
    "current_account_gdp": CCYS, "equity_lowfreq": [],
}


# --------------------------------------------------------------------------- pure helpers

def period_to_date(p):
    """'2024-03' -> '2024-03-01'; '2024-Q2' -> '2024-04-01'; '2024' -> '2024-01-01';
    '2024-03-15' unchanged.  Raises ValueError on anything else."""
    p = p.strip()
    if len(p) == 10 and p[4] == "-" and p[7] == "-":
        dt.date.fromisoformat(p)
        return p
    if len(p) == 7 and p[4] == "-" and p[5] == "Q" and p[6] in "1234":
        return f"{int(p[:4]):04d}-{(int(p[6]) - 1) * 3 + 1:02d}-01"
    if len(p) == 7 and p[4] == "-" and p[5:].isdigit() and 1 <= int(p[5:]) <= 12:
        return f"{int(p[:4]):04d}-{p[5:]}-01"
    if len(p) == 4 and p.isdigit():
        return f"{p}-01-01"
    raise ValueError(f"unrecognised period {p!r}")


def series_frame(pairs, value_col, key="period"):
    """[(period_or_date string, value)] -> DataFrame(key datetime64[s], value_col float64),
    sorted, duplicate keys keep the last row."""
    if not pairs:
        return pd.DataFrame({key: pd.Series([], dtype="datetime64[s]"),
                             value_col: pd.Series([], dtype="float64")})
    df = pd.DataFrame({key: [period_to_date(p) for p, _ in pairs],
                       value_col: [float(v) for _, v in pairs]})
    df[key] = pd.to_datetime(df[key]).astype("datetime64[s]")
    return df.drop_duplicates(key, keep="last").sort_values(key).reset_index(drop=True)


def merge_columns(frames, key="period"):
    """{col: DataFrame(key, col)} -> one outer-joined DataFrame(key, *cols) sorted by key.
    Empty / None frames give an all-NaN column."""
    out = None
    for col, df in frames.items():
        if df is None or df.empty:
            continue
        out = df if out is None else out.merge(df, on=key, how="outer")
    if out is None:
        return pd.DataFrame({key: pd.Series([], dtype="datetime64[s]"),
                             **{c: pd.Series([], dtype="float64") for c in frames}})
    for col in frames:
        if col not in out.columns:
            out[col] = np.nan
    out[key] = out[key].astype("datetime64[s]")
    return out[[key] + list(frames)].sort_values(key).reset_index(drop=True)


def parse_bis_keyed(lines, area_col, wanted_areas, filters, key_cols=()):
    """Generic BIS flat-CSV parser ('CODE: label' bulk style or plain-code API style).

    filters: {column: set of allowed codes};  key_cols: extra columns that distinguish series.
    Returns ({(area, *key codes): [(TIME_PERIOD, float), ...]}, n_missing_values_dropped)."""
    reader = csv.reader(lines)
    try:
        header = [_code(h) for h in next(reader)]
    except StopIteration:
        return {}, 0
    idx = {h: i for i, h in enumerate(header)}
    need = [area_col, "TIME_PERIOD", "OBS_VALUE", *filters, *key_cols]
    for n in need:
        if n not in idx:
            raise ValueError(f"BIS csv: column {n} missing (header={header[:14]})")
    i_a, i_t, i_v = idx[area_col], idx["TIME_PERIOD"], idx["OBS_VALUE"]
    flt = [(idx[c], set(v)) for c, v in filters.items()]
    i_k = [idx[c] for c in key_cols]
    wanted = set(wanted_areas)
    width = max(idx[n] for n in need)
    data, dropped = {}, 0
    for row in reader:
        if len(row) <= width:
            continue
        area = _code(row[i_a])
        if area not in wanted:
            continue
        if any(_code(row[i]) not in ok for i, ok in flt):
            continue
        raw = row[i_v].strip()
        try:
            val = float(raw)
        except ValueError:
            val = float("nan")
        if raw == "" or val != val:
            dropped += 1
            continue
        data.setdefault((area, *(_code(row[i]) for i in i_k)), []).append((row[i_t].strip(), val))
    return data, dropped


def parse_oecd_keyed(text, key_cols=("MEASURE",), freq=None):
    """OECD SDMX csvfile -> {(REF_AREA, *key values): [(TIME_PERIOD, float), ...]}.
    Rows with an empty / non-numeric value are skipped; freq (e.g. 'M') filters FREQ."""
    out = {}
    for row in csv.DictReader(io.StringIO(text)):
        if freq is not None and row.get("FREQ") != freq:
            continue
        try:
            val = float(row.get("OBS_VALUE", ""))
        except (TypeError, ValueError):
            continue
        if val != val:
            continue
        out.setdefault((row["REF_AREA"], *(row[k] for k in key_cols)), []).append(
            (row["TIME_PERIOD"], val))
    return out


def parse_yahoo_close(payload, symbol):
    """Yahoo v8 chart JSON -> (DataFrame(date, close), meta dict).

    ``date`` is the calendar date of the bar in the EXCHANGE time zone.  Null closes are dropped,
    duplicate dates keep the last bar.  meta: currency, tz, name, granularity."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"yahoo error for {symbol}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"yahoo: empty result for {symbol}")
    res = results[0]
    m = res.get("meta") or {}
    meta = {"currency": m.get("currency"), "tz": m.get("exchangeTimezoneName") or "UTC",
            "name": m.get("longName") or m.get("shortName"),
            "granularity": m.get("dataGranularity")}
    ts = res.get("timestamp") or []
    close = (((res.get("indicators") or {}).get("quote") or [{}])[0].get("close")) or []
    if len(close) != len(ts):
        raise ValueError(f"yahoo: {symbol} close length {len(close)} != {len(ts)}")
    tz = ZoneInfo(meta["tz"])
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
    rows = [((epoch + dt.timedelta(seconds=int(t))).astimezone(tz).date().isoformat(), float(c))
            for t, c in zip(ts, close) if c is not None and c == c]
    df = series_frame(rows, "close", key="date")
    return df, meta


def pick_longest(candidates, min_rows=MIN_DAILY_ROWS):
    """candidates: [(symbol, DataFrame-or-None)] in preference order.  Returns the symbol whose
    frame has >= min_rows rows and the earliest first date (ties: earlier in the list), or None."""
    best, best_first = None, None
    for sym, df in candidates:
        if df is None or len(df) < min_rows:
            continue
        first = df.iloc[0, 0]
        if best is None or first < best_first:
            best, best_first = sym, first
    return best


def missing_periods(periods, months_step):
    """Number of expected-but-absent periods between first and last (months_step 1 = monthly,
    3 = quarterly), plus the first absent one (ISO date) or None."""
    d = pd.DatetimeIndex(pd.to_datetime(pd.Series(periods))).unique().sort_values()
    if len(d) < 2:
        return 0, None
    idx = (d.year * 12 + d.month - 1).to_numpy()
    have = set(idx.tolist())
    absent = [i for i in range(int(idx[0]), int(idx[-1]) + 1, months_step) if i not in have]
    first = f"{absent[0] // 12:04d}-{absent[0] % 12 + 1:02d}-01" if absent else None
    return len(absent), first


def daily_gap_facts(dates, max_gap_days=10):
    """(n gaps > max_gap_days calendar days, longest gap days, 'from -> to' of the longest)."""
    d = pd.DatetimeIndex(pd.to_datetime(pd.Series(dates))).unique().sort_values()
    if len(d) < 2:
        return 0, 0, "-"
    diffs = np.diff(d.values).astype("timedelta64[D]").astype(int)
    j = int(diffs.argmax())
    return int((diffs > max_gap_days).sum()), int(diffs[j]), f"{d[j].date()} -> {d[j + 1].date()}"


def level_facts(values, jump_factor=1.5):
    """Sanity facts for a level series: min, max, non_finite, non_positive, n_jumps (adjacent
    ratio outside [1/jump_factor, jump_factor]: unit break / bad print flag, not a return
    statistic), longest_flat (longest run of identical consecutive values)."""
    v = np.asarray(values, dtype="float64")
    fin = v[np.isfinite(v)]
    out = {"min": float(fin.min()) if fin.size else None,
           "max": float(fin.max()) if fin.size else None,
           "non_finite": int(v.size - fin.size), "non_positive": int((fin <= 0).sum()),
           "n_jumps": 0, "longest_flat": int(min(fin.size, 1))}
    pos = fin[fin > 0]
    if pos.size > 1:
        r = pos[1:] / pos[:-1]
        out["n_jumps"] = int(((r > jump_factor) | (r < 1.0 / jump_factor)).sum())
    if fin.size > 1:
        run = best = 1
        same = fin[1:] == fin[:-1]
        for s in same:
            run = run + 1 if s else 1
            best = max(best, run)
        out["longest_flat"] = int(best)
    return out


def dataset_failed(n_expected, n_errors):
    """True if MORE than half of a dataset's expected series failed."""
    return n_expected > 0 and n_errors * 2 > n_expected


# --------------------------------------------------------------------------- io

def _log(msg):
    print(f"[collect_fx_extra {dt.datetime.now(dt.timezone.utc):%H:%M:%S}] {msg}", flush=True)


def _yahoo(symbol, lowfreq=False):
    if lowfreq:
        url = URL_YAHOO_MAX.format(symbol=symbol)
    else:
        url = URL_YAHOO.format(symbol=symbol, period1=YAHOO_PERIOD1,
                               period2=int(time.time()) + 86400)
    df, meta = parse_yahoo_close(json.loads(http_get(url)), symbol)
    return df, meta, url.split("&period2")[0]


def _open_bis(flow, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    url = URL_BIS_BULK.format(flow=flow)
    zpath = os.path.join(cache_dir, os.path.basename(url))
    http_get(url, dest=zpath)
    zf = zipfile.ZipFile(zpath)
    names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    if not names:
        raise RuntimeError(f"no csv inside {zpath}")
    return io.TextIOWrapper(zf.open(names[0]), encoding="utf-8", newline=""), url


def _save(out, rel, df, results, **extra):
    if df is None or df.empty:
        raise RuntimeError("no rows")
    write_parquet_atomic(df, os.path.join(out, rel))
    results[rel] = extra


# --------------------------------------------------------------------------- collectors

def collect_equity(out, results, errors):
    for ccy in CCYS:
        tried, fails = [], {}
        for sym in EQUITY_CANDIDATES[ccy]:
            try:
                df, meta, url = _yahoo(sym)
                tried.append((sym, df, meta, url))
                if len(df) < MIN_DAILY_ROWS:
                    fails[sym] = f"only {len(df)} daily row(s)"
            except Exception as e:  # noqa: BLE001
                fails[sym] = repr(e)[-160:]
        best = pick_longest([(s, d) for s, d, _, _ in tried])
        if best is None:
            errors[f"equity/{ccy}"] = f"no usable local daily index on Yahoo: {fails}"
            _log(f"equity/{ccy}: FAILED {fails}")
            # low-frequency fallback kept in a separate, clearly named dataset
            for sym in EQUITY_CANDIDATES[ccy]:
                try:
                    df, meta, url = _yahoo(sym, lowfreq=True)
                    if len(df) >= 24:
                        _save(out, f"equity_lowfreq/{ccy}.parquet", df, results, source=url,
                              ticker=sym, key="date", granularity=meta["granularity"],
                              yahoo_name=meta["name"], yahoo_currency=meta["currency"])
                        break
                except Exception:  # noqa: BLE001
                    pass
            continue
        sym, df, meta, url = next(t for t in tried if t[0] == best)
        try:
            _save(out, f"equity/{ccy}.parquet", df, results, source=url, ticker=sym, key="date",
                  yahoo_name=meta["name"], yahoo_currency=meta["currency"],
                  note=EQUITY_NOTES.get(sym, ""),
                  candidates_tried={s: (f"{len(d)} rows from {d['date'].min().date()}"
                                        if len(d) else "0 rows") for s, d, _, _ in tried} | fails)
        except Exception as e:  # noqa: BLE001
            errors[f"equity/{ccy}"] = repr(e)
    for name, sym in EQUITY_EXTRA.items():
        try:
            df, meta, url = _yahoo(sym)
            _save(out, f"equity/{name}.parquet", df, results, source=url, ticker=sym, key="date",
                  yahoo_name=meta["name"], yahoo_currency=meta["currency"], note="extra")
        except Exception as e:  # noqa: BLE001
            errors[f"equity/{name}"] = repr(e)[-200:]


def collect_global(out, results, errors):
    for name, (sym, desc) in GLOBAL_SYMBOLS.items():
        try:
            df, meta, url = _yahoo(sym)
            if len(df) < MIN_DAILY_ROWS:
                raise RuntimeError(f"only {len(df)} daily row(s)")
            _save(out, f"global/{name}.parquet", df, results, source=url, ticker=sym, key="date",
                  yahoo_name=meta["name"], yahoo_currency=meta["currency"], note=desc)
        except Exception as e:  # noqa: BLE001
            errors[f"global/{name}"] = repr(e)[-200:]
            _log(f"global/{name}: FAILED {e!r}")


def _bis_targets(legacy_name=None):
    t = {c: BIS_AREA[c] for c in CCYS}
    if legacy_name:
        t[legacy_name] = "DE"
    return t


def collect_cpi(out, results, errors):
    targets = _bis_targets(LEGACY_DE)
    try:
        fh, url = _open_bis("WS_LONG_CPI", os.path.join(out, "_cache"))
        data, _ = parse_bis_keyed(fh, "REF_AREA", set(targets.values()),
                                  {"FREQ": {"M"}, "UNIT_MEASURE": {"628"}})
    except Exception as e:  # noqa: BLE001
        for n in targets:
            errors[f"cpi/{n}"] = repr(e)[-200:]
        return
    for name, area in targets.items():
        try:
            _save(out, f"cpi/{name}.parquet", series_frame(data.get((area,), []), "value"),
                  results, source=url, bis_area=area, key="period",
                  unit="index level, 2010 = 100 (BIS unit 628)")
        except Exception as e:  # noqa: BLE001
            errors[f"cpi/{name}"] = f"BIS WS_LONG_CPI area {area}: {e!r}"


def collect_eer(out, results, errors):
    targets = _bis_targets()
    try:
        fh, url = _open_bis("WS_EER", os.path.join(out, "_cache"))
        data, _ = parse_bis_keyed(fh, "REF_AREA", set(targets.values()),
                                  {"FREQ": {"M", "D"}}, ("FREQ", "EER_TYPE", "EER_BASKET"))
    except Exception as e:  # noqa: BLE001
        for n in targets:
            errors[f"reer/{n}"] = repr(e)[-200:]
            errors[f"neer_daily/{n}"] = repr(e)[-200:]
        return
    unit = "index, 2020 = 100; higher = stronger currency"
    for name, area in targets.items():
        g = lambda f, t, b, col: series_frame(data.get((area, f, t, b), []), col)  # noqa: E731
        try:
            r, n = g("M", "R", "B", "reer"), g("M", "N", "B", "neer")
            if r.empty:
                raise RuntimeError("no monthly real broad series")
            _save(out, f"reer/{name}.parquet", merge_columns({"reer": r, "neer": n}), results,
                  source=url, bis_area=area, key="period", unit=unit, basket="broad (64 economies)")
        except Exception as e:  # noqa: BLE001
            errors[f"reer/{name}"] = f"BIS WS_EER area {area}: {e!r}"
        try:
            r, n = g("M", "R", "N", "reer"), g("M", "N", "N", "neer")
            if not (r.empty and n.empty):       # optional: narrow basket exists for ~13 areas
                _save(out, f"reer_narrow/{name}.parquet", merge_columns({"reer": r, "neer": n}),
                      results, source=url, bis_area=area, key="period", unit=unit,
                      basket="narrow (27 economies)")
        except Exception as e:  # noqa: BLE001
            errors[f"reer_narrow/{name}"] = repr(e)
        try:
            d = series_frame(data.get((area, "D", "N", "B"), []), "neer", key="date")
            _save(out, f"neer_daily/{name}.parquet", d, results, source=url, bis_area=area,
                  key="date", unit=unit, basket="broad (64 economies)")
        except Exception as e:  # noqa: BLE001
            errors[f"neer_daily/{name}"] = f"BIS WS_EER area {area}: {e!r}"


def collect_credit(out, results, errors):
    targets = _bis_targets()
    try:
        fh, url = _open_bis("WS_TC", os.path.join(out, "_cache"))
        data, _ = parse_bis_keyed(
            fh, "BORROWERS_CTY", set(targets.values()),
            {"FREQ": {"Q"}, "TC_LENDERS": {"A"}, "UNIT_TYPE": {"770"}, "TC_ADJUST": {"A"},
             "TC_BORROWERS": {"P", "G"}, "VALUATION": {"M", "N"}},
            ("TC_BORROWERS", "VALUATION"))
    except Exception as e:  # noqa: BLE001
        for n in targets:
            errors[f"credit_gdp/{n}"] = repr(e)[-200:]
        return
    for name, area in targets.items():
        try:
            p = series_frame(data.get((area, "P", "M"), []), "private_nonfin_pct_gdp")
            g = series_frame(data.get((area, "G", "N"), []), "gov_pct_gdp")
            _save(out, f"credit_gdp/{name}.parquet",
                  merge_columns({"private_nonfin_pct_gdp": p, "gov_pct_gdp": g}), results,
                  source=url, bis_area=area, key="period", unit="percent of GDP, end of quarter")
        except Exception as e:  # noqa: BLE001
            errors[f"credit_gdp/{name}"] = f"BIS WS_TC area {area}: {e!r}"


def collect_oecd_finmark(out, results, errors):
    targets = dict(OECD_AREA)
    targets[OECD_DE] = "DEU"
    url = URL_OECD_FINMARK.format(areas="+".join(sorted(set(targets.values()))))
    try:
        data = parse_oecd_keyed(http_get(url).decode("utf-8", "replace"), ("MEASURE",), freq="M")
    except Exception as e:  # noqa: BLE001
        for n in targets:
            errors[f"yield10/{n}"] = repr(e)[-200:]
            errors[f"share_price_oecd/{n}"] = repr(e)[-200:]
        return
    for kind, measure, unit in (("yield10", "IRLT", "percent per annum"),
                                ("share_price_oecd", "SHARE", "index, 2015 = 100")):
        for name, area in targets.items():
            try:
                _save(out, f"{kind}/{name}.parquet",
                      series_frame(data.get((area, measure), []), "value"), results,
                      source=url, oecd_area=area, measure=measure, key="period", unit=unit)
            except Exception as e:  # noqa: BLE001
                errors[f"{kind}/{name}"] = f"OECD FINMARK {measure} area {area}: {e!r}"


def collect_oecd_bop(out, results, errors):
    url = URL_OECD_BOP.format(areas="+".join(sorted(set(OECD_BOP_AREA.values()))))
    try:
        data = parse_oecd_keyed(http_get(url).decode("utf-8", "replace"), (), freq="Q")
    except Exception as e:  # noqa: BLE001
        for n in OECD_BOP_AREA:
            errors[f"current_account_gdp/{n}"] = repr(e)[-200:]
        return
    for name, area in OECD_BOP_AREA.items():
        try:
            _save(out, f"current_account_gdp/{name}.parquet",
                  series_frame(data.get((area,), []), "value"), results, source=url,
                  oecd_area=area, key="period",
                  unit="current-account balance, percent of GDP, seasonally adjusted")
        except Exception as e:  # noqa: BLE001
            errors[f"current_account_gdp/{name}"] = f"OECD BOP area {area}: {e!r}"


COLLECTORS = {
    "equity": collect_equity, "global": collect_global, "cpi": collect_cpi,
    "yield10": collect_oecd_finmark, "share_price_oecd": None,     # same request as yield10
    "reer": collect_eer, "credit_gdp": collect_credit, "current_account_gdp": collect_oecd_bop,
}


def build_manifest(out, results, errors):
    files = {}
    for rel, extra in sorted(results.items()):
        path = os.path.join(out, rel)
        key = extra.get("key", "period")
        df = pd.read_parquet(path, columns=[key])
        files[rel] = {"sha256": sha256_file(path), "rows": int(len(df)),
                      "first": str(df[key].min().date()), "last": str(df[key].max().date()),
                      **extra}
    return {"collected": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "areas": CCYS, "files": files, "errors": dict(sorted(errors.items())),
            "conventions": {
                "date": "daily calendar date (Yahoo: exchange time zone)",
                "period": "first day of the REFERENCE month/quarter, not the publication date",
                "reer/neer": "index 2020=100, higher = stronger currency"}}


# --------------------------------------------------------------------------- QA report

CAVEATS = """\
## Publication lag and period convention (monthly / quarterly data)

In every monthly/quarterly file `period` is the first day of the REFERENCE month/quarter.
Nothing is lagged in the raw files. All of these sources are **latest-vintage** downloads
(revised history, not point-in-time), so a publication lag must be applied by the user.
The lags below are assumptions from general knowledge of release calendars, not measured here.

| dataset | value is | period label | assumed availability |
|---|---|---|---|
| cpi (BIS WS_LONG_CPI) | CPI index level 2010=100, not seasonally adjusted | reference month | national release ~2-6 weeks after month end (AU/NZ: quarterly statistics); BIS bulk file adds days-weeks. Safe: lag 2 months |
| yield10 (OECD IRLT) | monthly AVERAGE of daily yields (most countries) | reference month | market data, knowable at month end; OECD file itself updates ~2-6 weeks later. Because it is an average, do not treat it as a month-end quote. Safe: lag 1 month |
| reer / reer_narrow (BIS WS_EER) | monthly AVERAGE index | reference month | BIS publishes about mid following month; real series needs CPI, so the latest real values are revised. Weights are time-varying and the whole history is rebased/revised. Safe: lag 2 months for reer, 1 month for neer |
| neer_daily (BIS WS_EER) | daily nominal index | calendar day | published with a lag of a few business days |
| share_price_oecd (OECD SHARE) | monthly share-price index 2015=100 (mostly monthly average of daily closes) | reference month | market data; OECD file updates weeks later. Safe: lag 1 month |
| credit_gdp (BIS WS_TC) | stock at END of quarter, % of GDP | reference quarter | BIS releases roughly 4-6 months after quarter end (file of 2026-09 ends 2026-Q1). Safe: lag 2 quarters |
| current_account_gdp (OECD BOP) | quarterly flow, % of GDP, seasonally adjusted | reference quarter | national BOP ~3 months after quarter end; revised substantially. Safe: lag 2 quarters |

## Caveats (documented, NOT fixed in the data)

- **Yahoo index data is unaudited vendor data.** Daily `date` is the exchange-local calendar
  date. The last row can be an unfinished session. Early history of some indices is sparse
  (weekly/monthly prints stored as daily rows, long flat runs) - see the gap and flat-run columns.
- **Index type differs by country**: ^GDAXI (EUR proxy), ^NZ50, OBX.OL are total-return/gross
  indices; the others are price indices. Levels are therefore not comparable across countries
  in dividend treatment.
- **EUR equity = German DAX** (longest); `equity/EUR_STOXX50E.parquet` is the euro-area index
  (Yahoo history only from 2007).
- **No local daily index on Yahoo** for PLN, HUF, CZK, CLP, COP, THB, PHP (only a one-day
  quote, or monthly/quarterly bars). These are recorded as errors; no USD ETF was substituted.
  `equity_lowfreq/` holds Yahoo's monthly/quarterly bars where they exist; `share_price_oecd/`
  gives a monthly index for most of them.
- Redenominated / rebased indices may show level breaks (flagged as *jumps*): check ^BVSP
  (pre-1994 currency reforms), XU100.IS (index divided by 100 in 2020 - Yahoo's history may be
  only partly adjusted), ^MXX, ^TA125.TA.
- `global/CL_F` contains the genuine negative settlement of 2020-04-20. Futures series
  (GC=F, CL=F, HG=F) are front-month chains WITHOUT roll adjustment: roll dates create level
  steps that are not price changes of a holdable position.
- `global/TNX, IRX, FVX, TYX` are in percent (e.g. 4.25). IRX is a discount rate, not a
  bond-equivalent yield.
- **CPI**: BIS long series splice several national indices; the index is NOT seasonally
  adjusted. **AU and NZ publish CPI quarterly: BIS stores the quarterly value REPEATED in each
  of the three months of the quarter** (checked 2026-12: identical values within a quarter), so
  the row labelled with the first month of a quarter already holds a number that is only
  published after the quarter ends - lag these two from the quarter END, not the month.
  SEK has many absent months before 1954-06 (sparse early history); the US index has no value
  for 2025-10. Very small early values (BRL, CLP, ILS, TRY, MXN) are hyperinflation history
  with few significant digits. Taiwan (TW) is not in WS_LONG_CPI. EUR = euro area (XM, from ~1990, HICP-based);
  `cpi/EUR_legacy_DE` = Germany.
- **yield10**: OECD "long-term interest rate" is the ~10-year benchmark government bond, but
  the exact instrument/maturity differs by country and over time. Not available from OECD for
  TRY, SGD, THB, IDR, PHP, TWD. EUR = EA20 aggregate (a weighted average including high-spread
  members, synthetic before 1999); `yield10/EUR_DE` = German Bund. Start dates differ widely
  (INR 2011-12, IDR 2012-01 and IDR ended 2024-12 at the 2026-12 collection; MXN has absent
  months early on) - see the table.
- **REER/NEER** broad basket starts 1994-01; `reer_narrow/` (1964-) exists only for the older
  BIS narrow-basket members. Pre-euro "XM" values are synthetic.
- **credit_gdp**: quarterly; gov_pct_gdp is general-government credit at nominal value
  (not available for some areas -> NaN column); not available for PHP and TWD.
- **current_account_gdp**: OECD members + key partners only (no SGD, THB, PHP, TWD); EUR = "EA"
  (euro-area aggregate, short history - starts 2013 at the 2026-12 collection).
"""


def _fmt(x, nd=6):
    if x is None:
        return "-"
    if isinstance(x, float):
        return "NaN" if x != x else f"{x:.{nd}g}"
    return str(x)


def build_qa_report(out):
    """Read collected files and return the QA markdown.  Data-quality facts only."""
    man = {}
    mpath = os.path.join(out, "MANIFEST.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as f:
            man = json.load(f)
    files, errors = man.get("files", {}), man.get("errors", {})

    def names_for(kind, base):
        extra = sorted(os.path.basename(r)[:-8] for r in files
                       if r.startswith(kind + "/") and os.path.basename(r)[:-8] not in base)
        return list(base) + extra

    L = ["# FX extra macro inputs - QA report", "",
         f"Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC by "
         f"`lab.macro.collect_fx_extra`; data collected {man.get('collected', '?')}.",
         "Data-quality facts only: no returns, no performance, no ranking.", "",
         "Legend: *jumps* = adjacent observations whose ratio is outside [1/1.5, 1.5] "
         "(unit break / bad print flag); *flat* = longest run of identical consecutive values; "
         "*missing* = expected periods absent between first and last; "
         "*gaps>10d* = consecutive daily rows more than 10 calendar days apart.", "",
         "## Coverage summary (series present / 27 areas)", "",
         "| dataset | present | missing areas |", "|---|---:|---|"]
    for kind in ["equity", "equity_lowfreq", "cpi", "yield10", "reer", "reer_narrow",
                 "neer_daily", "share_price_oecd", "credit_gdp", "current_account_gdp"]:
        have = [c for c in CCYS if f"{kind}/{c}.parquet" in files]
        L.append(f"| {kind} | {len(have)} | {', '.join(c for c in CCYS if c not in have) or '-'} |")
    gl = [n for n in GLOBAL_SYMBOLS if f"global/{n}.parquet" in files]
    L.append(f"| global | {len(gl)} of {len(GLOBAL_SYMBOLS)} | "
             f"{', '.join(n for n in GLOBAL_SYMBOLS if n not in gl) or '-'} |")
    L.append("")

    def daily_table(kind, names, col, title):
        L.extend([f"## {title}", "",
                  "| name | ticker / area | first | last | rows | gaps>10d | longest gap | dup | "
                  "min | max | <=0 | jumps | flat |",
                  "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"])
        for n in names:
            rel = f"{kind}/{n}.parquet"
            if rel not in files:
                L.append(f"| {n} | MISSING | | | | | | | | | | | |")
                continue
            df = pd.read_parquet(os.path.join(out, rel))
            ng, lg, lgs = daily_gap_facts(df["date"])
            s = level_facts(df[col])
            src = files[rel].get("ticker") or files[rel].get("bis_area", "")
            L.append(f"| {n} | {src} | {df['date'].min().date()} | {df['date'].max().date()} | "
                     f"{len(df)} | {ng} | {lg}d ({lgs}) | {int(df['date'].duplicated().sum())} | "
                     f"{_fmt(s['min'])} | {_fmt(s['max'])} | {s['non_positive']} | "
                     f"{s['n_jumps']} | {s['longest_flat']} |")
        L.append("")

    def period_table(kind, names, cols, step, title):
        L.extend([f"## {title}", "",
                  "| name | area | column | first | last | rows (non-NaN) | missing | first missing | "
                  "dup | min | max | <=0 | jumps |",
                  "|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|"])
        for n in names:
            rel = f"{kind}/{n}.parquet"
            if rel not in files:
                L.append(f"| {n} | MISSING | | | | | | | | | | | |")
                continue
            df = pd.read_parquet(os.path.join(out, rel))
            area = files[rel].get("bis_area") or files[rel].get("oecd_area", "")
            for c in cols:
                d = df[["period", c]].dropna()
                if d.empty:
                    L.append(f"| {n} | {area} | {c} | NO DATA | | 0 | | | | | | | |")
                    continue
                nm, fm = missing_periods(d["period"], step)
                s = level_facts(d[c])
                L.append(f"| {n} | {area} | {c} | {d['period'].min().date()} | "
                         f"{d['period'].max().date()} | {len(d)} | {nm} | {fm or '-'} | "
                         f"{int(d['period'].duplicated().sum())} | {_fmt(s['min'])} | "
                         f"{_fmt(s['max'])} | {s['non_positive']} | {s['n_jumps']} |")
        L.append("")

    daily_table("equity", names_for("equity", CCYS), "close",
                "equity (Yahoo, local-currency index, daily close)")
    L.extend(["Ticker choice per currency (candidates tried -> rows / first date):", ""])
    for c in CCYS:
        f = files.get(f"equity/{c}.parquet")
        if f:
            L.append(f"- {c}: **{f['ticker']}** ({f.get('yahoo_name')}, {f.get('yahoo_currency')}); "
                     f"tried {f.get('candidates_tried')}" + (f"; {f['note']}" if f.get("note") else ""))
        else:
            L.append(f"- {c}: FAILED - {errors.get('equity/' + c, 'not collected')}")
    L.append("")
    if any(r.startswith("equity_lowfreq/") for r in files):
        L.extend(["## equity_lowfreq (Yahoo range=max bars; NOT daily)", "",
                  "| ccy | ticker | granularity | first | last | rows | min | max |",
                  "|---|---|---|---|---|---:|---:|---:|"])
        for c in CCYS:
            f = files.get(f"equity_lowfreq/{c}.parquet")
            if f:
                df = pd.read_parquet(os.path.join(out, f"equity_lowfreq/{c}.parquet"))
                L.append(f"| {c} | {f['ticker']} | {f.get('granularity')} | {f['first']} | {f['last']} | "
                         f"{f['rows']} | {_fmt(float(df['close'].min()))} | {_fmt(float(df['close'].max()))} |")
        L.extend(["", "Bars are stamped at the bar start (exchange-local); the final row is the "
                  "latest quote, not a completed bar. Row counts below the number of calendar "
                  "months/quarters mean Yahoo has holes.", ""])
    daily_table("global", list(GLOBAL_SYMBOLS), "close", "global (Yahoo, daily close)")
    period_table("cpi", names_for("cpi", CCYS), ["value"], 1,
                 "cpi (BIS WS_LONG_CPI, monthly index level 2010=100)")
    period_table("yield10", names_for("yield10", CCYS), ["value"], 1,
                 "yield10 (OECD IRLT, monthly, % p.a.)")
    period_table("reer", names_for("reer", CCYS), ["reer", "neer"], 1,
                 "reer (BIS WS_EER, monthly, broad basket, 2020=100)")
    period_table("reer_narrow", names_for("reer_narrow", []), ["reer", "neer"], 1,
                 "reer_narrow (BIS WS_EER, monthly, narrow basket, 2020=100) - extra")
    daily_table("neer_daily", names_for("neer_daily", CCYS), "neer",
                "neer_daily (BIS WS_EER, daily nominal broad, 2020=100) - extra")
    period_table("share_price_oecd", names_for("share_price_oecd", CCYS), ["value"], 1,
                 "share_price_oecd (OECD SHARE, monthly index 2015=100) - extra")
    period_table("credit_gdp", names_for("credit_gdp", CCYS),
                 ["private_nonfin_pct_gdp", "gov_pct_gdp"], 3,
                 "credit_gdp (BIS WS_TC, quarterly, % of GDP) - extra")
    period_table("current_account_gdp", names_for("current_account_gdp", CCYS), ["value"], 3,
                 "current_account_gdp (OECD BOP, quarterly, % of GDP, SA) - extra")
    L.append("For yield10 and current_account_gdp, values <= 0 are legitimate (negative yields "
             "2015-2021; deficits) and the *jumps* flag is not meaningful near zero.\n")

    L.extend(["## Collection errors", ""])
    L.extend([f"- `{k}`: {v}" for k, v in sorted(errors.items())] or ["None."])
    L.extend(["", CAVEATS])
    return "\n".join(L)


# --------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--only", default="", help="comma list of: " + ",".join(COLLECTORS))
    ap.add_argument("--qa-only", action="store_true", help="only rebuild QA_REPORT.md")
    ap.add_argument("--no-qa", action="store_true")
    args = ap.parse_args(argv)
    out = args.out
    os.makedirs(out, exist_ok=True)
    if args.qa_only:
        write_text_atomic(build_qa_report(out), os.path.join(out, "QA_REPORT.md"))
        return 0

    only = [s for s in args.only.split(",") if s]
    unknown = [s for s in only if s not in COLLECTORS]
    if unknown:
        ap.error(f"unknown dataset(s) {unknown}")
    results, errors = {}, {}
    ran = set()
    for name, fn in COLLECTORS.items():
        if fn is None or (only and name not in only):
            continue
        _log(f"collecting {name}")
        try:
            fn(out, results, errors)
        except Exception as e:  # noqa: BLE001 - a collector must never abort the run
            errors[f"{name}/*"] = repr(e)[-300:]
        ran.add(name)
    if "yield10" in ran:
        ran.add("share_price_oecd")
    if "reer" in ran:
        ran.add("neer_daily")

    mpath = os.path.join(out, "MANIFEST.json")
    if only and os.path.exists(mpath):          # partial run: keep entries of other datasets
        with open(mpath, encoding="utf-8") as f:
            old = json.load(f)
        redone = ran | {"equity_lowfreq" if "equity" in ran else "", "reer_narrow" if "reer" in ran else ""}
        keep = lambda k: k.split("/")[0] not in redone  # noqa: E731
        manifest = build_manifest(out, results, errors)
        manifest["files"] = dict(sorted({**{k: v for k, v in old.get("files", {}).items() if keep(k)},
                                         **manifest["files"]}.items()))
        manifest["errors"] = dict(sorted({**{k: v for k, v in old.get("errors", {}).items() if keep(k)},
                                          **manifest["errors"]}.items()))
    else:
        manifest = build_manifest(out, results, errors)
    write_text_atomic(json.dumps(manifest, indent=1, sort_keys=True) + "\n", mpath)
    if not args.no_qa:
        write_text_atomic(build_qa_report(out), os.path.join(out, "QA_REPORT.md"))

    failed = []
    for kind in sorted(ran):
        exp = EXPECTED.get(kind, [])
        n_err = sum(1 for n in exp if f"{kind}/{n}" in errors) + (len(exp) if f"{kind}/*" in errors else 0)
        if dataset_failed(len(exp), n_err):
            failed.append(f"{kind} ({n_err}/{len(exp)})")
    _log(f"files written: {len(results)}; errors: {len(errors)}; "
         f"datasets with >50% failures: {failed or 'none'}")
    for k, v in sorted(errors.items()):
        _log(f"  error {k}: {str(v)[:200]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
