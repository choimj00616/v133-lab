"""COVERAGE.md for the Wayback symbol-directory listings (generated from the parquets, never hand-written).

``python -m lab.collectors.nasdaq_listings_coverage [--out-dir DIR] [--store-tickers PATH]``
Reads ``nasdaq_listings.parquet``, ``other_listings.parquet`` and ``status.json`` written by
``lab.collectors.nasdaq_listings`` and writes ``COVERAGE.md`` next to them.  No returns are computed.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from lab.collectors.nasdaq_listings import DEFAULT_DIR, norm_ticker

DEFAULT_STORE = Path(r"C:\work\Desktop\v133-evo-audit\repo\lab_data\tickers.parquet")
CHECK_EXPECT_NOT = ["WMT", "HON", "PEP", "AEP", "EXC", "KMB", "CSX", "LIN"]
CHECK_EXPECT_YES = ["AAPL", "MSFT"]
# names of instruments that are not common-stock-like (warrants, rights, units, preferreds, notes, ...)
NON_COMMON_RE = re.compile(
    r"\b(?:warrants?|rights?|units?|preferred|pfd|notes?|debentures?|subordinated|baby bond)\b|%", re.I)


def _nonetf_nontest(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["etf"].fillna(False).astype(bool) & ~df["test_issue"].fillna(False).astype(bool)]


def per_snapshot_counts(nas: pd.DataFrame) -> pd.DataFrame:
    """One row per (snapshot_date, source): NASDAQ non-ETF non-test tickers, flag when ETF info is absent."""
    rows = []
    for (d, src), g in nas.groupby(["snapshot_date", "source"]):
        has_etf = bool(g["etf"].notna().any())
        rows.append({"snapshot_date": d, "source": src, "all_rows": len(g), "has_etf_col": has_etf,
                     "n": len(_nonetf_nontest(g)), "etf_rows": int(g["etf"].fillna(False).astype(bool).sum()),
                     "test_rows": int(g["test_issue"].fillna(False).astype(bool).sum())})
    return pd.DataFrame(rows)


def exchange_on(nas: pd.DataFrame, oth: pd.DataFrame, ticker: str, dates) -> list[tuple[str, str, str]]:
    """(snapshot_date, source, exchange-or-'-') for ``ticker`` on each (date, source) in ``dates``."""
    out = []
    t = norm_ticker(ticker)
    for d, src in dates:
        pool = nas if (nas["snapshot_date"].eq(d) & nas["source"].eq(src)).any() else oth
        g = pool[(pool["snapshot_date"] == d) & (pool["source"] == src) & (pool["ticker_norm"] == t)]
        if len(g) == 0 and src == "nasdaqtraded":
            g = oth[(oth["snapshot_date"] == d) & (oth["source"] == src) & (oth["ticker_norm"] == t)]
        out.append((str(d.date()), src, ",".join(sorted(set(g["exchange"]))) if len(g) else "-"))
    return out


def build_coverage(out_dir: Path = DEFAULT_DIR, store_path: Path = DEFAULT_STORE) -> str:
    out_dir = Path(out_dir)
    nas = pd.read_parquet(out_dir / "nasdaq_listings.parquet")
    oth = pd.read_parquet(out_dir / "other_listings.parquet")
    st = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    snaps = pd.DataFrame(st["snapshots"])
    snaps["snapshot_date"] = pd.to_datetime(snaps["snapshot_date"])
    L: list[str] = []
    L.append("# NASDAQ listings from Wayback symbol-directory copies: coverage\n")
    L.append(f"Generated from `status.json` run {st['run_utc']}. Raw files: `raw/` (one per capture). "
             "Source files: `nasdaqlisted.txt` (NASDAQ), `otherlisted.txt` (NYSE and others), `nasdaqtraded.txt` "
             "(supplementary; has a Listing Exchange column). `snapshot_date` = date in the file's own "
             "`File Creation Time` footer.\n")
    L.append(f"CDX captures with HTTP 2xx: {st['cdx_counts']}. Failed snapshots: **{st['n_failed']}**; "
             f"CDX errors: {len(st['cdx_errors'])}; duplicate-content captures dropped: {len(st['duplicates'])}; "
             f"requests this run: {st['requests']}.\n")
    L.append("**Archive reality:** the Wayback Machine holds far fewer captures than one per month "
             "(nasdaqlisted: see table). There is no way to reach monthly coverage from this source; the gaps "
             "below are real holes in the archive, not fetch failures (fetch failures are listed in "
             "`status.json` under `failed`). The ftp host's http captures are 302 redirects to a 404 page and "
             "are excluded; only one `ftp://` capture (2020-02-14) is a real file.\n")

    # --- snapshots per year
    L.append("## Snapshots per year (unique file dates)\n")
    snaps["year"] = snaps["snapshot_date"].dt.year
    pv = snaps.pivot_table(index="year", columns="source", values="wayback_ts", aggfunc="count", fill_value=0)
    for c in ("nasdaqlisted", "nasdaqtraded", "otherlisted"):
        if c not in pv:
            pv[c] = 0
    nas_dates = snaps[snaps["source"].isin(["nasdaqlisted", "nasdaqtraded"])]
    pv["NASDAQ any source"] = nas_dates.groupby("year")["snapshot_date"].nunique()
    pv["months covered (NASDAQ)"] = nas_dates.groupby("year")["snapshot_date"].apply(lambda s: s.dt.month.nunique())
    pv = pv.reindex(range(2010, int(snaps["year"].max()) + 1)).fillna(0).astype(int)
    L.append("| year | nasdaqlisted | nasdaqtraded | otherlisted | NASDAQ any source | distinct months with NASDAQ snapshot |")
    L.append("|---|---|---|---|---|---|")
    for y, r in pv.iterrows():
        L.append(f"| {y} | {r['nasdaqlisted']} | {r['nasdaqtraded']} | {r['otherlisted']} | "
                 f"{r['NASDAQ any source']} | {r['months covered (NASDAQ)']} |")
    in_range = nas_dates[(nas_dates["snapshot_date"] >= "2010-01-01")]
    months_all = pd.period_range("2010-01", str(snaps["snapshot_date"].max().to_period("M")), freq="M")
    have = set(in_range["snapshot_date"].dt.to_period("M"))
    missing = [m for m in months_all if m not in have]
    L.append(f"\nMonths 2010-01..{months_all[-1]} with a NASDAQ snapshot: {len(have)} of {len(months_all)}; "
             f"months with none: {len(missing)}.\n")
    ms: dict[int, list[int]] = {}
    for m in missing:
        ms.setdefault(m.year, []).append(m.month)
    L.append("Months without any NASDAQ snapshot, by year: " +
             "; ".join(f"{y}: {','.join(map(str, v))}" for y, v in ms.items()) + "\n")
    oy = snaps[snaps["source"] == "otherlisted"]
    oy_years = sorted(set(oy["year"]))
    L.append(f"`otherlisted` exists only in {len(oy_years)} years: {oy_years}; none in "
             f"{[y for y in range(2010, int(snaps['year'].max()) + 1) if y not in oy_years]}.\n")

    # --- largest gaps
    ds = sorted(set(nas_dates["snapshot_date"]))
    gaps = sorted(((b - a).days, a, b) for a, b in zip(ds, ds[1:]))[::-1][:12]
    L.append("## Largest gaps between consecutive NASDAQ snapshots (any source)\n")
    L.append("| days | from | to |\n|---|---|---|")
    for g, a, b in gaps:
        L.append(f"| {g} | {a.date()} | {b.date()} |")
    first = ds[0]
    L.append(f"\nFirst NASDAQ snapshot: {first.date()}; the first one on/after 2010-01-01 is "
             f"{min(d for d in ds if d >= pd.Timestamp('2010-01-01')).date()}; last: {ds[-1].date()}.\n")

    # --- tickers per snapshot
    cnt = per_snapshot_counts(nas)
    L.append("## NASDAQ tickers per snapshot (non-ETF, non-test)\n")
    L.append("`*` = this file format has NO ETF column, so ETFs are NOT excluded and the count is not comparable "
             "with the unstarred rows (old nasdaqlisted formats, roughly before 2012). "
             "`etf` / `test` = rows flagged. `traded` rows come from nasdaqtraded.txt.\n")
    L.append("| snapshot_date | source | tickers | all rows | etf | test |\n|---|---|---|---|---|---|")
    for _, r in cnt.sort_values("snapshot_date").iterrows():
        if r["snapshot_date"] < pd.Timestamp("2010-01-01"):
            continue
        star = "" if r["has_etf_col"] else "*"
        L.append(f"| {r['snapshot_date'].date()} | {r['source']} | {r['n']}{star} | {r['all_rows']} | "
                 f"{r['etf_rows'] if r['has_etf_col'] else 'n/a'} | {r['test_rows']} |")
    pre = cnt[cnt["snapshot_date"] < pd.Timestamp("2010-01-01")]
    L.append(f"\n({len(pre)} pre-2010 snapshots are in the parquet but not listed here.)\n")

    # --- ticker checks 2012
    L.append("## Exchange-move check: 2011-2013 snapshots\n")
    win = snaps[(snaps["snapshot_date"] >= "2011-01-01") & (snaps["snapshot_date"] < "2014-01-01")]
    dates = [(r["snapshot_date"], r["source"]) for _, r in win.sort_values("snapshot_date").iterrows()]
    y2012 = [d for d in dates if d[0].year == 2012]
    L.append("Snapshots in 2011-2013 (date/source): " + ", ".join(f"{d.date()}/{s}" for d, s in dates) + ".\n")
    L.append(f"**Snapshots dated 2012: {len(y2012)}** "
             f"({', '.join(f'{d.date()}/{s}' for d, s in y2012) or 'none'}). "
             "No 2012 `otherlisted` capture exists, so the 'was NYSE' side of a 2012 claim can only be bracketed by "
             "the nearest `otherlisted` snapshots before and after (listed above, if any).\n")
    L.append("Cell = exchange label(s) where the ticker appears in that snapshot; `-` = absent from that file "
             "(for `nasdaqlisted` that means not NASDAQ-listed at that date; the ticker may be on NYSE).\n")
    hdr = "| ticker | expected | " + " | ".join(f"{d.date()} {s[:6]}" for d, s in dates) + " |"
    L.append(hdr)
    L.append("|" + "---|" * (2 + len(dates)))
    for t in CHECK_EXPECT_NOT + CHECK_EXPECT_YES:
        res = exchange_on(nas, oth, t, dates)
        exp = "not NASDAQ" if t in CHECK_EXPECT_NOT else "NASDAQ"
        L.append(f"| {t} | {exp} | " + " | ".join(x[2] for x in res) + " |")
    nas12 = [d for d in y2012 if d[1] in ("nasdaqlisted", "nasdaqtraded")]
    if nas12:
        verdict = []
        for t in CHECK_EXPECT_NOT + CHECK_EXPECT_YES:
            res = exchange_on(nas, oth, t, nas12)
            verdict.append((t, any(x[2] == "NASDAQ" for x in res)))
        L.append("\nIn the 2012 NASDAQ snapshot(s): present as NASDAQ = " +
                 ", ".join(f"{t}:{'yes' if v else 'no'}" for t, v in verdict) + ".\n")
    else:
        L.append("\nNo 2012 NASDAQ snapshot is available.\n")

    # --- absent from store
    L.append("## Tickers in 2012-2020 NASDAQ snapshots that are absent from the current store\n")
    store = pd.read_parquet(store_path)
    st_t = {norm_ticker(x) for x in store["ticker"]}
    win = nas[(nas["snapshot_date"] >= "2012-01-01") & (nas["snapshot_date"] < "2021-01-01")]
    win = _nonetf_nontest(win)
    ndates = win["snapshot_date"].nunique()
    u = win.groupby("ticker_norm").agg(name=("name", "last"), first=("snapshot_date", "min"),
                                      last=("snapshot_date", "max"), n=("snapshot_date", "nunique"))
    u["absent"] = ~u.index.isin(st_t)
    u["common"] = ~u["name"].fillna("").str.contains(NON_COMMON_RE)
    L.append(f"Store: `{store_path}` ({len(st_t)} tickers, all labelled NASDAQ, no delisting dates). "
             f"Window: {ndates} NASDAQ snapshot dates between 2012-01-01 and 2020-12-31, non-ETF and non-test "
             "(ETF-less old formats include ETFs). Match = upper-cased ticker with `.`/space -> `-`.\n")
    L.append("| set | distinct tickers | absent from store | share absent |\n|---|---|---|---|")
    for lab, m in (("all non-ETF non-test", u.index == u.index), ("common-stock-like (name filter)", u["common"].values)):
        sub = u[m]
        L.append(f"| {lab} | {len(sub)} | {int(sub['absent'].sum())} | {sub['absent'].mean():.1%} |")
    L.append("\nThe name filter drops warrants, rights, units, preferreds, notes/debentures and anything with `%`; "
             "ADRs and SPAC common shares stay. **Caveats:** symbol reuse and renames are not resolved (a ticker "
             "recycled by a different company, or a renamed company, counts as present); the store is a "
             "liquidity/size-limited universe, so absence is mostly 'not in our store', not only 'delisted'. "
             "This is a rough upper bound on delisted/missing names.\n")
    per_year = []
    for y in range(2012, 2021):
        w = win[win["snapshot_date"].dt.year == y]
        if w.empty:
            continue
        tk = w.drop_duplicates("ticker_norm")
        c = tk[~tk["name"].fillna("").str.contains(NON_COMMON_RE)]
        per_year.append((y, w["snapshot_date"].nunique(), len(tk), int((~tk["ticker_norm"].isin(st_t)).sum()),
                         len(c), int((~c["ticker_norm"].isin(st_t)).sum())))
    L.append("Per calendar year (union of that year's snapshots):\n")
    L.append("| year | snapshots | tickers | absent | common-like | common-like absent |\n|---|---|---|---|---|---|")
    for r in per_year:
        L.append("| " + " | ".join(str(x) for x in r) + " |")

    # --- failures
    L.append("\n## Failed snapshots and warnings\n")
    if st["failed"]:
        L.append("| source | ts | stage | error |\n|---|---|---|---|")
        for f in st["failed"]:
            L.append(f"| {f['source']} | {f['ts']} | {f['stage']} | {f['error']} |")
    else:
        L.append("No failed snapshots.")
    if st["cdx_errors"]:
        L.append(f"\nCDX errors: {st['cdx_errors']}")
    if st["warnings"]:
        L.append("\nWarnings:\n")
        for w in st["warnings"]:
            L.append(f"- {w['source']} {w['ts']}: {'; '.join(w['warnings'])}")
    if st["duplicates"]:
        L.append("\nDuplicate file dates dropped (same content re-captured): " +
                 ", ".join(f"{d['source']} {d['ts']}" for d in st["duplicates"]))
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--store-tickers", default=str(DEFAULT_STORE))
    a = ap.parse_args(argv)
    md = build_coverage(Path(a.out_dir), Path(a.store_tickers))
    (Path(a.out_dir) / "COVERAGE.md").write_text(md, encoding="utf-8")
    print(f"wrote {Path(a.out_dir) / 'COVERAGE.md'} ({len(md)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
