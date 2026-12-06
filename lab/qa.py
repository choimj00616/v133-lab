"""Data QA for the lab store (SPEC section 3).

``run_qa(sids=None) -> QAReport`` re-checks the stored files (the writers already enforce part of this, QA
also inspects files that bypassed them). Every check exists because the project has had the failure for real:

1. OHLC consistency: ``low <= min(open, close)``, ``max(open, close) <= high`` (a close on another adjustment
   basis than open/high/low breaks it).
2. Zero/negative/NaN prices (halted days stored as O=H=L=0) and bad volume; zero-volume flat bars are counted
   and flagged as not tradable.
3. Unexplained jumps and split events that are not visible in the bars (double adjustment / bars that are
   already split-adjusted but stored as raw).
4. Duplicate or unsorted dates; gaps longer than ``GAP_BDAYS`` business days inside a security's life.
5. Delisted coverage: the number of ``delisted=True`` securities; **zero is a failure** (survivors-only store).
6. Shares coverage: fraction of (sid, calendar year of the security's bars) with at least one shares
   observation (by ``asof`` year); ``asof < period_end`` observations are findings (look-ahead).
7. Cross-source comparison (``compare_bars``) when an alternative source is supplied; the report always says
   how many securities were compared, including "0".

Units/timing: prices are as-traded per share, volume in shares, dates are exchange trading dates, ratios are
dimensionless. A bar for day ``t`` is only known after the close of ``t``.

Severity (``CHECK_SEVERITY``): ``error`` makes ``QAReport.exit_code`` 1; ``warn`` and ``info`` are reported
only. Tune the table in one place if policy changes.

Command line: ``python -m lab.qa`` prints the markdown report and exits with ``exit_code``.
"""
from __future__ import annotations

import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from lab import labcfg, store
from lab.store import StoreError

log = logging.getLogger(__name__)

JUMP_THRESHOLD = 0.5          # |close_t / close_{t-1} - 1| above this with no split event is a finding
SPLIT_VISIBILITY_TOL = 0.5    # |close_t / close_{t-1} * r - 1| above this => split not visible in the bars
GAP_BDAYS = 10                # missing weekdays between two consecutive bars above this is a finding
SHARES_COVERAGE_WARN = 0.5    # warn below this (sid, year) coverage
COMPARE_TOL = 0.005           # relative close difference counted as a mismatch
COMPARE_MAX_FRACTION = 0.02   # mismatching-date fraction above which a compared security is flagged
EXAMPLES = 5                  # example dates quoted per finding
MAX_MD_FINDINGS = 200         # findings printed in the markdown table (the omission is stated explicitly)

#: code -> (check number, severity). Check 0 = catalog/availability problems.
CHECK_SEVERITY: dict[str, tuple[int, str]] = {
    "no_bars": (0, "error"),
    "identity_unavailable": (0, "error"),
    "bars_unreadable": (0, "error"),
    "events_unreadable": (0, "error"),
    "shares_unreadable": (0, "error"),
    "bars_without_identity": (0, "warn"),
    "ohlc_inconsistent": (1, "error"),
    "nonpositive_or_nan_price": (2, "error"),
    "negative_or_nan_volume": (2, "error"),
    "zero_volume_flat_bar": (2, "info"),
    "unexplained_jump": (3, "error"),
    "split_not_visible": (3, "error"),
    "duplicate_dates": (4, "error"),
    "unsorted_dates": (4, "error"),
    "gap_over_10_bdays": (4, "warn"),
    "no_delisted": (5, "error"),
    "shares_asof_before_period_end": (6, "error"),
    "shares_low_coverage": (6, "warn"),
    "cross_source_mismatch": (7, "warn"),
    "cross_source_no_overlap": (7, "warn"),
}

CHECK_TITLES = {
    0: "catalog / availability", 1: "OHLC consistency", 2: "prices, volume, not-tradable bars",
    3: "jumps and split visibility", 4: "dates: duplicates, order, gaps", 5: "delisted coverage",
    6: "shares coverage", 7: "cross-source comparison",
}


@dataclass(frozen=True)
class Finding:
    """One QA finding: ``count`` rows (or entities) affected, for one security (``sid`` None = store-wide)."""

    code: str
    sid: str | None
    count: int
    message: str

    @property
    def check(self) -> int:
        """Check number (0..7) this finding belongs to."""
        return CHECK_SEVERITY[self.code][0]

    @property
    def severity(self) -> str:
        """``'error'``, ``'warn'`` or ``'info'``."""
        return CHECK_SEVERITY[self.code][1]


@dataclass
class QAReport:
    """Result of ``run_qa``. ``exit_code`` is 1 iff at least one finding has severity ``error``."""

    findings: list[Finding] = field(default_factory=list)
    n_sids: int = 0
    n_bar_rows: int = 0
    n_identity: int = 0
    delisted_count: int = 0
    shares_pairs_covered: int = 0
    shares_pairs_total: int = 0
    n_compared: int = 0
    compare_fractions: dict[str, float] = field(default_factory=dict)
    data_grade: str = labcfg.DEFAULT_DATA_GRADE
    run_at: str = ""

    @property
    def shares_coverage(self) -> float | None:
        """Fraction of (sid, year) with at least one shares observation; ``None`` if there is no (sid, year)."""
        if self.shares_pairs_total == 0:
            return None
        return self.shares_pairs_covered / self.shares_pairs_total

    @property
    def counts(self) -> dict[str, int]:
        """Total affected rows per finding code."""
        out: Counter[str] = Counter()
        for f in self.findings:
            out[f.code] += f.count
        return dict(out)

    @property
    def check_counts(self) -> dict[int, int]:
        """Total affected rows per check number 0..7 (all severities); every check is present."""
        out = {i: 0 for i in range(8)}
        for f in self.findings:
            out[f.check] += f.count
        return out

    @property
    def errors(self) -> list[Finding]:
        """Findings with severity ``error``."""
        return [f for f in self.findings if f.severity == "error"]

    @property
    def exit_code(self) -> int:
        """0 if no ``error`` finding, else 1."""
        return 1 if self.errors else 0

    def to_markdown(self) -> str:
        """Render the report; the delisted count, the compared count and any omission are always explicit."""
        status = "PASS" if self.exit_code == 0 else "FAIL"
        cov = self.shares_coverage
        cov_txt = "n/a" if cov is None else f"{cov:.1%} ({self.shares_pairs_covered}/{self.shares_pairs_total})"
        delist_flag = "" if self.delisted_count > 0 else "  **FAIL: zero delisted securities (survivors-only store)**"
        lines = [
            f"# Lab data QA: {status}",
            "",
            f"run at {self.run_at}; data grade `{self.data_grade}`; securities checked {self.n_sids}; "
            f"bar rows {self.n_bar_rows}; identity rows {self.n_identity}",
            "",
            f"**DELISTED SECURITIES: {self.delisted_count}**{delist_flag}",
            "",
            f"Cross-source comparison: **{self.n_compared} securities compared**"
            + ("  (no second source: cross-source agreement is untested)" if self.n_compared == 0 else ""),
            f"Shares coverage (sid-years with an observation): {cov_txt}",
            "",
            "| check | title | rows affected | errors | warnings |",
            "|---|---|---|---|---|",
        ]
        cc = self.check_counts
        for i in range(8):
            ne = sum(1 for f in self.findings if f.check == i and f.severity == "error")
            nw = sum(1 for f in self.findings if f.check == i and f.severity == "warn")
            lines.append(f"| {i} | {CHECK_TITLES[i]} | {cc[i]} | {ne} | {nw} |")
        lines += ["", f"## Findings ({len(self.findings)})", ""]
        if not self.findings:
            lines.append("none")
        else:
            order = {"error": 0, "warn": 1, "info": 2}
            ranked = sorted(self.findings, key=lambda f: (order[f.severity], f.check, f.sid or "", f.code))
            lines += ["| severity | check | code | sid | rows | detail |", "|---|---|---|---|---|---|"]
            for f in ranked[:MAX_MD_FINDINGS]:
                lines.append(f"| {f.severity} | {f.check} | {f.code} | {f.sid or '-'} | {f.count} | "
                             f"{f.message.replace('|', '/')} |")
            if len(ranked) > MAX_MD_FINDINGS:
                lines.append("")
                lines.append(f"**{len(ranked) - MAX_MD_FINDINGS} further findings omitted from this table** "
                             f"(all {len(ranked)} are in `QAReport.findings`).")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------------
# per-security checks (pure functions on a bars frame)
# --------------------------------------------------------------------------------------------------------
def _dates_txt(dates: pd.Series | pd.DatetimeIndex, mask: np.ndarray, k: int = EXAMPLES) -> str:
    vals = pd.Series(np.asarray(dates)[mask]).head(k)
    return ", ".join(str(pd.Timestamp(v).date()) for v in vals)


def _f(code: str, sid: str | None, mask_or_n: np.ndarray | int, msg: str, dates=None) -> Finding | None:
    if isinstance(mask_or_n, np.ndarray):
        n = int(mask_or_n.sum())
        if n == 0:
            return None
        if dates is not None:
            msg = f"{msg}; e.g. {_dates_txt(dates, mask_or_n)}"
        return Finding(code, sid, n, msg)
    return Finding(code, sid, int(mask_or_n), msg) if mask_or_n else None


def check_dates(sid: str, bars: pd.DataFrame) -> tuple[list[Finding], pd.DataFrame]:
    """Check 4a: duplicate and unsorted dates. Returns findings and the sorted, de-duplicated frame."""
    out: list[Finding | None] = []
    d = bars["date"]
    dup = d.duplicated(keep="first").to_numpy()
    out.append(_f("duplicate_dates", sid, dup, "duplicate dates", d))
    descents = np.diff(d.to_numpy().astype("datetime64[ns]").astype("int64")) < 0
    if descents.any():
        out.append(Finding("unsorted_dates", sid, int(descents.sum()), "dates are not in ascending order"))
    clean = bars.loc[~dup].sort_values("date", kind="stable").reset_index(drop=True)
    return [f for f in out if f], clean


def check_gaps(sid: str, d: pd.DataFrame) -> list[Finding]:
    """Check 4b: more than ``GAP_BDAYS`` missing weekdays between consecutive bars (holidays are not modelled)."""
    if len(d) < 2:
        return []
    days = d["date"].to_numpy().astype("datetime64[D]")
    missing = np.busday_count(days[:-1], days[1:]) - 1
    mask = missing > GAP_BDAYS
    return [f for f in [_f("gap_over_10_bdays", sid, mask, f"gaps of more than {GAP_BDAYS} business days",
                           d["date"].iloc[1:].to_numpy())] if f]


def check_ohlc(sid: str, d: pd.DataFrame) -> list[Finding]:
    """Check 1: ``low <= min(open, close)`` and ``max(open, close) <= high`` on rows with finite prices."""
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    finite = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    bad = finite & ~((l <= np.minimum(o, c)) & (np.maximum(o, c) <= h))
    return [f for f in [_f("ohlc_inconsistent", sid, bad,
                           "low <= min(open, close) or max(open, close) <= high violated", d["date"])] if f]


def check_prices_volume(sid: str, d: pd.DataFrame) -> list[Finding]:
    """Check 2: non-finite or non-positive prices, bad volume, and zero-volume flat (untradable) bars."""
    px = d[["open", "high", "low", "close"]].to_numpy()
    bad_px = ~(np.isfinite(px) & (px > 0)).all(axis=1)
    v = d["volume"].to_numpy()
    bad_v = ~(np.isfinite(v) & (v >= 0))
    o, h, l, c = px[:, 0], px[:, 1], px[:, 2], px[:, 3]
    flat = np.isfinite(px).all(axis=1) & (v == 0) & (o == h) & (h == l) & (l == c)
    out = [
        _f("nonpositive_or_nan_price", sid, bad_px, "price is zero, negative or NaN", d["date"]),
        _f("negative_or_nan_volume", sid, bad_v, "volume is negative or NaN", d["date"]),
        _f("zero_volume_flat_bar", sid, flat, "zero volume and open=high=low=close: not tradable", d["date"]),
    ]
    return [f for f in out if f]


def check_jumps_and_splits(sid: str, d: pd.DataFrame, events: pd.DataFrame) -> list[Finding]:
    """Check 3 on a sorted, de-duplicated bars frame and the security's events.

    A split with ratio ``r`` (new shares per old share) on ex-date ``t`` is mapped to the first bar with
    ``date >= t`` (it must have a previous bar). The as-traded close should then move by about ``1/r``:
    flagged ``split_not_visible`` when ``|close_t / close_{t-1} * r - 1| > SPLIT_VISIBILITY_TOL``
    (double adjustment, or bars already split-adjusted). Every other day with
    ``|close_t / close_{t-1} - 1| > JUMP_THRESHOLD`` is ``unexplained_jump``. Rows with non-positive or NaN
    closes are skipped here (check 2 reports them). Splits outside the bar range cannot be tested and are ignored.
    """
    n = len(d)
    if n < 2:
        return []
    close = d["close"].to_numpy()
    dates = d["date"].to_numpy()
    ratio = np.full(n, np.nan)
    ok = np.isfinite(close) & (close > 0)
    pair_ok = ok[1:] & ok[:-1]
    ratio[1:][pair_ok] = close[1:][pair_ok] / close[:-1][pair_ok]
    r_split = np.ones(n)
    has_split = np.zeros(n, dtype=bool)
    if len(events):
        sp = events[(events["kind"] == "split") & np.isfinite(events["value"]) & (events["value"] > 0)]
        for ex, val in zip(sp["date"].to_numpy(), sp["value"].to_numpy()):
            idx = int(np.searchsorted(dates, ex, side="left"))
            if 1 <= idx < n:
                r_split[idx] *= val
                has_split[idx] = True
    with np.errstate(invalid="ignore"):
        not_visible = has_split & np.isfinite(ratio) & (np.abs(ratio * r_split - 1.0) > SPLIT_VISIBILITY_TOL)
        jump = ~has_split & np.isfinite(ratio) & (np.abs(ratio - 1.0) > JUMP_THRESHOLD)
    out = [
        _f("split_not_visible", sid, not_visible,
           "split event not visible in as-traded closes (double adjustment or already-adjusted bars)", d["date"]),
        _f("unexplained_jump", sid, jump,
           f"|close/prev close - 1| > {JUMP_THRESHOLD} with no split event", d["date"]),
    ]
    return [f for f in out if f]


def check_shares(sid: str, shares: pd.DataFrame) -> list[Finding]:
    """Check 6b: shares observations whose ``asof`` is earlier than ``period_end`` (impossible, look-ahead)."""
    if not len(shares):
        return []
    bad = (shares["asof"] < shares["period_end"]).to_numpy()
    return [f for f in [_f("shares_asof_before_period_end", sid, bad,
                           "shares observation with asof < period_end", shares["asof"])] if f]


def compare_bars(df_a: pd.DataFrame, df_b: pd.DataFrame, tol: float = COMPARE_TOL) -> float:
    """Check 7 helper: fraction of common dates where the closes differ by more than ``tol``.

    Both frames need ``date`` and ``close``. Difference is relative to ``df_b``: ``|a/b - 1| > tol``. Dates
    present in only one frame are ignored; a date where either close is NaN or ``b <= 0`` counts as a mismatch.
    Raises ``StoreError`` if the frames have no common date or a frame has duplicate dates (a comparison with
    nothing to compare must not look like agreement). Returns a value in [0, 1].
    """
    if tol < 0:
        raise StoreError("compare_bars: tol must be >= 0")
    series = []
    for name, df in (("df_a", df_a), ("df_b", df_b)):
        if "date" not in df.columns or "close" not in df.columns:
            raise StoreError(f"compare_bars: {name} needs 'date' and 'close' columns")
        s = pd.Series(df["close"].to_numpy(dtype="float64"),
                      index=pd.DatetimeIndex(pd.to_datetime(df["date"])).normalize())
        if s.index.has_duplicates:
            raise StoreError(f"compare_bars: {name} has duplicate dates")
        series.append(s)
    a, b = series[0].align(series[1], join="inner")
    if len(a) == 0:
        raise StoreError("compare_bars: no common dates")
    av, bv = a.to_numpy(), b.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        good = np.isfinite(av) & np.isfinite(bv) & (bv > 0)
        mismatch = ~good | (np.abs(av / bv - 1.0) > tol)
    return float(mismatch.mean())


# --------------------------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------------------------
def run_qa(sids: Iterable[str] | None = None, *,
           alt_source: Callable[[str], pd.DataFrame | None] | None = None,
           tol: float = COMPARE_TOL,
           compare_max_fraction: float = COMPARE_MAX_FRACTION) -> QAReport:
    """Run the seven checks over ``sids`` (default: every sid with a bars file) and return a ``QAReport``.

    ``alt_source(sid)`` may return a second source's bars (``date``, ``close``) or ``None`` when it has none;
    only securities for which it returns a frame count as compared. Problems reading files become findings
    (never exceptions) so that the exit code reflects them. The delisted count (check 5) is always taken over
    the whole identity table, not only over ``sids``.
    """
    rep = QAReport(run_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   data_grade=labcfg.read_data_grade())
    findings = rep.findings

    # --- security list
    if sids is None:
        try:
            sid_list = store.list_sids("bars")
        except StoreError as exc:
            findings.append(Finding("no_bars", None, 1, str(exc)))
            sid_list = []
    else:
        sid_list = sorted(set(sids))
    if sids is None and not sid_list and not findings:
        findings.append(Finding("no_bars", None, 1, "bars directory contains no files"))

    # --- identity / check 5
    identity_sids: set[str] = set()
    try:
        ident = store.read_identity()
        rep.n_identity = len(ident)
        rep.delisted_count = int(ident["delisted"].sum())
        identity_sids = set(ident["sid"])
    except StoreError as exc:
        findings.append(Finding("identity_unavailable", None, 1, str(exc)))
    else:
        if rep.delisted_count == 0:
            findings.append(Finding("no_delisted", None, 1,
                                    "identity has zero delisted securities: survivors-only store"))
    if identity_sids:
        missing = sorted(s for s in sid_list if s not in identity_sids)
        if missing:
            findings.append(Finding("bars_without_identity", None, len(missing),
                                    f"bars without identity row, e.g. {', '.join(missing[:EXAMPLES])}"))

    # --- per security
    for sid in sid_list:
        try:
            bars = store.read_bars(sid)
        except StoreError as exc:
            findings.append(Finding("bars_unreadable", sid, 1, str(exc)))
            continue
        rep.n_sids += 1
        rep.n_bar_rows += len(bars)
        f4, clean = check_dates(sid, bars)
        findings += f4
        findings += check_gaps(sid, clean)
        findings += check_ohlc(sid, bars)
        findings += check_prices_volume(sid, bars)

        events: pd.DataFrame | None
        try:
            events = store.read_events(sid)
        except StoreError as exc:
            findings.append(Finding("events_unreadable", sid, 1, str(exc)))
            events = None
        if events is not None:
            findings += check_jumps_and_splits(sid, clean, events)

        try:
            shares = store.read_shares(sid)
        except StoreError as exc:
            findings.append(Finding("shares_unreadable", sid, 1, str(exc)))
            shares = None
        if shares is not None and len(clean):
            years = range(int(clean["date"].iloc[0].year), int(clean["date"].iloc[-1].year) + 1)
            have = set(shares["asof"].dt.year.tolist())
            rep.shares_pairs_total += len(years)
            rep.shares_pairs_covered += sum(1 for y in years if y in have)
            findings += check_shares(sid, shares)

        if alt_source is not None:
            alt = alt_source(sid)
            if alt is not None:
                rep.n_compared += 1
                try:
                    frac = compare_bars(clean, alt, tol)
                except StoreError as exc:
                    findings.append(Finding("cross_source_no_overlap", sid, 1, str(exc)))
                else:
                    rep.compare_fractions[sid] = frac
                    if frac > compare_max_fraction:
                        findings.append(Finding("cross_source_mismatch", sid, 1,
                                                f"{frac:.1%} of common dates differ by more than {tol:.2%}"))

    cov = rep.shares_coverage
    if rep.n_sids and (cov is None or cov < SHARES_COVERAGE_WARN):
        shown = "n/a" if cov is None else f"{cov:.1%}"
        findings.append(Finding("shares_low_coverage", None, 1,
                                f"shares coverage {shown} < {SHARES_COVERAGE_WARN:.0%}: market cap mostly unknown"))
    log.info("QA done: %d securities, %d findings, exit_code=%d", rep.n_sids, len(findings), rep.exit_code)
    return rep


def main(argv: list[str] | None = None) -> int:
    """CLI: print the markdown report for the current data dir; return the exit code."""
    args = sys.argv[1:] if argv is None else argv
    rep = run_qa(args or None)
    sys.stdout.write(rep.to_markdown())
    return rep.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
