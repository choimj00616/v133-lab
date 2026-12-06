"""Cleaning pass for the shares-outstanding observations written by ``terminal_import`` (no network).

Run::

    python -m lab.collectors.shares_clean [--dry-run] [--sids SID ...] [--terminal-dir DIR] [--adr-file FILE]

It rewrites every ``<data dir>/shares/<sid>.parquet`` in place through ``store.write_shares`` and writes
``<data dir>/shares_clean_report.json`` (dry run: ``shares_clean_report.dryrun.json``; a rerun that cleaned nothing
because every file already carries ``|clean1``: ``shares_clean_report.rerun.json`` -- the report of the real run is
never overwritten by an empty one). Terminal files (``live_snapshot.parquet``, ``adr_ratios.csv``) are read only.

Why
---
The raw store holds SEC XBRL counts with unit errors (isolated x1e3/x1e6 spikes, persistent level shifts), three mixed
concepts, prior-period comparatives carried under a newer ``asof``, ADS-vs-ordinary share counts and common-share
counts attached to preferred/warrant/note sids. The panel ranks companies by ``price * latest shares``; a wrong
scale puts a micro-cap into the top 300.

CAUSALITY (the central property)
--------------------------------
Whether an observation is kept, dropped or rescaled depends ONLY on observations with ``asof <=`` its own ``asof``
(observations of the same ``asof`` are one filing and are visible to each other; nothing later is). So the panel's
point-in-time use of a cleaned file never sees the future. Property tested in ``test_shares_clean.py``
(*prefix invariance*): ``clean(df[df.asof <= c])`` equals ``clean(df)[asof <= c]`` for every cut date ``c``.
Consequences that are deliberate:
* the importer's own ``|rescaledxK`` marks were decided with BOTH neighbours (including the later one), i.e. they
  peek. They are therefore reverted first (value / K, mark removed, counted as ``importer_rescale_reverted``)
  and judged again by rule 4 with past data only.
* no filter here uses split events, prices or the terminal snapshot's shares. Prices/snapshot are only used for the
  report (top table, deviation list), never for a keep/drop decision.

Rules, applied in this order (``clean_series``; every one is counted per rule and per sid)
-----------------------------------------------------------------------------------------
1. *Secondary sids* (store level, ``classify_secondaries``; the sid's identity row is NOT touched). A sid that is
   not the CIK's price-covered primary (identity placeholder dates ``first=last=2026-07-31`` mean "no bars" -- the
   importer gives that to every secondary ticker) is removed (its shares file is deleted) unless it is a genuine
   second common class from the explicit list ``GENUINE_SECOND_CLASS`` (GOOG/GOOGL, FWONK/FWONA, FOX/FOXA, ...), or
   all tickers of its CIK have price coverage. Special case: when the price-covered "primary" is itself a
   warrant/unit/right of another ticker of the CIK (ENTXW vs ENTX, OABIW vs OABI) the shorter ticker is the common
   and is kept, the derivative is removed. Every keep/remove decision with its reason is in the report.
2. *Stale comparatives.* (c, runs first) intra-filing scale check: if the newest-``period_end`` instant row of one
   filing is 1e3/1e6 (+-15 %) away from the median of >= 2 other instant rows of the SAME filing that agree with each
   other, and both the rescaled value and those others are plausible (rule 4a), it is rescaled (``|rescaled1e3``);
   (a) per ``asof`` and concept kind (instant vs weighted average) keep only the row(s) with the
   maximum ``period_end``; (b) a row whose ``period_end`` is older than the newest ``period_end`` of the same kind
   already published by an EARLIER ``asof`` (an amendment restating an old period) is dropped. Both are causal.
3. *Concept preference.* Instant counts (``dei:EntityCommonStockSharesOutstanding``,
   ``us-gaap:CommonStockSharesOutstanding``) beat the weighted average: a weighted-average row is dropped when an
   instant row exists with ``asof`` in ``[asof-400d, asof]`` (looks back only). Weighted-average rows survive where
   no instant count was seen in the last 400 days. After rules 2-3 there is at most one row per ``asof``.
4. *Causal scale filter* (``scale_filter``). Observations are walked in ``asof`` order; reference = median of the last
   up to 5 accepted values; ``r = v / reference``.
   * ``1/8 <= r <= 8``: accept.
   * 4a (addition, absolute plausibility, a function of the value alone): a value outside
     ``[MIN_PLAUSIBLE_SHARES, MAX_PLAUSIBLE_SHARES] = [5e5, 3e10]`` is dropped (counted ``r4a_implausible_dropped``,
     ``r4a_implausible_high`` for the too-large ones). Reason: "in thousands" counts (8,932 for 8.9M) used to become
     the rescale anchor of a whole series (AEHR/ECHO-like) and 1e3-too-large values (>3e10) cannot be real. Applied to
     the value that would be accepted (after a rescale), so RPAY-like runs are still rescaled.
   * else, if the reference holds >= 3 accepted values and ``r`` or ``1/r`` is within 15 % of 1e3 / 1e6: the value is
     rescaled to the reference scale, source gets ``|rescaled1e3`` / ``|rescaled1e6`` and it is accepted.
     (With fewer than 3 reference values nothing is rescaled: an unverified start must not become the anchor that
     every later correct value is rescaled to. Precedence: normal band, then rescale, then pending/level switch.)
   * else (unexplained jump) the value is *pending*: it is DROPPED. Pending values that agree with the first pending
     value within a factor 2 form a run. When the run holds the pending value plus TWO later agreeing observations
     the new level is real: the reference window is reset to the run and the observation that completes the run
     (the third at the new level) is accepted. A return to the old scale / a rescale-explained value / a disagreeing
     value clears the run (the dropped values stay dropped = isolated spikes).
   * start of series: the first value is accepted provisionally (``reference`` has one value). If the next value is
     far off, one agreeing later observation suffices (2nd dropped, 3rd accepted, reference switches); the first
     value stays in the file because it cannot be judged causally; counted as ``unverifiable_first``.
   **Delay / interpretation of "accept those later ones":** a genuine 20-for-1 split (or large issuance / reverse
   split) is recognised with a delay of TWO filings: the first two filings at the new level are dropped, the third is
   the first accepted. The spec asked to accept both confirming observations; that would make the first confirmer's
   fate depend on a later filing (non-causal), so only the observation that completes the confirmation is emitted.
   During the delay the panel keeps using the old (pre-split) count; the panel's own split adjustment (events) is
   independent of this. Level switches are counted and listed in the report.
5. *ADR ratio.* The ratio is a static per-sid factor applied right after rule 0 (so the absolute plausibility band of
   rule 4a sees ADS counts, not ordinary shares). Sources, lab file first: ``<data dir>/ads_ratios_lab.csv`` (written
   by ``lab.collectors.ads_ratio``; rows with ``rule`` ``ads_ratio`` / ``ads_ratio_derived``, derived from a price-consistent Yahoo
   reference; present-day ratio applied to all history) takes precedence over the terminal file. Terminal file:
   ``adr_ratios.csv`` (columns ``cik, ticker, ratio, source, verified``): ``ratio`` is the number of
   ordinary shares per ADS and the price is per ADS, so shares are divided by ``ratio`` and marked ``|adr<ratio>``.
   Applied only if the ``source`` text states ``1 ADS = <ratio> ordinary shares`` (same number as ``ratio``);
   otherwise the row is reported as ambiguous and NOT applied. The ratio is a single 2026 fact applied to the whole
   history (assumption: it never changed).
6. *Final sanity.* Positive finite shares, sorted by (asof, period_end), unique (asof, period_end); a sid left with
   zero rows has its file removed (listed in the report).

Idempotence / safety
--------------------
Every output row's ``source`` ends with ``|clean1``. A file whose rows ALL carry it is skipped; a file with SOME
marked rows raises ``CleanError`` (re-cleaning would divide by the ADS ratio / rescale twice). All files are computed
in memory first; nothing is written if any computation raises. Dropped rows are gone for good: back up
``<data dir>/shares`` before applying.

Known limits (see report ``limitations``): shares-only rules cannot detect a smooth, internally consistent series
that is wrong in unit (AKTX-like: 1.2e9 -> 9.2e10 in steps below 8x); the snapshot's shares come from the same
SEC source so it is not an independent check; genuine split jumps are delayed by two filings; the first value of a
series cannot be verified.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from lab import labcfg, store
from lab.collectors import terminal_import as ti

log = logging.getLogger(__name__)

CLEAN_TAG = "|clean1"
REPORT_NAME = "shares_clean_report.json"
DRYRUN_REPORT_NAME = "shares_clean_report.dryrun.json"
RERUN_REPORT_NAME = "shares_clean_report.rerun.json"

INSTANT = "instant"
WAVG = "wavg"
WAVG_LOOKBACK_DAYS = 400
WINDOW = 5
BAND = 8.0
RESCALE_TOL = 0.15
RESCALE_FACTORS: tuple[tuple[float, str], ...] = ((1_000.0, "1e3"), (1_000_000.0, "1e6"))
AGREE_FACTOR = 2.0
CONFIRMATIONS = 2             # later agreeing observations needed after the first pending value
CONFIRMATIONS_FIRST = 1       # same, when the reference is a single provisional (first) value
MIN_REF_FOR_RESCALE = 3
MIN_PLAUSIBLE_SHARES = 5e5     # rule 4a: no listed common stock has fewer; 'in thousands' counts (8932 for 8.9M) fall here
MAX_PLAUSIBLE_SHARES = 3e10    # rule 4a: largest real US count ~2.4e10 (NVDA); larger = unit/ADS error
INTRA_MIN_OTHERS = 2          # rule 2c: other instant rows of the same filing needed as evidence
DEVIATION_FACTOR = 3.0
DEVIATION_MIN_CAP = 20e9

#: Explicit genuine second common classes: ticker -> the CIK's primary ticker it is a class of.
GENUINE_SECOND_CLASS: dict[str, str] = {
    "GOOG": "GOOGL", "FWONK": "FWONA", "FOX": "FOXA", "NWS": "NWSA", "Z": "ZG",
    "KELYB": "KELYA", "SENEB": "SENEA", "BELFB": "BELFA", "DGICB": "DGICA", "RUSHB": "RUSHA",
    "LBTYB": "LBTYA", "LBTYK": "LBTYA", "LBRDK": "LBRDA", "BATRK": "BATRA", "GLIBK": "GLIBA",
    "LLYVK": "LLYVA", "RDIB": "RDI", "CENTA": "CENT", "UONEK": "UONE", "METCB": "METC",
    "LILAK": "LILA",
}
#: Suffixes of a derivative security (warrant/unit/right) appended to the common ticker.
DERIVATIVE_SUFFIXES: tuple[str, ...] = ("W", "WS", "WW", "U", "R", "RT")

_ADR_SOURCE_RE = re.compile(r"1\s*ADS\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ordinary\s+shares?", re.IGNORECASE)
_IMPORTER_RESCALE_RE = re.compile(r"\|rescaledx([0-9]+)")


class CleanError(Exception):
    """Unusable input (e.g. a file with mixed cleaned/uncleaned rows). Never swallowed."""


# --------------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------------
def concept_kind(source: str) -> str:
    """``'wavg'`` for the weighted-average concept, else ``'instant'``; only the part before the first ``|`` counts."""
    return WAVG if "WeightedAverage" in str(source).split("|", 1)[0] else INSTANT


def sid_parts(sid: str) -> tuple[str, str]:
    """``'US:0001652044:GOOGL'`` -> ``('0001652044', 'GOOGL')``; other formats -> ``(sid, sid)``."""
    p = sid.split(":")
    return (p[1], ":".join(p[2:])) if len(p) >= 3 and p[2] else (sid, sid)


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["asof", "period_end"], kind="mergesort").reset_index(drop=True)


def _plausible(v: float) -> bool:
    """Rule 4a: absolute sanity band for a share count (a function of the value alone, hence causal)."""
    return MIN_PLAUSIBLE_SHARES <= v <= MAX_PLAUSIBLE_SHARES


def _fmt_ratio(x: float) -> str:
    return f"{x:g}"


# --------------------------------------------------------------------------------------------------------
# rule 0: revert the importer's (non-causal) rescale marks
# --------------------------------------------------------------------------------------------------------
def revert_importer_rescale(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Undo ``|rescaledxK`` (value / K, mark removed). The importer decided them with the later neighbour too."""
    out = df.copy()
    n = 0
    shares = out["shares"].to_numpy(dtype=float).copy()
    src = out["source"].tolist()
    for i, s in enumerate(src):
        m = _IMPORTER_RESCALE_RE.search(s)
        if m:
            shares[i] = shares[i] / float(m.group(1))
            src[i] = _IMPORTER_RESCALE_RE.sub("", s)
            n += 1
    out["shares"] = shares
    out["source"] = src
    return out, n


# --------------------------------------------------------------------------------------------------------
# rule 2c: intra-filing scale check (same asof only -> causal)
# --------------------------------------------------------------------------------------------------------
def intra_filing_rescale(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Rule 2c (runs BEFORE the stale filter, on the comparatives of one filing).

    A filing carries several instant counts (cover page + the balance-sheet comparatives). If the row with the
    newest ``period_end`` is 1e3 / 1e6 (within 15 %) away from the median of >= 2 OTHER instant rows of the SAME
    ``asof`` that agree with each other (max/min < 8), it is rescaled to them (``|rescaled1e3`` / ``|rescaled1e6``).
    Uses only rows of its own ``asof``; this is what lets a wrong first cover-page count of a series (WTBA-like)
    be repaired without any later filing.
    """
    if len(df) == 0:
        return df.copy(), 0
    d = _sorted(df)
    kinds = np.array([concept_kind(s) for s in d["source"]])
    vals = d["shares"].to_numpy(dtype=float).copy()
    src = d["source"].tolist()
    n = 0
    for _, idx in d.groupby("asof", sort=False).indices.items():
        idx = [i for i in idx if kinds[i] == INSTANT]
        if len(idx) < INTRA_MIN_OTHERS + 1:
            continue
        top = max(idx, key=lambda i: d["period_end"].iat[i])
        others = [vals[i] for i in idx if i != top]
        if max(others) / min(others) >= BAND:
            continue
        m = float(median(others))
        if not _plausible(m):                  # e.g. balance sheet "in thousands": the cover page is the right one
            continue
        r = vals[top] / m
        for k, tag in RESCALE_FACTORS:
            for new in (vals[top] / k if abs(r / k - 1.0) <= RESCALE_TOL else None,
                        vals[top] * k if abs((1.0 / r) / k - 1.0) <= RESCALE_TOL else None):
                if new is not None and _plausible(new):
                    vals[top], src[top] = new, src[top] + f"|rescaled{tag}"
                    n += 1
                    break
            else:
                continue
            break
    d["shares"] = vals
    d["source"] = src
    return d, n


# --------------------------------------------------------------------------------------------------------
# rule 2: stale comparatives
# --------------------------------------------------------------------------------------------------------
def drop_stale(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Rule 2. Returns ``(frame, n_same_asof, n_regress)``. Causal: uses only rows with ``asof <=`` the row's own."""
    if len(df) == 0:
        return df.copy(), 0, 0
    d = _sorted(df)
    d["_kind"] = [concept_kind(s) for s in d["source"]]
    mx = d.groupby(["asof", "_kind"])["period_end"].transform("max")
    keep_a = (d["period_end"] == mx).to_numpy()
    n_same = int((~keep_a).sum())
    d = d[keep_a].reset_index(drop=True)
    keep = np.ones(len(d), dtype=bool)
    best: dict[str, Any] = {}
    asofs = d["asof"].to_numpy()
    pes = d["period_end"].to_numpy()
    kinds = d["_kind"].tolist()
    i = 0
    n = len(d)
    while i < n:
        j = i
        while j < n and asofs[j] == asofs[i]:
            j += 1
        for k in range(i, j):          # compare against rows of strictly earlier asof only
            b = best.get(kinds[k])
            if b is not None and pes[k] < b:
                keep[k] = False
        for k in range(i, j):
            if keep[k] and (kinds[k] not in best or pes[k] > best[kinds[k]]):
                best[kinds[k]] = pes[k]
        i = j
    n_reg = int((~keep).sum())
    return d[keep].drop(columns="_kind").reset_index(drop=True), n_same, n_reg


# --------------------------------------------------------------------------------------------------------
# rule 3: concept preference
# --------------------------------------------------------------------------------------------------------
def prefer_instant(df: pd.DataFrame, lookback_days: int = WAVG_LOOKBACK_DAYS) -> tuple[pd.DataFrame, int]:
    """Rule 3: drop a weighted-average row when an instant row has ``asof`` in ``[asof - lookback, asof]``."""
    if len(df) == 0:
        return df.copy(), 0
    d = _sorted(df)
    kinds = np.array([concept_kind(s) for s in d["source"]])
    asof = d["asof"].to_numpy().astype("datetime64[D]")
    inst = np.sort(asof[kinds == INSTANT])
    lb = np.timedelta64(lookback_days, "D")
    drop = np.zeros(len(d), dtype=bool)
    if inst.size:
        for i in np.nonzero(kinds == WAVG)[0]:
            lo = np.searchsorted(inst, asof[i] - lb, side="left")
            hi = np.searchsorted(inst, asof[i], side="right")
            if hi > lo:
                drop[i] = True
    return d[~drop].reset_index(drop=True), int(drop.sum())


# --------------------------------------------------------------------------------------------------------
# rule 4: causal scale filter
# --------------------------------------------------------------------------------------------------------
@dataclass
class ScaleResult:
    """Output of ``scale_filter``: kept row positions, new values/marks and counters."""

    keep: np.ndarray                  # bool (n,)
    values: np.ndarray                # float (n,) cleaned value (rescaled where marked)
    marks: list[str]                  # per row: '' or 'rescaled1e3' / 'rescaled1e6'
    counts: Counter = field(default_factory=Counter)
    switches: list[dict[str, Any]] = field(default_factory=list)


def _within(a: float, b: float, factor: float) -> bool:
    return b / factor <= a <= b * factor


def scale_filter(values: Iterable[float], asofs: Iterable[Any] | None = None) -> ScaleResult:
    """Rule 4 on a series ordered by ``asof`` (see module docstring). Pure; decision ``i`` uses values ``<= i`` only."""
    vals = [float(v) for v in values]
    asof_l = list(asofs) if asofs is not None else [None] * len(vals)
    n = len(vals)
    keep = np.zeros(n, dtype=bool)
    out = np.array(vals, dtype=float)
    marks = [""] * n
    c: Counter = Counter()
    switches: list[dict[str, Any]] = []
    window: list[float] = []
    pend: list[float] = []
    for i, v in enumerate(vals):
        if not window:
            if not _plausible(v):
                c["implausible_dropped"] += 1
                c["implausible_high"] += int(v > MAX_PLAUSIBLE_SHARES)
                continue
            window = [v]
            keep[i] = True
            c["accepted"] += 1
            continue
        ref = float(median(window))
        r = v / ref
        if 1.0 / BAND <= r <= BAND:
            if not _plausible(v):
                c["implausible_dropped"] += 1
                c["implausible_high"] += int(v > MAX_PLAUSIBLE_SHARES)
                continue
            keep[i] = True
            window.append(v)
            c["accepted"] += 1
            pend = []
        else:
            scaled: tuple[float, str] | None = None
            if len(window) >= MIN_REF_FOR_RESCALE:
                for k, tag in RESCALE_FACTORS:
                    cand = v / k if abs(r / k - 1.0) <= RESCALE_TOL else (
                        v * k if abs((1.0 / r) / k - 1.0) <= RESCALE_TOL else None)
                    if cand is not None and _plausible(cand):
                        scaled = (cand, tag)
                        break
            if scaled is not None:
                out[i], marks[i] = scaled
                keep[i] = True
                window.append(scaled[0])
                c["accepted"] += 1
                c["rescaled_" + scaled[1]] += 1
                pend = []
            elif not _plausible(v):
                c["implausible_dropped"] += 1
                c["implausible_high"] += int(v > MAX_PLAUSIBLE_SHARES)
            else:
                if pend and _within(v, pend[0], AGREE_FACTOR):
                    pend.append(v)
                else:
                    pend = [v]
                need = CONFIRMATIONS_FIRST if len(window) == 1 else CONFIRMATIONS
                if len(pend) - 1 >= need:
                    keep[i] = True
                    c["accepted"] += 1
                    c["level_switches"] += 1
                    if len(window) == 1:
                        c["unverifiable_first"] += 1
                    c["dropped_in_switch_run"] += len(pend) - 1
                    switches.append({"asof": asof_l[i], "ref_before": ref, "new_level": float(median(pend)),
                                     "ratio": float(median(pend)) / ref, "run_len": len(pend),
                                     "unverifiable_first": len(window) == 1})
                    window = list(pend)
                    pend = []
                else:
                    c["pending_dropped"] += 1
        if len(window) > WINDOW:
            window = window[-WINDOW:]
    return ScaleResult(keep, out, marks, c, switches)


# --------------------------------------------------------------------------------------------------------
# whole-series cleaning
# --------------------------------------------------------------------------------------------------------
@dataclass
class CleanResult:
    """Cleaned frame plus per-rule counters of one sid."""

    frame: pd.DataFrame
    counts: dict[str, int]
    switches: list[dict[str, Any]]
    skipped: bool = False


def _has_tag(source: str) -> bool:
    return str(source).endswith(CLEAN_TAG)


def clean_series(df: pd.DataFrame, adr_ratio: float | None = None) -> CleanResult:
    """Apply rules 0, 2, 3, 4, 5, 6 to the observations of one sid. Pure and causal in ``asof`` (module docstring).

    ``df``: columns ``asof, period_end, shares, source``. ``adr_ratio``: ordinary shares per ADS, or ``None``.
    A frame whose rows all carry ``|clean1`` is returned unchanged with ``skipped=True``; a mixed frame raises.
    """
    cols = ["asof", "period_end", "shares", "source"]
    n_in = len(df)
    if n_in:
        tagged = [_has_tag(s) for s in df["source"]]
        if all(tagged):
            return CleanResult(df.copy(), {"rows_in": n_in, "rows_out": n_in}, [], True)
        if any(tagged):
            raise CleanError("mixed cleaned/uncleaned rows (some sources already end with |clean1)")
    counts: dict[str, int] = {"rows_in": n_in}
    d = _sorted(df[cols])
    d, counts["importer_rescale_reverted"] = revert_importer_rescale(d)
    if adr_ratio is not None and len(d):       # static per-sid factor (no data dependence) -> causality unaffected
        d = d.copy()
        d["shares"] = d["shares"].to_numpy(dtype=float) / float(adr_ratio)
    d, counts["r2c_intra_filing_rescaled"] = intra_filing_rescale(d)
    d, counts["r2_stale_same_asof"], counts["r2_stale_regress"] = drop_stale(d)
    d, counts["r3_wavg_dropped"] = prefer_instant(d)
    res = scale_filter(d["shares"].to_numpy(dtype=float), d["asof"].tolist()) if len(d) else ScaleResult(
        np.zeros(0, bool), np.zeros(0), [], Counter())
    d = d.copy()
    d["shares"] = res.values
    d["source"] = [s + (f"|rescaled{m}" if m else "") for s, m in zip(d["source"], res.marks)]
    d = d[res.keep].reset_index(drop=True)
    rc = res.counts
    counts["r4_rescaled_1e3"] = rc["rescaled_1e3"]
    counts["r4_rescaled_1e6"] = rc["rescaled_1e6"]
    counts["r4a_implausible_dropped"] = rc["implausible_dropped"]
    counts["r4a_implausible_high"] = rc["implausible_high"]
    counts["r4_pending_dropped"] = rc["pending_dropped"]
    counts["r4_level_switches"] = rc["level_switches"]
    counts["r4_dropped_in_switch_run"] = rc["dropped_in_switch_run"]
    counts["r4_unverifiable_first"] = rc["unverifiable_first"]
    counts["r5_adr_rows"] = 0
    if adr_ratio is not None and len(d):
        d["source"] = [s + f"|adr{_fmt_ratio(adr_ratio)}" for s in d["source"]]
        counts["r5_adr_rows"] = len(d)
    ok = np.isfinite(d["shares"].to_numpy(dtype=float)) & (d["shares"].to_numpy(dtype=float) > 0)
    counts["r6_invalid_dropped"] = int((~ok).sum())
    d = d[ok]
    before = len(d)
    d = _sorted(d).drop_duplicates(["asof", "period_end"], keep="last").reset_index(drop=True)
    counts["r6_duplicate_dropped"] = before - len(d)
    d["source"] = [s + CLEAN_TAG for s in d["source"]]
    counts["rows_out"] = len(d)
    return CleanResult(d[cols].reset_index(drop=True), counts, res.switches)


# --------------------------------------------------------------------------------------------------------
# rule 1: secondary sids
# --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Decision:
    """Keep/remove decision of one sid with a human-readable reason."""

    action: str          # 'keep' | 'remove'
    category: str
    reason: str
    cik: str = ""
    ticker: str = ""
    primary: str = ""


def _is_placeholder(first: Any, last: Any, placeholder: Any) -> bool:
    return pd.Timestamp(first) == pd.Timestamp(last) == pd.Timestamp(placeholder)


def classify_secondaries(identity: pd.DataFrame,
                         placeholder: Any = ti.PLACEHOLDER_DATE,
                         genuine: Mapping[str, str] = GENUINE_SECOND_CLASS) -> dict[str, Decision]:
    """Rule 1 decisions for every sid of ``identity`` (columns ``sid, first_date, last_date``).

    Price coverage = identity dates other than the importer's placeholder. Per CIK: all sids covered -> all kept;
    a covered sid that is a warrant/unit/right of an uncovered sid's ticker is removed and the shorter ticker is
    kept ("common behind a derivative primary"); other uncovered sids are kept only if listed in ``genuine`` with
    the matching primary ticker, otherwise removed with the reason ``suffix_of_primary`` (ticker extends the
    primary: preferred/warrant/note/unit/right) or ``unrelated_ticker`` (rename, old SPAC ticker, note, ...).
    """
    groups: dict[str, list[tuple[str, str, bool]]] = {}
    for sid, fd, ld in zip(identity["sid"], identity["first_date"], identity["last_date"]):
        cik, tk = sid_parts(sid)
        groups.setdefault(cik, []).append((sid, tk, not _is_placeholder(fd, ld, placeholder)))
    out: dict[str, Decision] = {}
    for cik, members in groups.items():
        covered = [m for m in members if m[2]]
        uncovered = [m for m in members if not m[2]]
        if len(members) == 1 or not uncovered:
            for sid, tk, _ in members:
                out[sid] = Decision("keep", "primary" if len(members) == 1 else "all_covered",
                                    "single sid" if len(members) == 1 else "every ticker of the CIK has price coverage",
                                    cik, tk, tk)
            continue
        prim = covered if covered else [min(uncovered, key=lambda m: (len(m[1]), m[1]))]
        prim_sids = {m[0] for m in prim}
        prim_tk = [m[1] for m in prim]
        swapped: set[str] = set()
        for psid, ptk, _ in prim:                       # derivative primary (ENTXW with common ENTX)
            for usid, utk, _c in uncovered:
                if len(ptk) > len(utk) and ptk.startswith(utk) and ptk[len(utk):] in DERIVATIVE_SUFFIXES:
                    out[psid] = Decision("remove", "derivative_primary",
                                         f"snapshot primary {ptk} is a derivative (suffix {ptk[len(utk):]}) of {utk}",
                                         cik, ptk, utk)
                    out[usid] = Decision("keep", "common_behind_derivative_primary",
                                         f"common stock behind derivative primary {ptk}; shares kept, bars/identity need review",
                                         cik, utk, ptk)
                    swapped.add(psid)
                    swapped.add(usid)
        for sid, tk, _ in members:
            if sid in swapped:
                continue
            if sid in prim_sids:
                out[sid] = Decision("keep", "primary", "price-covered primary", cik, tk, tk)
                continue
            gp = genuine.get(tk)
            if gp is not None and gp in prim_tk:
                out[sid] = Decision("keep", "genuine_second_class", f"second common class of {gp}", cik, tk, gp)
                continue
            ext = [p for p in prim_tk if tk.startswith(p) and len(tk) > len(p)]
            if ext:
                out[sid] = Decision("remove", "suffix_of_primary",
                                    f"ticker extends primary {ext[0]} by '{tk[len(ext[0]):]}' (preferred/warrant/note/unit/right)",
                                    cik, tk, ext[0])
            else:
                out[sid] = Decision("remove", "unrelated_ticker",
                                    f"no price coverage and not a listed common class of {prim_tk} (rename/old ticker/preferred/note)",
                                    cik, tk, prim_tk[0] if prim_tk else "")
    return out


# --------------------------------------------------------------------------------------------------------
# rule 5: ADR file
# --------------------------------------------------------------------------------------------------------
def load_adr_ratios(path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    """Read ``adr_ratios.csv`` -> ``({sid: ratio}, info)``. Ambiguous rows are not applied and are listed in ``info``."""
    info: dict[str, Any] = {"path": str(path), "columns": [], "applied": [], "ambiguous": [], "status": "ok",
                            "meaning": ("ratio = ordinary shares per ADS (verified by the 'source' text "
                                        "'1 ADS = <ratio> ordinary shares'); price is per ADS, so shares = ordinary / ratio")}
    if not path.exists():
        info["status"] = "file_missing"
        return {}, info
    df = pd.read_csv(path)
    info["columns"] = list(df.columns)
    need = {"cik", "ticker", "ratio", "source"}
    if not need.issubset(df.columns):
        info["status"] = "unexpected_columns"
        return {}, info
    out: dict[str, float] = {}
    for row in df.itertuples(index=False):
        try:
            ratio = float(row.ratio)
            cik = int(row.cik)
        except (TypeError, ValueError):
            info["ambiguous"].append({"row": str(tuple(row)), "why": "non-numeric cik/ratio"})
            continue
        m = _ADR_SOURCE_RE.search(str(row.source))
        if not (math.isfinite(ratio) and ratio > 0) or m is None or not math.isclose(float(m.group(1)), ratio):
            info["ambiguous"].append({"cik": cik, "ticker": str(row.ticker), "ratio": ratio, "source": str(row.source),
                                      "why": "source text does not state '1 ADS = <ratio> ordinary shares'"})
            continue
        sid = f"US:{cik:010d}:{str(row.ticker).strip().upper()}"
        out[sid] = ratio
        info["applied"].append({"sid": sid, "ratio": ratio, "source": str(row.source), "verified": str(getattr(row, "verified", ""))})
    return out, info


LAB_ADS_CSV = "ads_ratios_lab.csv"


def load_lab_ads_ratios(path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    """Read ``ads_ratios_lab.csv`` -> ``({sid: ratio}, info)``; only ``ads_ratio`` / ``ads_ratio_derived`` rows are applied."""
    info: dict[str, Any] = {"path": str(path), "status": "ok", "applied": [], "rule_counts": {}}
    if not path.exists():
        info["status"] = "file_missing"
        return {}, info
    df = pd.read_csv(path)
    need = {"sid", "ratio", "rule"}
    if not need.issubset(df.columns):
        info["status"] = "unexpected_columns"
        return {}, info
    info["rule_counts"] = {str(k): int(v) for k, v in df["rule"].value_counts().items()}
    out: dict[str, float] = {}
    for r in df[df["rule"].isin(["ads_ratio", "ads_ratio_derived"])].itertuples(index=False):
        ratio = float(r.ratio)
        if math.isfinite(ratio) and ratio > 0 and ratio != 1.0:
            out[str(r.sid)] = ratio
            info["applied"].append({"sid": str(r.sid), "ratio": ratio})
    return out, info


def load_yahoo_ref(path: Path) -> dict[str, dict[str, float]]:
    """``{ticker: {'market_cap', 'last_price'}}`` from the ``ads_ratio`` cache (report comparison only)."""
    if not path.exists():
        return {}
    d = json.loads(path.read_text(encoding="utf-8")).get("tickers", {})
    out = {}
    for t, r in d.items():
        cap, px = r.get("market_cap"), r.get("last_price")
        if isinstance(cap, (int, float)) and isinstance(px, (int, float)) and cap > 0 and px > 0:
            out[t] = {"market_cap": float(cap), "last_price": float(px)}
    return out


# --------------------------------------------------------------------------------------------------------
# store-level pass
# --------------------------------------------------------------------------------------------------------
def _read_snapshot(tdir: Path) -> pd.DataFrame | None:
    p = tdir / "live_snapshot.parquet"
    if not p.exists():
        return None
    s = pd.read_parquet(p)
    return s[["cik", "ticker", "close", "mcap"]].copy()


def plan_store(sids: list[str] | None, identity: pd.DataFrame | None, adr: Mapping[str, float]
               ) -> dict[str, Any]:
    """Compute everything in memory (nothing written). Returns the plan used by ``apply_plan`` and the report."""
    all_sids = store.list_sids("shares")
    target = all_sids if sids is None else [s for s in sids if s in set(all_sids)]
    decisions = classify_secondaries(identity) if identity is not None else {}
    removed: list[str] = []
    removed_rows = 0
    results: dict[str, CleanResult] = {}
    for sid in target:
        dec = decisions.get(sid)
        if dec is not None and dec.action == "remove":
            removed.append(sid)
            removed_rows += len(store.read_shares(sid))
            continue
        raw = store.read_shares(sid)
        results[sid] = clean_series(raw, adr.get(sid))
    return {"target": target, "decisions": decisions, "removed_secondary": removed,
            "removed_secondary_rows": removed_rows, "results": results}


def apply_plan(plan: Mapping[str, Any]) -> dict[str, list[str]]:
    """Write the cleaned files / delete removed files. Returns ``{'written', 'deleted_secondary', 'deleted_empty'}``."""
    written, del_sec, del_empty = [], [], []
    for sid in plan["removed_secondary"]:
        p = store.shares_path(sid)
        if p.exists():
            p.unlink()
        del_sec.append(sid)
    for sid, res in plan["results"].items():
        if res.skipped:
            continue
        if len(res.frame) == 0:
            p = store.shares_path(sid)
            if p.exists():
                p.unlink()
            del_empty.append(sid)
        else:
            store.write_shares(sid, res.frame)
            written.append(sid)
    return {"written": written, "deleted_secondary": del_sec, "deleted_empty": del_empty}


def latest_rows(results: Mapping[str, CleanResult]) -> dict[str, dict[str, Any]]:
    """Latest cleaned row per sid with rows (panel rule: latest ``asof``, ties -> latest ``period_end``)."""
    out: dict[str, dict[str, Any]] = {}
    for sid, r in results.items():
        if len(r.frame):
            row = r.frame.iloc[-1]
            out[sid] = {"asof": row["asof"].date().isoformat(), "period_end": row["period_end"].date().isoformat(),
                        "shares": float(row["shares"]), "source": str(row["source"])}
    return out


def size_table(latest: Mapping[str, Mapping[str, Any]], snapshot: pd.DataFrame | None, n: int = 60,
               adr: Mapping[str, float] | None = None,
               yahoo: Mapping[str, Mapping[str, float]] | None = None) -> list[dict[str, Any]]:
    """Top ``n`` sids by implied cap = ``latest shares * price`` (company-level shares: sids of one CIK repeat).

    Price: Yahoo ``last_price`` when ``yahoo`` has the ticker (same date as Yahoo's ``market_cap``), else the
    terminal snapshot close. ``ratio_vs_yahoo`` compares with Yahoo's market cap (which may count a single class
    for multi-class companies), ``ratio_vs_snapshot`` with the snapshot cap (own shares from the same SEC source).
    """
    price: dict[int, tuple[str, float, float]] = {}
    if snapshot is not None:
        for r in snapshot.itertuples(index=False):
            if r.close is not None and np.isfinite(r.close):
                price[int(r.cik)] = (str(r.ticker), float(r.close), float(r.mcap) if np.isfinite(r.mcap) else float("nan"))
    yahoo = yahoo or {}
    rows = []
    for sid, lr in latest.items():
        cik, tk = sid_parts(sid)
        pr = price.get(int(cik)) if cik.isdigit() else None
        y = yahoo.get(tk)
        implied_snap = lr["shares"] * pr[1] if pr else float("nan")
        implied_y = lr["shares"] * y["last_price"] if y else float("nan")
        implied = implied_y if y else implied_snap
        rows.append({"sid": sid, "ticker": tk, "shares": lr["shares"], "asof": lr["asof"], "source": lr["source"],
                     "close": pr[1] if pr else None, "yahoo_price": y["last_price"] if y else None,
                     "price_basis": "yahoo" if y else ("snapshot" if pr else None),
                     "implied_mcap": implied, "implied_mcap_snapshot_price": implied_snap,
                     "snapshot_mcap": pr[2] if pr else None, "yahoo_mcap": y["market_cap"] if y else None,
                     "ratio_vs_snapshot": (implied_snap / pr[2]) if pr and pr[2] and pr[2] > 0 else None,
                     "ratio_vs_yahoo": (implied_y / y["market_cap"]) if y else None})
    has_price = snapshot is not None or bool(yahoo)
    key = (lambda r: r["implied_mcap"]) if has_price else (lambda r: r["shares"])
    rows = [r for r in rows if not has_price or math.isfinite(r["implied_mcap"])]
    rows.sort(key=key, reverse=True)
    return rows[:n]


def deviations(rows: Iterable[Mapping[str, Any]], min_cap: float = DEVIATION_MIN_CAP,
               factor: float = DEVIATION_FACTOR, ratio_key: str = "ratio_vs_snapshot") -> list[dict[str, Any]]:
    """Sids with implied cap > ``min_cap`` whose implied/snapshot ratio is above ``factor`` or below ``1/factor``."""
    out = []
    for r in rows:
        q = r.get(ratio_key)
        if q is not None and r["implied_mcap"] > min_cap and (q > factor or q < 1.0 / factor):
            out.append(dict(r))
    return out


def _sum_counts(per_sid: Mapping[str, Mapping[str, int]]) -> dict[str, int]:
    tot: Counter = Counter()
    for c in per_sid.values():
        for k, v in c.items():
            tot[k] += int(v)
    return dict(tot)


_FOREIGN_NAME_RE = re.compile(r"\b(PLC|LTD|LIMITED|N\.?V\.?|S\.?A\.?|AG|SE|ADR|ADS)\b", re.IGNORECASE)


def ads_suspects(rows: Iterable[Mapping[str, Any]], names: Mapping[str, str], min_cap: float = 2e9,
                 adr_sids: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Report-only heuristic: foreign-looking issuer names (plc/ltd/N.V./...) with a large implied cap whose SEC share
    count may be ordinary shares while the price is per ADS. NOT used for any keep/drop/scale decision."""
    done = set(adr_sids)
    out = []
    for r in rows:
        nm = names.get(r["sid"], "")
        if r["sid"] not in done and r["implied_mcap"] > min_cap and _FOREIGN_NAME_RE.search(nm):
            out.append({"sid": r["sid"], "ticker": r["ticker"], "name": nm, "shares": r["shares"],
                        "implied_mcap": r["implied_mcap"], "snapshot_mcap": r["snapshot_mcap"]})
    return out


def build_report(plan: Mapping[str, Any], applied: Mapping[str, list[str]], adr_info: Mapping[str, Any],
                 snapshot: pd.DataFrame | None, dry_run: bool, rows_before: int, files_before: int,
                 runtime: float, names: Mapping[str, str] | None = None,
                 yahoo: Mapping[str, Mapping[str, float]] | None = None,
                 lab_rows: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    results: Mapping[str, CleanResult] = plan["results"]
    cleaned = {s: r for s, r in results.items() if not r.skipped}
    skipped = [s for s, r in results.items() if r.skipped]
    per_sid = {s: r.counts for s, r in cleaned.items()}
    tot = _sum_counts(per_sid)
    dec = plan["decisions"]
    dec_target = {s: dec[s] for s in plan["target"] if s in dec}
    removed_sec = plan["removed_secondary"]
    kept_second = sorted((s, d) for s, d in dec_target.items() if d.category in ("genuine_second_class", "all_covered"))
    kept_behind = [s for s, d in dec_target.items() if d.category == "common_behind_derivative_primary"]
    empty = [s for s, r in cleaned.items() if len(r.frame) == 0]
    survivors = {s: r for s, r in results.items() if len(r.frame)}
    latest = latest_rows(survivors)
    top_rows = size_table(latest, snapshot, n=10 ** 9, yahoo=yahoo)
    lab_rows = lab_rows or {}
    unresolved_big = [{**{k: r[k] for k in ("sid", "ticker", "shares", "asof", "implied_mcap", "yahoo_mcap", "ratio_vs_yahoo")},
                       "lab_rule": lab_rows[r["sid"]]["rule"], "ratio_raw": lab_rows[r["sid"]]["ratio_raw"],
                       "name": (names or {}).get(r["sid"], "")}
                      for r in top_rows
                      if r["implied_mcap"] > 5e9 and r["sid"] in lab_rows
                      and lab_rows[r["sid"]]["rule"] in ("unresolved", "minor_deviation", "no_yahoo", "no_sec")]
    top60 = top_rows[:60]
    top40 = top_rows[:40]
    switches = [{"sid": s, **{k: (v if not isinstance(v, (pd.Timestamp, np.datetime64)) else str(pd.Timestamp(v).date()))
                              for k, v in sw.items()}}
                for s, r in cleaned.items() for sw in r.switches]
    for sw in switches:
        if sw.get("asof") is not None and not isinstance(sw["asof"], str):
            sw["asof"] = str(pd.Timestamp(sw["asof"]).date())
    rescaled_latest = [{"sid": s, "shares": lr["shares"], "asof": lr["asof"], "source": lr["source"]}
                       for s, lr in latest.items() if "|rescaled1e" in lr["source"] and s in cleaned]
    rows_after = sum(len(r.frame) for r in survivors.values())
    n_with_shares_after = len(survivors)
    after_dir = len(store.list_sids("shares")) if not dry_run else (len(plan["target"]) - len(removed_sec) - len(empty))
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "rule_order": ["1 secondary sids", "0 revert importer rescale", "2 stale comparatives", "3 concept preference",
                       "4 causal scale filter", "5 ADR ratio", "6 final sanity"],
        "counts": {
            "files_before": files_before, "rows_before": rows_before,
            "files_considered": len(plan["target"]), "files_cleaned": len(cleaned), "files_skipped_already_clean": len(skipped),
            "files_removed_secondary": len(removed_sec), "files_removed_empty": len(empty),
            "sids_with_shares_after": n_with_shares_after, "sids_with_shares_after_on_disk": after_dir,
            "rows_after": rows_after,
        },
        "per_rule": {
            "r1_secondary_sids_removed": len(removed_sec),
            "r1_secondary_rows_removed": plan["removed_secondary_rows"],
            "r0_importer_rescale_reverted": tot.get("importer_rescale_reverted", 0),
            "r2c_intra_filing_rescaled": tot.get("r2c_intra_filing_rescaled", 0),
            "r2_stale_same_asof_dropped": tot.get("r2_stale_same_asof", 0),
            "r2_stale_regress_dropped": tot.get("r2_stale_regress", 0),
            "r3_weighted_average_dropped": tot.get("r3_wavg_dropped", 0),
            "r4_rescaled_1e3": tot.get("r4_rescaled_1e3", 0),
            "r4_rescaled_1e6": tot.get("r4_rescaled_1e6", 0),
            "r4a_implausible_dropped": tot.get("r4a_implausible_dropped", 0),
            "r4a_implausible_high": tot.get("r4a_implausible_high", 0),
            "r4_pending_dropped": tot.get("r4_pending_dropped", 0),
            "r4_level_switches": tot.get("r4_level_switches", 0),
            "r4_dropped_in_switch_run": tot.get("r4_dropped_in_switch_run", 0),
            "r4_unverifiable_first": tot.get("r4_unverifiable_first", 0),
            "r5_adr_rows": tot.get("r5_adr_rows", 0),
            "r6_invalid_dropped": tot.get("r6_invalid_dropped", 0),
            "r6_duplicate_dropped": tot.get("r6_duplicate_dropped", 0),
            "sids_with_level_switch": sum(1 for c in per_sid.values() if c.get("r4_level_switches")),
            "sids_with_rescale": sum(1 for c in per_sid.values() if c.get("r4_rescaled_1e3") or c.get("r4_rescaled_1e6")),
            "sids_with_pending_drop": sum(1 for c in per_sid.values() if c.get("r4_pending_dropped")),
        },
        "secondary": {
            "removed": [{"sid": s, "ticker": dec[s].ticker, "primary": dec[s].primary, "category": dec[s].category,
                         "reason": dec[s].reason} for s in removed_sec],
            "kept_second_classes": [{"sid": s, "ticker": d.ticker, "primary": d.primary, "category": d.category, "reason": d.reason}
                                    for s, d in kept_second],
            "kept_common_behind_derivative_primary": kept_behind,
            "removed_by_category": dict(Counter(dec[s].category for s in removed_sec)),
        },
        "removed_empty_sids": empty,
        "adr": dict(adr_info),
        "level_switches": switches,
        "implausibly_large_observations_by_sid": sorted(
            ({"sid": s_, "n": c_["r4a_implausible_high"]} for s_, c_ in per_sid.items() if c_.get("r4a_implausible_high")),
            key=lambda x: -x["n"])[:100],
        "unverifiable_first_sids": [s for s, c in per_sid.items() if c.get("r4_unverifiable_first")],
        "latest_row_rescaled": rescaled_latest,
        "top40_by_latest_implied_size": top40,
        "top60_table": top60,
        "deviations_gt3x_cap_gt20B": deviations(top_rows, ratio_key="ratio_vs_yahoo"),
        "deviations_gt3x_cap_gt20B_vs_snapshot": deviations(top_rows),
        "deviations_gt3x_cap_gt2B": deviations(top_rows, min_cap=2e9, ratio_key="ratio_vs_yahoo")[:150],
        "unresolved_ads_table_rows_implied_gt5B": unresolved_big,
        "yahoo_reference_available": bool(yahoo),
        "ads_suspects_report_only": ads_suspects(top_rows, names or {}, adr_sids=[x["sid"] for x in adr_info.get("applied", []) + adr_info.get("applied_lab", [])])[:60],
        "sids_latest_asof_before_2025_07_31": sum(1 for lr in latest.values() if lr["asof"] < "2025-07-31"),
        "snapshot_available": snapshot is not None,
        "per_sid": per_sid,
        "skipped_already_clean": skipped,
        "files": {k: len(v) for k, v in applied.items()},
        "runtime_seconds": round(runtime, 1),
        "limitations": [
            "causal filter: a genuine level jump (split, large issuance) is recognised after two dropped filings",
            "first value of a series cannot be verified causally (unverifiable_first)",
            "shares-only rules cannot flag a smooth series that is wrong in unit (AKTX-like); snapshot shares come from the same SEC source and are not an independent check",
            "ADR ratio is a single 2026 fact applied to all history; ratio file covers only the tickers it lists",
            "company-level shares: kept second classes carry the whole company's count, so their implied cap double counts",
            "rule 3 drops weighted averages for 400 days after an instant count even if the instant was later judged an outlier",
        ],
    }


def _jsonable(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(o).date())
    raise TypeError(f"not serialisable: {type(o)}")


def _clean_floats(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _clean_floats(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean_floats(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write_report(path: Path, report: Mapping[str, Any]) -> None:
    """UTF-8 JSON, non-finite floats as null."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_floats(dict(report)), indent=1, default=_jsonable, ensure_ascii=False),
                    encoding="utf-8")


def run(sids: list[str] | None = None, dry_run: bool = False, tdir: Path | None = None,
        adr_file: Path | None = None, lab_ads_file: Path | None = None) -> dict[str, Any]:
    """Clean the shares files of the current data dir; returns the report (also written to disk)."""
    import time
    t0 = time.time()
    tdir = tdir or ti.terminal_dir()
    all_sids = store.list_sids("shares")
    if not all_sids:
        raise CleanError("no shares files found")
    rows_before = sum(len(store.read_shares(s)) for s in all_sids)
    identity = store.read_identity()
    adr, adr_info = load_adr_ratios(adr_file or (tdir / "adr_ratios.csv"))
    lab_path = lab_ads_file or (labcfg.data_dir() / LAB_ADS_CSV)
    lab_adr, lab_info = load_lab_ads_ratios(lab_path)
    adr_info["lab_table"] = {"path": lab_info["path"], "status": lab_info["status"], "rule_counts": lab_info["rule_counts"],
                             "n_applied": len(lab_adr)}
    overridden = sorted(set(adr) & set(lab_adr))
    adr_info["lab_overrides_terminal"] = [{"sid": x, "terminal": adr[x], "lab": lab_adr[x]} for x in overridden]
    adr = {**adr, **lab_adr}                                   # lab table takes precedence
    adr_info["applied_lab"] = lab_info["applied"]
    lab_rows: dict[str, dict[str, Any]] = {}
    if lab_path.exists():
        lt = pd.read_csv(lab_path)
        lab_rows = {str(r.sid): {"rule": str(r.rule), "ratio_raw": None if pd.isna(r.ratio_raw) else float(r.ratio_raw)}
                    for r in lt.itertuples(index=False)}
    yahoo = load_yahoo_ref(labcfg.data_dir() / "yahoo_ref_shares.json")
    snapshot = _read_snapshot(tdir)
    plan = plan_store(sids, identity, adr)
    applied = {"written": [], "deleted_secondary": [], "deleted_empty": []}
    if not dry_run:
        applied = apply_plan(plan)
    names = dict(zip(identity["sid"], identity["name"]))
    rep = build_report(plan, applied, adr_info, snapshot, dry_run, rows_before, len(all_sids), time.time() - t0, names, yahoo, lab_rows)
    nothing = not dry_run and rep["counts"]["files_cleaned"] == 0 and rep["counts"]["files_removed_secondary"] == 0
    name = DRYRUN_REPORT_NAME if dry_run else (RERUN_REPORT_NAME if nothing else REPORT_NAME)
    path = labcfg.data_dir() / name
    write_report(path, rep)
    rep["report_path"] = str(path)
    return rep


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exit code 0 ok, 2 unusable input."""
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.shares_clean", description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="compute and report, write no store file")
    ap.add_argument("--sids", nargs="+", default=None, help="only these sids")
    ap.add_argument("--terminal-dir", default=None, help="override terminal data folder (read only)")
    ap.add_argument("--adr-file", default=None, help="override adr_ratios.csv path")
    ap.add_argument("--lab-ads-file", default=None, help="override <data dir>/ads_ratios_lab.csv")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        rep = run(args.sids, args.dry_run, Path(args.terminal_dir) if args.terminal_dir else None,
                  Path(args.adr_file) if args.adr_file else None,
                  Path(args.lab_ads_file) if args.lab_ads_file else None)
    except (CleanError, store.StoreError) as exc:
        sys.stderr.write(f"shares_clean: {exc}\n")
        return 2
    c, p = rep["counts"], rep["per_rule"]
    sys.stdout.write(
        f"{'DRY RUN ' if args.dry_run else ''}files {c['files_before']} -> {c['sids_with_shares_after']} "
        f"rows {c['rows_before']} -> {c['rows_after']} cleaned={c['files_cleaned']} skipped={c['files_skipped_already_clean']} "
        f"secondary_removed={p['r1_secondary_sids_removed']} switches={p['r4_level_switches']} "
        f"rescaled={p['r4_rescaled_1e3'] + p['r4_rescaled_1e6']} report={rep['report_path']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
