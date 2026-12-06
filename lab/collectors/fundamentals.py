"""Point-in-time fundamentals from SEC XBRL ``companyfacts`` documents (no network).

Run::

    python -m lab.collectors.fundamentals --identity PATH [--excluded CSV] [--terminal-dir DIR] [--limit N]
                                          [--dry-run]

Source
------
The ``companyfacts`` JSON documents (``https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json``) that the old
``terminal`` project already downloaded into ``<terminal data dir>/cache.sqlite`` (key
``edgar::companyfacts::<CIK10>``, primary-key lookups only, opened read only; see ``terminal_import.CacheReader``).
The cache was filled around 2026-08-04, so facts filed after that date are absent. Every entry of a fact carries
``filed`` (filing date), ``accn`` (accession number), ``form`` and the filing's ``fy``/``fp``.

Output (``store.write_fundamentals``; one file per sid, the same company-level series for every sid of a CIK)
-----------------------------------------------------------------------------------------------------------
One row per (canonical fact, filing): ``asof`` = ``filed``, ``period_start`` (null for instants), ``period_end``,
``fiscal_period``, ``concept``, ``value``, ``unit``, ``form``, ``accn``, ``source`` (``us-gaap:<tag>``).
A value that a later filing repeats (comparative column) or restates is another row with that later ``asof``;
nothing is overwritten, so ``known_at(df, t)`` gives exactly what was public on ``t``.

PIT / causality
---------------
Every decision (fiscal-period label, tag choice, drops) is made inside ONE filing (one ``accn``) from that
filing's own entries only. Hence ``build_rows(doc restricted to filed <= c) == build_rows(doc)[asof <= c]``
(prefix invariance, tested). In particular the tag is chosen per filing, never "the tag this company uses most".

Fiscal period of a fact (``fp`` is the FILING's period, not the fact's: a 10-K carries quarter values and old
comparatives, all tagged ``fp=FY``)
------------------------------------------------------------------------------------------------------------
1. Filing period end ``doc_end`` = the latest ``end`` among the filing's mapped entries whose count is >= 20 % of
   the most frequent ``end`` (drops the odd subsequent-event fact dated after the balance sheet). dei facts (cover
   page date) are not used.
2. Filing fiscal quarter ``q_doc``: 4 for annual forms (10-K, 20-F, 40-F and amendments/transition variants);
   for 10-Q forms the longest duration (3/6/9 months) among flow entries ending at ``doc_end`` gives 1/2/3,
   falling back to ``fp`` (Q1..Q3) when the filing has no flow facts.
3. A fact ending ``d`` days before ``doc_end`` lies ``k = round(d / 91.31)`` fiscal quarters earlier (must be
   within 20 days of that grid, which allows 52/53-week years); its quarter is ``q_doc - k`` (mod 4).
4. Duration bands (days ``end - start``): 3 months 75..105, 6 months 165..200, 9 months 255..290,
   12 months 340..380. Labels: instants ``Q1/Q2/Q3`` or ``FY`` (fiscal year-end balance); flows ``Q1..Q4``
   (3 months), ``6M`` (YTD ending Q2), ``9M`` (YTD ending Q3), ``FY`` (12 months ending Q4). Anything else
   (trailing twelve months ending Q2, transition periods, odd durations, facts after ``doc_end``) is dropped and
   counted. 10-Q cash-flow statements are usually YTD only, hence the ``6M``/``9M`` rows.

Tag mapping (``CONCEPT_MAP``; priority order, first present in the filing wins)
------------------------------------------------------------------------------
Only totals are mapped; components are never summed (``source`` must stay one original tag). Different
quantities are listed only as late fallbacks and the ``source`` column tells which one was used. A tag with a
``blocked_by`` list is used only when none of those tags is reported for the same period in the same filing
(e.g. ``CostOfGoodsSold`` is a total for goods companies but only a part when ``CostOfServices`` is also
reported). Frequencies (share of a random 300-CIK sample of this universe reporting the tag at all / since 2020)
were checked on 2026-11-28 and are given for orientation.

=========================  ==========================================================================================
concept                    us-gaap tags, best first
=========================  ==========================================================================================
total_assets               Assets (99 %)
total_liabilities          Liabilities (91 %; many filers report no total -> use liabilities_and_equity - equity)
liabilities_and_equity     LiabilitiesAndStockholdersEquity (98 %)
book_equity                StockholdersEquity (parent) > StockholdersEquityIncludingPortionAttributableToNoncontrolling
                           Interest
cash                       CashAndCashEquivalentsAtCarryingValue > Cash > CashCashEquivalentsRestrictedCashAndRestricted
                           CashEquivalents (includes restricted cash) > CashAndDueFromBanks (banks)
current_assets             AssetsCurrent
current_liabilities        LiabilitiesCurrent
debt_total                 DebtLongtermAndShorttermCombinedAmount > DebtAndCapitalLeaseObligations (rare, ~10 %)
debt_long_term_total       LongTermDebt (incl. current maturities) > LongTermDebtAndCapitalLeaseObligationsIncluding
                           CurrentMaturities
debt_long_term_noncurrent  LongTermDebtNoncurrent > LongTermDebtAndCapitalLeaseObligations
debt_long_term_current     LongTermDebtCurrent > LongTermDebtAndCapitalLeaseObligationsCurrent
debt_current               DebtCurrent (all current debt)
short_term_borrowings      ShortTermBorrowings
revenue                    Revenues > RevenueFromContractWithCustomerExcludingAssessedTax > RevenueFromContractWith
                           CustomerIncludingAssessedTax > SalesRevenueNet (pre-2018) > SalesRevenueGoodsNet (unless
                           SalesRevenueServicesNet) > RevenuesNetOfInterestExpense (banks/brokers)
cost_of_revenue            CostOfRevenue > CostOfGoodsAndServicesSold > CostOfGoodsSold (pre-2018; unless
                           CostOfServices) > CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization
gross_profit               GrossProfit (49 %; not derived)
operating_income           OperatingIncomeLoss
net_income                 NetIncomeLoss (attributable to parent) > NetIncomeLossAvailableToCommonStockholdersBasic
                           (after preferred) > ProfitLoss (incl. noncontrolling interest)
operating_cash_flow        NetCashProvidedByUsedInOperatingActivities > NetCashProvidedByUsedInOperatingActivities
                           ContinuingOperations
capex                      PaymentsToAcquirePropertyPlantAndEquipment > PaymentsToAcquireProductiveAssets (positive =
                           cash paid)
depreciation_amortization  DepreciationDepletionAndAmortization > DepreciationAndAmortization > DepreciationAmortization
                           AndAccretionNet > Depreciation (depreciation only)
sga_expense                SellingGeneralAndAdministrativeExpense (44 %; G&A and S&M parts are not summed)
interest_expense           InterestExpense > InterestExpenseNonoperating > InterestAndDebtExpense > InterestExpenseDebt >
                           InterestExpenseOperating (banks/lenders moved from InterestExpense to this tag in 2024-25)
=========================  ==========================================================================================

Entry filters (all counted in the report): forms other than 10-K/10-Q/20-F/40-F families (8-K, S-1, ... ),
units that are not a 3-letter currency code, malformed dates/values, ``filed < end``, instant/flow mismatch.
Values are as reported (sign conventions of the tag; no scaling, no FX conversion).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from lab import labcfg, store
from lab.collectors.terminal_import import CacheReader, ImportErrorLab, terminal_dir

log = logging.getLogger(__name__)

REPORT_NAME = "fundamentals_report.json"
DRYRUN_REPORT_NAME = "fundamentals_report.dryrun.json"
NAMESPACE = "us-gaap"

#: concept -> ordered alternatives ``(tag, blocked_by)``; see the module docstring for the rationale.
CONCEPT_MAP: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "total_assets": (("Assets", ()),),
    "total_liabilities": (("Liabilities", ()),),
    "liabilities_and_equity": (("LiabilitiesAndStockholdersEquity", ()),),
    "book_equity": (("StockholdersEquity", ()),
                    ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", ())),
    "cash": (("CashAndCashEquivalentsAtCarryingValue", ()), ("Cash", ()),
             ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", ()), ("CashAndDueFromBanks", ())),
    "current_assets": (("AssetsCurrent", ()),),
    "current_liabilities": (("LiabilitiesCurrent", ()),),
    "debt_total": (("DebtLongtermAndShorttermCombinedAmount", ()), ("DebtAndCapitalLeaseObligations", ())),
    "debt_long_term_total": (("LongTermDebt", ()),
                             ("LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities", ())),
    "debt_long_term_noncurrent": (("LongTermDebtNoncurrent", ()), ("LongTermDebtAndCapitalLeaseObligations", ())),
    "debt_long_term_current": (("LongTermDebtCurrent", ()), ("LongTermDebtAndCapitalLeaseObligationsCurrent", ())),
    "debt_current": (("DebtCurrent", ()),),
    "short_term_borrowings": (("ShortTermBorrowings", ()),),
    "revenue": (("Revenues", ()), ("RevenueFromContractWithCustomerExcludingAssessedTax", ()),
                ("RevenueFromContractWithCustomerIncludingAssessedTax", ()), ("SalesRevenueNet", ()),
                ("SalesRevenueGoodsNet", ("SalesRevenueServicesNet",)), ("RevenuesNetOfInterestExpense", ())),
    "cost_of_revenue": (("CostOfRevenue", ()), ("CostOfGoodsAndServicesSold", ()),
                        ("CostOfGoodsSold", ("CostOfServices",)),
                        ("CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization", ())),
    "gross_profit": (("GrossProfit", ()),),
    "operating_income": (("OperatingIncomeLoss", ()),),
    "net_income": (("NetIncomeLoss", ()), ("NetIncomeLossAvailableToCommonStockholdersBasic", ()),
                   ("ProfitLoss", ())),
    "operating_cash_flow": (("NetCashProvidedByUsedInOperatingActivities", ()),
                            ("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations", ())),
    "capex": (("PaymentsToAcquirePropertyPlantAndEquipment", ()), ("PaymentsToAcquireProductiveAssets", ())),
    "depreciation_amortization": (("DepreciationDepletionAndAmortization", ()), ("DepreciationAndAmortization", ()),
                                  ("DepreciationAmortizationAndAccretionNet", ()), ("Depreciation", ())),
    "sga_expense": (("SellingGeneralAndAdministrativeExpense", ()),),
    "interest_expense": (("InterestExpense", ()), ("InterestExpenseNonoperating", ()),
                         ("InterestAndDebtExpense", ()), ("InterestExpenseDebt", ()),
                         ("InterestExpenseOperating", ())),
}

ANNUAL_FORMS = frozenset({"10-K", "10-K/A", "10-KT", "10-KT/A", "20-F", "20-F/A", "40-F", "40-F/A"})
QUARTERLY_FORMS = frozenset({"10-Q", "10-Q/A", "10-QT", "10-QT/A"})
FORMS = ANNUAL_FORMS | QUARTERLY_FORMS
CURRENCY_RE = re.compile(r"[A-Z]{3}")

QUARTER_DAYS = 365.25 / 4.0
GRID_TOL_DAYS = 20
DOC_END_SLACK_DAYS = 3
DOC_END_MIN_SHARE = 0.20
#: duration band (inclusive days ``end - start``) -> months
DURATION_BANDS: tuple[tuple[int, int, int], ...] = ((75, 105, 3), (165, 200, 6), (255, 290, 9), (340, 380, 12))

YEARS = tuple(range(2010, 2027))


# --------------------------------------------------------------------------------------------------------
# consistency of the mapping with the store vocabulary (checked at import; a mismatch is a programming error)
# --------------------------------------------------------------------------------------------------------
def _check_map() -> None:
    if set(CONCEPT_MAP) != set(store.FUND_CONCEPTS):
        raise AssertionError(f"CONCEPT_MAP keys {sorted(CONCEPT_MAP)} != store.FUND_CONCEPTS")
    seen: dict[str, str] = {}
    for concept, alts in CONCEPT_MAP.items():
        for tag, _ in alts:
            if tag in seen:
                raise AssertionError(f"tag {tag} mapped twice ({seen[tag]}, {concept})")
            seen[tag] = concept


_check_map()
TAG_TO_CONCEPT: dict[str, str] = {tag: c for c, alts in CONCEPT_MAP.items() for tag, _ in alts}
#: tags that only serve as ``blocked_by`` evidence (read, never emitted)
BLOCKER_TAGS: frozenset[str] = frozenset(b for alts in CONCEPT_MAP.values() for _, bl in alts for b in bl)
INSTANT = frozenset(store.FUND_INSTANT_CONCEPTS)


# --------------------------------------------------------------------------------------------------------
# pure parsing
# --------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Entry:
    """One validated companyfacts entry of a mapped (or blocker) us-gaap tag."""

    tag: str
    unit: str
    start: date | None
    end: date
    value: float
    accn: str
    form: str
    filed: date
    fp: str


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def parse_entries(doc: Mapping[str, Any]) -> tuple[list[Entry], Counter]:
    """Validated entries of every mapped/blocker us-gaap tag of one companyfacts document. Pure.

    Counters: ``entries`` (seen), ``form_skipped`` (form not in ``FORMS``), ``non_currency_unit``, ``malformed``,
    ``filed_before_end``, ``kind_mismatch`` (instant concept with a start / flow concept without one).
    """
    stats: Counter = Counter()
    out: list[Entry] = []
    facts = doc.get("facts") if isinstance(doc, Mapping) else None
    gaap = facts.get(NAMESPACE) if isinstance(facts, Mapping) else None
    if not isinstance(gaap, Mapping):
        stats["no_us_gaap"] += 1
        return out, stats
    for tag in sorted(set(TAG_TO_CONCEPT) | BLOCKER_TAGS):
        node = gaap.get(tag)
        units = node.get("units") if isinstance(node, Mapping) else None
        if not isinstance(units, Mapping):
            continue
        concept = TAG_TO_CONCEPT.get(tag)
        for unit, ents in units.items():
            if not isinstance(ents, list):
                continue
            for e in ents:
                stats["entries"] += 1
                if not isinstance(e, Mapping):
                    stats["malformed"] += 1
                    continue
                form = e.get("form")
                if not isinstance(form, str) or form not in FORMS:
                    stats["form_skipped"] += 1
                    continue
                if not isinstance(unit, str) or not CURRENCY_RE.fullmatch(unit):
                    stats["non_currency_unit"] += 1
                    continue
                filed, end = _parse_date(e.get("filed")), _parse_date(e.get("end"))
                start = _parse_date(e.get("start")) if e.get("start") is not None else None
                val, accn = e.get("val"), e.get("accn")
                if (filed is None or end is None or isinstance(val, bool) or not isinstance(val, (int, float))
                        or not math.isfinite(val) or not isinstance(accn, str) or not accn
                        or (e.get("start") is not None and (start is None or start > end))):
                    stats["malformed"] += 1
                    continue
                if filed < end:
                    stats["filed_before_end"] += 1
                    continue
                if concept is not None and ((concept in INSTANT) != (start is None)):
                    stats["kind_mismatch"] += 1
                    continue
                fp = e.get("fp") if isinstance(e.get("fp"), str) else ""
                out.append(Entry(tag, unit, start, end, float(val), accn, form, filed, fp))
    return out, stats


def duration_months(start: date, end: date) -> int | None:
    """3/6/9/12 when ``end - start`` (days) lies in a ``DURATION_BANDS`` band, else ``None``."""
    d = (end - start).days
    for lo, hi, m in DURATION_BANDS:
        if lo <= d <= hi:
            return m
    return None


def filing_period_end(entries: Iterable[Entry]) -> date | None:
    """Latest ``end`` whose count is >= ``DOC_END_MIN_SHARE`` x the most frequent ``end`` of one filing."""
    cnt = Counter(e.end for e in entries)
    if not cnt:
        return None
    top = max(cnt.values())
    return max(d for d, n in cnt.items() if n >= DOC_END_MIN_SHARE * top)


def filing_quarter(entries: list[Entry], doc_end: date, form: str) -> tuple[int | None, str]:
    """Fiscal quarter (1..4) that ends at ``doc_end`` for one filing, and how it was found.

    ``how`` in ``annual|duration|fp|none``.
    """
    if form in ANNUAL_FORMS:
        return 4, "annual"
    longest = 0
    for e in entries:
        if e.start is not None and abs((e.end - doc_end).days) <= DOC_END_SLACK_DAYS:
            m = duration_months(e.start, e.end)
            if m is not None and m <= 9:
                longest = max(longest, m)
    if longest:
        return longest // 3, "duration"
    fps = Counter(e.fp for e in entries)
    fp = fps.most_common(1)[0][0] if fps else ""
    if fp in ("Q1", "Q2", "Q3"):
        return int(fp[1]), "fp"
    return None, "none"


def fiscal_label(start: date | None, end: date, doc_end: date, q_doc: int) -> tuple[str | None, str]:
    """``fiscal_period`` of a fact of a filing whose fiscal quarter ``q_doc`` ends on ``doc_end``.

    Returns ``(label, reason)``; label ``None`` means dropped (reason ``after_doc_end``, ``off_grid``,
    ``odd_duration`` or ``unlabelled_duration``).
    """
    delta = (doc_end - end).days
    if delta < -DOC_END_SLACK_DAYS:
        return None, "after_doc_end"
    delta = max(delta, 0)
    k = int(round(delta / QUARTER_DAYS))
    if abs(delta - k * QUARTER_DAYS) > GRID_TOL_DAYS:
        return None, "off_grid"
    qe = (q_doc - 1 - k) % 4 + 1
    if start is None:
        return ("FY" if qe == 4 else f"Q{qe}"), "ok"
    m = duration_months(start, end)
    if m is None:
        return None, "odd_duration"
    if m == 3:
        return f"Q{qe}", "ok"
    if m == 6 and qe == 2:
        return "6M", "ok"
    if m == 9 and qe == 3:
        return "9M", "ok"
    if m == 12 and qe == 4:
        return "FY", "ok"
    return None, "unlabelled_duration"


def rows_for_filing(entries: list[Entry]) -> tuple[list[dict[str, Any]], Counter]:
    """Canonical rows of ONE filing (all ``entries`` share one ``accn``). Pure and filing-local."""
    stats: Counter = Counter()
    doc_end = filing_period_end(entries)
    forms = Counter(e.form for e in entries)
    form = forms.most_common(1)[0][0]
    if len(forms) > 1:
        stats["filing_mixed_forms"] += 1
    filed = max(e.filed for e in entries)
    if len({e.filed for e in entries}) > 1:
        stats["filing_mixed_filed"] += 1
    q_doc, how = filing_quarter(entries, doc_end, form)
    stats[f"filing_quarter_{how}"] += 1
    if q_doc is None:
        stats["dropped_no_filing_quarter"] += sum(1 for e in entries if e.tag in TAG_TO_CONCEPT)
        return [], stats
    if how == "duration":
        fps = Counter(e.fp for e in entries).most_common(1)[0][0]
        if fps in ("Q1", "Q2", "Q3") and int(fps[1]) != q_doc:
            stats["filing_fp_disagrees"] += 1
    present: dict[tuple[str, date | None, date, str], list[Entry]] = defaultdict(list)
    for e in entries:
        present[(e.tag, e.start, e.end, e.unit)].append(e)
    periods = sorted({(e.start or date.min, e.start, e.end, e.unit) for e in entries if e.tag in TAG_TO_CONCEPT},
                     key=lambda t: (t[0], t[2], t[3]))
    rows: list[dict[str, Any]] = []
    taken: set[tuple[str, date, str, str]] = set()
    for _, start, end, unit in periods:
        label, reason = fiscal_label(start, end, doc_end, q_doc)
        for concept, alts in CONCEPT_MAP.items():
            cands = [(tag, bl) for tag, bl in alts if (tag, start, end, unit) in present]
            if not cands:
                continue
            if label is None:
                stats[f"dropped_{reason}"] += 1
                continue
            chosen = None
            for tag, bl in cands:
                if any((b, start, end, unit) in present for b in bl):
                    stats["blocked_alternative"] += 1
                    continue
                chosen = tag
                break
            if chosen is None:
                continue
            if (concept, end, label, unit) in taken:   # e.g. two 3-month spans a few days apart, same label
                stats["dropped_duplicate_label"] += 1
                continue
            taken.add((concept, end, label, unit))
            if len(cands) > 1:
                stats["alternatives_present"] += 1
            vals = sorted({e.value for e in present[(chosen, start, end, unit)]}, reverse=True)
            if len(vals) > 1:
                stats["same_tag_value_conflict"] += 1
            rows.append({"asof": filed, "period_start": start, "period_end": end, "fiscal_period": label,
                         "concept": concept, "value": vals[0], "unit": unit, "form": form,
                         "accn": entries[0].accn, "source": f"{NAMESPACE}:{chosen}"})
    return rows, stats


def build_rows(doc: Mapping[str, Any]) -> tuple[list[dict[str, Any]], Counter]:
    """Full pure pipeline for one companyfacts document -> canonical rows (unsorted) + counters."""
    entries, stats = parse_entries(doc)
    by_accn: dict[str, list[Entry]] = defaultdict(list)
    for e in entries:
        by_accn[e.accn].append(e)
    rows: list[dict[str, Any]] = []
    for accn in sorted(by_accn):
        r, st = rows_for_filing(by_accn[accn])
        rows += r
        stats.update(st)
    stats["filings"] = len(by_accn)
    stats["rows"] = len(rows)
    return rows, stats


def rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Rows -> frame in the store schema, sorted by ``store.FUND_KEY``."""
    cols = list(store.FUND_COLUMNS)
    if not rows:
        df = pd.DataFrame({c: [] for c in cols})
        for c in ("asof", "period_start", "period_end"):
            df[c] = pd.Series([], dtype="datetime64[ns]")
        df["value"] = pd.Series([], dtype="float64")
        return df
    df = pd.DataFrame(rows, columns=cols)
    for c in ("asof", "period_start", "period_end"):
        df[c] = pd.to_datetime(df[c])
    return df.sort_values(list(store.FUND_KEY), kind="stable").reset_index(drop=True)


def build_frame(doc: Mapping[str, Any]) -> tuple[pd.DataFrame, Counter]:
    """``build_rows`` + ``rows_to_frame``."""
    rows, stats = build_rows(doc)
    return rows_to_frame(rows), stats


def known_at(df: pd.DataFrame, t: Any) -> pd.DataFrame:
    """Point-in-time view: for each (concept, period_end, fiscal_period, unit) the value of the latest filing with
    ``asof <= t`` (ties on ``asof``: greatest accession number). Pure; ``df`` is a store fundamentals frame.

    For a decision made on trading day ``t`` pass ``t - 1`` (filings can be accepted after the close)."""
    sub = df[df["asof"] <= pd.Timestamp(t)]
    if sub.empty:
        return sub.reset_index(drop=True)
    sub = sub.sort_values(["asof", "accn"], kind="stable")
    keys = ["concept", "period_end", "fiscal_period", "unit"]
    return sub.groupby(keys, sort=True, as_index=False).tail(1).sort_values(keys, kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------------------------
def load_sids(identity_path: Path, excluded_path: Path | None) -> tuple[list[str], int]:
    """Sids of ``identity.parquet`` minus the ``sid`` column of ``excluded_path`` (CSV). Returns (sids, n_excluded)."""
    if not identity_path.is_file():
        raise ImportErrorLab(f"identity file not found: {identity_path}")
    ident = pd.read_parquet(identity_path, columns=["sid"])
    sids = sorted(set(ident["sid"]))
    excl: set[str] = set()
    if excluded_path is not None:
        if not excluded_path.is_file():
            raise ImportErrorLab(f"excluded file not found: {excluded_path}")
        excl = set(pd.read_csv(excluded_path, usecols=["sid"])["sid"])
    keep = [s for s in sids if s not in excl]
    if not keep:
        raise ImportErrorLab("no sids left after exclusion")
    return keep, len(set(sids) & excl)


def sid_cik(sid: str) -> int:
    """CIK of ``US:<CIK10>:<TICKER>``."""
    parts = sid.split(":")
    if len(parts) != 3 or parts[0] != "US" or not parts[1].isdigit():
        raise ImportErrorLab(f"unexpected sid format {sid!r}")
    return int(parts[1])


def _jsonable(o: Any) -> Any:
    if isinstance(o, (date, datetime, pd.Timestamp)):
        return o.isoformat()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o).__name__)


def run(identity_path: Path, excluded_path: Path | None, tdir: Path, limit: int | None = None,
        dry_run: bool = False) -> dict[str, Any]:
    """Parse every CIK of the kept sids once, write ``fundamentals/<sid>.parquet`` for each of its sids and the
    report ``<data dir>/fundamentals_report.json``. A CIK without companyfacts or without rows gets no file
    (listed in the report)."""
    t0 = time.time()
    sids, n_excl = load_sids(identity_path, excluded_path)
    by_cik: dict[int, list[str]] = defaultdict(list)
    for s in sids:
        by_cik[sid_cik(s)].append(s)
    ciks = sorted(by_cik)[: limit] if limit else sorted(by_cik)
    reader = CacheReader(tdir / "cache.sqlite")
    totals: Counter = Counter()
    status: Counter = Counter()
    no_rows: list[dict[str, Any]] = []
    ifrs_only: list[int] = []
    concept_rows: Counter = Counter()
    source_rows: Counter = Counter()
    form_rows: Counter = Counter()
    files = 0
    try:
        for n, cik in enumerate(ciks, 1):
            doc, st = reader.get_json(f"edgar::companyfacts::{cik:010d}")
            status[st] += 1
            if doc is None:
                no_rows.append({"cik": cik, "sids": by_cik[cik], "why": f"companyfacts_{st}"})
                continue
            df, stats = build_frame(doc)
            totals.update(stats)
            facts = doc.get("facts") if isinstance(doc.get("facts"), Mapping) else {}
            if df.empty:
                why = "no_mapped_rows"
                if "ifrs-full" in facts and NAMESPACE not in facts:
                    why = "ifrs_full_only"
                    ifrs_only.append(cik)
                no_rows.append({"cik": cik, "sids": by_cik[cik], "why": why})
                continue
            concept_rows.update(df["concept"].tolist())
            source_rows.update(df["source"].tolist())
            form_rows.update(df["form"].tolist())
            if not dry_run:
                for s in by_cik[cik]:
                    store.write_fundamentals(s, df)
                    files += 1
            if n % 250 == 0:
                log.info("processed %d/%d CIKs (%.0fs)", n, len(ciks), time.time() - t0)
    finally:
        reader.close()
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "terminal cache.sqlite edgar::companyfacts (SEC XBRL, cached ~2026-08-04)",
        "identity": str(identity_path), "excluded": None if excluded_path is None else str(excluded_path),
        "dry_run": dry_run, "limit": limit,
        "counts": {"sids_kept": len(sids), "sids_excluded": n_excl, "ciks": len(ciks),
                   "companyfacts_status": dict(status), "files_written": files,
                   "ciks_without_rows": len(no_rows), "ciks_ifrs_full_only": len(ifrs_only)},
        "parse_counters": dict(sorted(totals.items())),
        "rows_by_concept": dict(sorted(concept_rows.items())),
        "rows_by_source": dict(sorted(source_rows.items())),
        "rows_by_form": dict(sorted(form_rows.items())),
        "ciks_without_rows": no_rows,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out = labcfg.data_dir() / (DRYRUN_REPORT_NAME if dry_run else REPORT_NAME)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=1, default=_jsonable), encoding="utf-8")
    os.replace(tmp, out)
    report["report_path"] = str(out)
    return report


# --------------------------------------------------------------------------------------------------------
# coverage (reads the store; used for COVERAGE.md)
# --------------------------------------------------------------------------------------------------------
def coverage(sids: Iterable[str], years: Iterable[int] = YEARS) -> dict[str, Any]:
    """Per concept: number of sids with >= 1 row whose ``asof`` falls in each year, and the median filing lag
    (days ``asof - period_end``) over FIRST publications only (the earliest row of each
    (concept, period_end, fiscal_period, unit); repeated comparatives would inflate the lag).
    Also the number of sids with any file. Reads ``store.read_fundamentals``."""
    years = list(years)
    per: dict[str, dict[int, int]] = {c: {y: 0 for y in years} for c in store.FUND_CONCEPTS}
    lags: dict[str, list[np.ndarray]] = {c: [] for c in store.FUND_CONCEPTS}
    any_file, sid_list = 0, list(sids)
    sids_any_year = {y: 0 for y in years}
    for sid in sid_list:
        df = store.read_fundamentals(sid)
        if df.empty:
            continue
        any_file += 1
        yr = df["asof"].dt.year
        for y in set(yr.tolist()) & set(years):
            sids_any_year[y] += 1
        for concept, sub in df.groupby("concept"):
            for y in set(sub["asof"].dt.year.tolist()) & set(years):
                per[concept][y] += 1
            first = sub.sort_values("asof", kind="stable").drop_duplicates(
                ["period_end", "fiscal_period", "unit"], keep="first")
            lags[concept].append((first["asof"] - first["period_end"]).dt.days.to_numpy())
    med = {c: (float(np.median(np.concatenate(v))) if v else None) for c, v in lags.items()}
    return {"n_sids": len(sid_list), "sids_with_file": any_file, "sids_by_year": per,
            "sids_any_concept_by_year": sids_any_year, "median_first_lag_days": med}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code (0 ok, 2 unusable input)."""
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.fundamentals", description=__doc__.split("\n")[0])
    ap.add_argument("--identity", required=True, help="identity.parquet whose sids are processed (read only)")
    ap.add_argument("--excluded", default=None, help="CSV with a 'sid' column of sids to skip")
    ap.add_argument("--terminal-dir", default=None, help="terminal data folder (read only)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N CIKs (by CIK)")
    ap.add_argument("--dry-run", action="store_true", help="parse everything, write no store files")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tdir = Path(args.terminal_dir) if args.terminal_dir else terminal_dir()
    try:
        rep = run(Path(args.identity), Path(args.excluded) if args.excluded else None, tdir, args.limit,
                  args.dry_run)
    except ImportErrorLab as exc:
        sys.stderr.write(f"fundamentals: {exc}\n")
        return 2
    c = rep["counts"]
    sys.stdout.write(f"{'DRY RUN ' if args.dry_run else ''}sids={c['sids_kept']} ciks={c['ciks']} "
                     f"files={c['files_written']} ciks_without_rows={c['ciks_without_rows']} "
                     f"runtime={rep['runtime_seconds']}s report={rep['report_path']}\n")
    return 0 if c["ciks_without_rows"] < c["ciks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
