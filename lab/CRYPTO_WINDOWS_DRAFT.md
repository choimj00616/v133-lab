# Crypto windows: DRAFT (not applied)

Status: proposal only, written 2026-11-28. `lab/windows.json` is **not** changed, and nothing is frozen. Market name:
`crypto` (`labcfg.CRYPTO_MARKET`). This one market covers both 4h and 1d. Both come from the same 1h data, so two
markets would double the read budget on one dataset.

## 1. Facts this draft rests on (counted, no returns computed)

Source: `staging/crypto/raw` is a copy of `/opt/v133_evo/data/hist`; see `staging/crypto/INVENTORY.md`. Only first
and last timestamps and symbol types were read.

- **Crypto perps in the copy.** 514 symbols have `symbol_type` `''` (404) or `'innovation'` (110). Stock, ETF,
  commodity and forex perps are excluded by `labcfg.CRYPTO_SYMBOL_TYPES`.
- **Date coverage.** The first 1h bar of all is 2021-01-01 00:00 UTC: the old collector started at `HIST_START_MS`,
  not at the listing. Last bars are 2026-11-28 00:00 for all 514. The last funding settlement is at or after
  2026-11-27 16:00 for all 514.
- **How many names are usable.** The count of crypto perps listed for at least 30 days is:

  | date | names listed ≥ 30 days |
  |---|---|
  | 2021-02-01 | 5 |
  | 2021-07-01 | 10 |
  | 2022-01-01 | 62 |
  | 2022-08-01 | 117 |
  | 2023-08-01 | 144 |
  | 2024-08-01 | 229 |
  | 2025-08-01 | 349 |
  | 2026-07-18 | 488 |

  A cross-sectional top-50 book therefore has no meaningful breadth before about 2022-01.
- **Survivors only.** Every instrument is `Trading`, and only STORJUSDT and TOWNSUSDT look removed (unconfirmed).
  Bybit has delisted many USDT perps since 2021 that are absent here. The importer writes `DATA_GRADE=survivors_only`.

## 2. What the old system already consumed (read-only check of `/opt/v133_evo/reports` and `src/mh/mhconfig.py`)

| region | old-system use |
|---|---|
| 2021-01-01 .. 2026-07-17 | Its selection region. About 2.64 M evaluated candidates on this exact data (design doc 1). |
| 2026-07-18 .. 2026-11-15 | `HOLDOUT_START_MS = 1784332800000` (2026-07-18 00:00 UTC). The 121-day holdout was read more than 1,214 times (reports: "이미 400회 이상 열람", night_expF4_holdout, gate repro). |
| 2026-11-16 .. | `H2_START_MS = 1794787200000`, "sealed forward". It was opened post hoc several times: `prereg_h2_posthoc_disclosure_20261123/24/28.md`. The 2026-11-28 09:00 KST read included paper results for 2026-11-25..27. The `mh_v4` observation window, 2026-11-25..2026-12-15, is still being recorded. |
| other lanes (unverified) | Earlier PC-side rounds used their own holdouts on overlapping data, for example `edge_lab` (Bybit, 2022-07..2026-11) and `WR_v1` (Binance zips; its holdout is recorded as consumed). Project notes say `SR_v2`'s holdout is untouched. Not checked against files here. |

**Consequence.** Every bar from 2021-01-01 through at least **2026-11-27** has been looked at by the old system or
its reviewers. No historical span is clean.

## 3. Proposal

```json
"crypto": {
  "selection":  ["2022-01-01", "2025-06-30"],
  "validation": ["2025-07-01", "2026-11-27"],
  "sealed":     ["2026-12-16", "2027-12-15"],
  "budgets": {"validation_per_quarter": 10, "validation_lifetime": 30, "sealed_lifetime": 1}
}
```

Reasoning:

- **Selection 2022-01-01 .. 2025-06-30 (3.5 years).**
  - It starts when at least about 60 names are listed for 30 days or more.
  - 2021 is kept only as warm-up history (`window_slice` warm-up and the universe's 30-day lookback). It is not
    evaluated: 5 to 60 names, and a thin early market (CRYPTO_LOADERS pitfall 23).
  - It ends early enough to leave a validation span of about 1.4 years.
- **Validation 2025-07-01 .. 2026-11-27.**
  - **This span is contaminated.** All of it lay in the old system's selection region or holdout. Validation reads
    here are a consistency check, not an out-of-sample test, and reports must say so.
  - The smaller budgets (10 per quarter, 30 lifetime) reflect that.
  - It ends on 2026-11-27, the last day the old system is known to have looked at.
- **Sealed 2026-12-16 .. 2027-12-15: forward-only.**
  - It starts after everything the old system looked at. The latest bar read was 2026-11-27, and the latest data end
    was 2026-11-28. The old system's `mh_v4` paper observation window (2026-11-25..2026-12-15) is still being recorded
    and will be read for its verdict, so the sealed start is the day after it ends.
  - If the windows are frozen later than 2026-12-16, use the later of 2026-12-16 and the freeze date.
  - It holds **no data today**. It can only fill from a collector that keeps running after the old server stops on
    2026-12-15. The lab has no such collector yet.
  - Budget 1: one forward bundle verdict. This matches design 5.2: "코인은 봉인 구간을 두지 않는다. 과거 전체가 이미 닳았다."
    The sealed window here is that forward record, not history.
- **Sealed reads are refused anyway while the data grade is `survivors_only`.** `authorize_read(..., 'sealed')`
  raises `DataGradeError` unless the grade is `pit`.
  - A crypto runner must pass the *crypto* grade: `Ledger(data_grade=labcfg.read_crypto_data_grade(),
    slicer=panel_crypto.slice_panel)`.
  - The module-level ledger functions read the US grade and use the US slicer, so they must not be used for crypto.

## 4. Before freezing (owner decisions)

1. Confirm that the validation window is accepted as contaminated, or drop validation and judge crypto only by
   track A plus forward records (design 5.1).
2. Decide whether a forward collector is built. Without one, the sealed window never receives data.
3. Decide whether the per-market data grade should become a ledger feature. Today the grade is one value per
   `Ledger` object, and a default `Ledger()` reads the US store's grade.
4. Re-count section 1 on the final imported store, after `clean_hourly` and completeness flags, before freezing.
