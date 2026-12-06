# lab v0 — US daily long/short research lab (build spec)

Status: build spec for the first slice (US equities, daily bars only). Korea and the crypto lanes are deferred.
Owner decisions behind it: `Desktop\v133-evo-audit\LAB_DESIGN_2026-11-27.md` (design) and the user's 2026-11-27 orders
("4h/1d only", "US stocks first", "free data first").

This directory is independent of `src/` (the old V133 EVO code). Nothing here imports from `src/`, and nothing in
`src/` may be edited by lab work. Python 3.11+ (server) / 3.13 (PC). Dependencies: numpy, pandas, pyarrow, stdlib
only. Tests use stdlib `unittest` (pytest is not installed): `python -m unittest discover -s lab/tests -t .` from the repo root.

## 0. Non-negotiable invariants

1. **No look-ahead.** A weight for trading day `t` may depend only on data with date `<= t-1`. Every signal and the
   backtest core are covered by a shift test: changing any input at dates `>= t` must not change the weight for `t`.
2. **Point-in-time universe.** Membership on day `t` is computed from data dated `<= t-1`. A security that later
   delisted stays in history until its last bar.
3. **Windows are enforced by code, not by discipline.** Research code can only obtain validation/sealed data through
   `lab.ledger`, which counts reads and refuses when the budget is spent (section 6).
4. **Silent failure is a bug.** Empty responses, missing files, NaN-only columns raise or are recorded as failures
   with a non-zero exit code. Never `except: pass`.
5. **One place for paths and constants:** `lab/labcfg.py`. No absolute paths elsewhere.
6. **Every result records** the data snapshot id, the spec hash and the code git commit.

## 1. Layout and ownership

| File | Owner (builder) | Purpose |
|---|---|---|
| `labcfg.py` | store builder | paths (`LAB_DATA_DIR` env, default `<repo>/lab_data`), constants |
| `store.py` | store builder | on-disk store, loaders, snapshot manifest/hash |
| `qa.py` | store builder | data QA checks and report |
| `panel.py` | backtest builder | `Panel` dataclass, build from store, total-return construction |
| `costs_us.py` | backtest builder | US cost model |
| `backtest.py` | backtest builder | signal → weights → net daily returns |
| `stats.py` | backtest builder | Sharpe, t (Newey–West), bootstrap CI, DSR, multiple-testing thresholds |
| `ledger.py` | ledger builder | trial ledger, window definitions, read counter, sealed guard |
| `collectors/` | later (after source research) | Yahoo/SEC/other collectors |
| `universe.py`, `signals.py` | later | PIT top-N builder; hypothesis library |
| `tests/test_<module>.py` | each owner | unit tests |

Builders must not edit files they do not own. If an interface below is insufficient, add to your own module and
report the gap; do not change another module's contract.

## 2. Store (`store.py`, `labcfg.py`)

Root: `labcfg.DATA_DIR` (env `LAB_DATA_DIR`, default `<repo>/lab_data`, git-ignored). Parquet files via pyarrow.

- `identity.parquet` — one row per security id (`sid`, str, permanent; e.g. `US:<CIK>:<class>` — collectors decide,
  the store only requires uniqueness). Columns: `sid, name, first_date, last_date, delisted (bool),
  delist_date (date|null), delist_reason (str: 'acquired'|'bankrupt'|'other'|'unknown'|''), source`.
- `tickers.parquet` — ticker/exchange history: `sid, ticker, exchange, from_date, to_date (null = open)`.
- `bars/<sid>.parquet` — **as-traded, unadjusted** daily bars: `date, open, high, low, close, volume, source, fetched_at`.
  Dates are exchange trading dates (date32, no time). One row per date, sorted ascending, no duplicates.
- `events/<sid>.parquet` — corporate actions: `date (ex-date), kind ('split'|'dividend'), value`.
  `split`: new shares per old share (4.0 for a 4-for-1; 0.1 for a 1-for-10 reverse). `dividend`: cash per share in
  as-traded terms on the ex-date.
- `shares/<sid>.parquet` — shares outstanding observations: `asof (date the number became public, e.g. filing date),
  period_end, shares, source`. Point-in-time use is by `asof`.
- `MANIFEST.json` — written by `store.write_manifest()`: per-file sha256 + size + row count, plus a single
  `snapshot_id` = sha256 over the sorted (relative path, sha256) list. `store.verify_manifest()` returns the list of
  files that changed.

API (all raise `StoreError` on missing/invalid data; no silent empties):
```python
write_identity(df), read_identity() -> DataFrame
write_tickers(df), read_tickers() -> DataFrame
write_bars(sid, df), read_bars(sid) -> DataFrame
write_events(sid, df), read_events(sid) -> DataFrame        # missing file => empty frame with the right columns (a security may have no events)
write_shares(sid, df), read_shares(sid) -> DataFrame        # same rule as events
list_sids(kind='bars') -> list[str]
write_manifest() -> str (snapshot_id); read_manifest() -> dict; verify_manifest() -> list[str]
```
Writers validate schema, dtypes, sort order, duplicates, and for bars: `low <= min(open, close)`, `max(open, close) <= high`,
all prices > 0, volume >= 0. A validation failure raises; nothing is written. Writes are atomic (temp file + replace).

## 3. QA (`qa.py`)

`run_qa(sids=None) -> QAReport` (dataclass with per-check counts and a list of findings; `to_markdown()`;
`exit_code` 0/1). Checks, each derived from a failure this project has actually had:

1. OHLC consistency (already enforced on write; QA re-checks stored files).
2. Zero/negative/NaN prices; zero-volume flat bars (count, flag as not tradable).
3. Unexplained jumps: `|close_t/close_{t-1} - 1| > 0.5` with no split event on `t` → finding. A split event whose
   implied price change is not visible in the bars (ratio 4.0 but price did not drop ~75%) → finding
   (catches double adjustment and already-adjusted bars stored as raw).
4. Duplicate or unsorted dates; gaps longer than 10 business days inside a security's life.
5. Delisted coverage: number of securities with `delisted=True`; **zero is a failure** (survivors-only store).
   The report prints this number prominently.
6. Shares coverage: fraction of (sid, year) with at least one `shares` observation; observations whose `asof` is
   earlier than `period_end` → finding.
7. Cross-source comparison helper: `compare_bars(df_a, df_b, tol=0.005)` → fraction of dates where closes differ by
   more than `tol` (used when a second source exists; the report states how many securities were actually compared —
   "0 compared" must be visible, not hidden).

## 4. Panel (`panel.py`)

```python
@dataclass(frozen=True)
class Panel:
    dates: np.ndarray        # (T,) datetime64[D], ascending, the union trading calendar
    sids: list[str]          # (N,)
    close: np.ndarray        # (T,N) as-traded close, NaN when no bar
    open: np.ndarray; high: np.ndarray; low: np.ndarray; volume: np.ndarray   # (T,N)
    ret: np.ndarray          # (T,N) total return close[t-1]->close[t] incl. splits and dividends; NaN when undefined
    mcap: np.ndarray         # (T,N) point-in-time market cap usable for decisions ON day t (built from data <= t-1), NaN if unknown
    tradable: np.ndarray     # (T,N) bool: has a bar on t with volume > 0
    snapshot_id: str
```
- `ret[t] = (close[t] * split[t] + div[t]) / close[t-1] - 1` where `split[t]` is the split ratio effective on ex-date
  `t` (1.0 if none) and `div[t]` the cash dividend with ex-date `t`. Unit-tested on hand-made cases: 4-for-1 split,
  1-for-10 reverse split, cash dividend, split and dividend on the same day.
- Delisting return: on the first calendar day after a security's last bar, if `delisted` and reason is
  `'bankrupt'`, `'other'` or `'unknown'`, `ret = labcfg.DELIST_RET_PERF` (default −0.30, the usual correction for
  missing performance-delisting returns; an assumption, configurable); if `'acquired'`, 0.0. After that the
  security is NaN. The count of applied delisting returns is exposed (`panel_meta`).
- `mcap[t] = close[t-1] * shares_known_by(t-1)`, where shares are the latest observation with `asof <= t-1`,
  **adjusted for splits that happened between that observation's `asof` and `t-1`** (amended 2026-11-28: was `period_end`, which double-counted splits filed after; see `panel.py`).
- `build_panel(sids=None, start=None, end=None) -> Panel`; `slice_panel(panel, start, end) -> Panel`;
  `save_panel(panel, path)`, `load_panel(path)` (npz).

## 5. Costs and backtest (`costs_us.py`, `backtest.py`, `stats.py`)

Cost model (all numbers are assumptions stated in one place and reported with every result; `cost_mult` scales all):
- one-way trading cost in bps by PIT market-cap rank bucket: rank 1–100: 3.0, 101–300: 5.0, beyond: 10.0
  (commission + half spread + slippage);
- SEC fee on sells: 0.2 bps; short borrow: 1.0 %/yr on short notional, accrued daily;
- hedge instrument: 1.0 bp one-way, 0.3 %/yr carry drag.

Backtest contract:
```python
def run_backtest(panel, signal, universe, *, mode, q=0.2, rebalance=5, lag=1, cost_mult=1.0,
                 hedge_ret=None, weighting='equal') -> BacktestResult
```
- `signal`: (T,N) float, value at row `t` uses data `<= t` (close of `t`). `universe`: (T,N) bool, membership usable
  for a decision made after the close of `t`.
- Timing: decision after close of `t`, executed at the close of `t+lag` (lag >= 1), position earns
  `ret[t+lag+1]` onward. Weights are held (drifting) between rebalances; rebalance every `rebalance` trading days.
- `mode='ls'`: long the top `q` fraction, short the bottom `q`, each leg sums to 1 (gross 2, dollar neutral).
  `mode='lh'`: long the top `q` (sums to 1), short `hedge_ret` instrument with notional = rolling 60-day beta of the
  long book to the hedge (beta estimated from data `<= t`), requires `hedge_ret` (T,) array.
- Names that are not `tradable` on the execution day keep their previous weight (cannot be traded); names leaving
  the universe are closed at the next rebalance; a delisting return hits whoever holds the name.
- `BacktestResult`: `dates, net, gross, cost, turnover (one-way, per day), long_ret, short_ret, n_long, n_short,
  weights (optional), meta (dict with all parameters, snapshot_id, cost assumptions)`.
- Known-answer tests: a 3-asset, 6-day hand-computed example for each mode; zero-signal → zero positions;
  constant weights → zero turnover after the first trade; cost_mult=0 → net == gross.
- **Shift test utility** `assert_no_lookahead(signal_fn, panel, n_trials=20)`: perturbs panel inputs at dates `>= t`
  for random `t` and checks weights for dates `<= t` are unchanged; used on every signal function and exported for
  later use by `signals.py`.

`stats.py`: `sharpe_ann(r)`, `t_stat(r, nw_lags=5)` (Newey–West), `block_bootstrap_ci(r, block=21, n=2000, seed)`,
`deflated_sharpe(sr, n_obs, n_trials, skew, kurt, var_sr_trials)`, `bonferroni_t(alpha, n_tests)`,
`yearly_table(dates, r)`. Each with tests against closed-form or simulated cases (e.g. NW with lag 0 equals the plain t).

## 6. Ledger and windows (`ledger.py`)

SQLite file `labcfg.DATA_DIR/lab_ledger.sqlite` (WAL). Purpose: make it impossible to repeat the old failure
(1,214 reads of one holdout; gate results steering the search).

- **Amended 2026-11-27:** freezing is per market (`freeze_windows(market)`; file layout `{"markets": {...}}`); other markets can be added later. A frozen-spec registry (`register_spec`/`get_spec`) and `window_slice(..., include_selection=True)` / `selection_panel()` were added. The text below describes the original whole-file design where it differs.
- `windows.json` (path in `labcfg`): `{market: {selection: [start, end], validation: [start, end], sealed: [start, end],
  budgets: {validation_per_quarter, validation_lifetime, sealed_lifetime}}}`. `freeze_windows()` stores its sha256
  in the ledger; afterwards any change to the file makes every ledger call raise `WindowsChanged`.
- Tables: `trials(id, ts, market, track, family, spec_hash, window, n_evals, note)`,
  `reads(id, ts, market, window, spec_hash, purpose, result_json, code_commit, snapshot_id)`,
  `sealed_failed_clusters(market, cluster_id, ts, bundle_hash)`, `meta(key, value)`.
- `record_trials(market, track, family, spec_hash, n_evals, window='selection')` — every evaluation on the
  selection window is counted (this is the N for deflation).
- `authorize_read(market, window, spec_hash, purpose, clusters=()) -> ReadToken` — `window in ('validation','sealed')`.
  Raises `BudgetExceeded` when the quarterly or lifetime validation budget, or the lifetime sealed budget, is spent;
  raises `AlreadyRead` if this `spec_hash` already read the sealed window; raises `ClusterBanned` if any cluster id is
  in `sealed_failed_clusters`. The read row is inserted **before** data is released (a crashed run still costs a read).
- `window_slice(panel, market, window, token=None)` — selection needs no token; validation/sealed require a valid,
  unused token. Returned panel includes earlier history for indicator warm-up but carries `eval_start`/`eval_end`;
  results outside them must not be reported (the backtest runner trims).
- `record_result(token, result_dict, passed: bool, clusters=())` — a failed sealed read bans its clusters.
- There is **no** delete/reset/override function and no `force` flag. Tests assert that the module exposes none
  (`dir()` check) and that budgets are enforced across separate connections/processes.
- `counts(market) -> dict` for reports: trials by track/family, reads by window, remaining budgets.

**Amended 2026-11-28:** us selection now starts 2012-01-01 (share-count coverage of the free store fills a top-300
universe only from 2011-09). Universe eligibility gained a liquidity/plausibility screen (`universe.liquidity_screen`).

Defaults (to be frozen only after the data source's history floor is known): selection 2010-01-01..2017-12-31,
validation 2018-01-01..2020-12-31, sealed 2021-01-01..2026-11-27; validation 20 per quarter / 60 lifetime;
sealed 3 lifetime. On survivors-only data the sealed window stays closed: `labcfg.DATA_GRADE` (`'survivors_only'` |
`'pit'`) is recorded with the snapshot, and `authorize_read(..., window='sealed')` raises `DataGradeError` unless the
grade is `'pit'`.

## 7. Style

Small pure functions, type hints, docstrings that state units and timing. No prints in library code (use `logging`).
No network access outside `collectors/`. Tests must not touch the network or the real `lab_data` (use `tempfile`
and the `LAB_DATA_DIR` override).

## 8. Crypto lane (added 2026-11-28; sections 0-7 unchanged)

Infrastructure for Bybit USDT perpetuals at 4h and 1d. No US module changed behaviour: `backtest.py`, `ledger.py`, `panel.py`,
`store.py` and `costs_us.py` are untouched, and `labcfg.py` only gained constants at its end.

| File | Purpose |
|---|---|
| `store_crypto.py` | Separate root `labcfg.crypto_data_dir()` (env `LAB_CRYPTO_DATA_DIR`), so US snapshot ids do not move. Holds `crypto_identity`, `bars_{1h,4h,1d}/`, `funding/` and its own MANIFEST. `resample_hourly` builds UTC-epoch-aligned 4h/1d bars with `complete = all H hours present`. |
| `panel_crypto.py` | `CryptoPanel` on a regular `datetime64[m]` grid of bar open times. `ret = price_ret + funding_ret` is the long holder's return (positive funding = longs pay). Incomplete bars and bars outside funding coverage are dropped and counted. A delisted sid gets a documented 0.0 cash-out row. `slice_panel` works on whole UTC days. |
| `costs_crypto.py` | Taker 5.5 + slippage 1.0 = 6.5 bps per side, with a floor (raises if cheaper) and `stressed(mult >= 1)`. `attribute_funding`: a settlement at T hits the bar with `open < T <= open + H`. |
| `universe_crypto.py` | PIT top-N by median daily quote volume over 30 completed UTC days before the refresh day. Requires listing age from the first stored bar, a minimum number of history days and a bar on t-1. |
| `backtest_crypto.py` | `run_backtest_crypto` adapter around `backtest.run_backtest`: crypto costs, rows = bars, day-inclusive trimming, funding split out. `assert_no_lookahead_crypto` perturbs every (T, N) field. |
| `collectors/import_crypto.py` | Raw `/opt/v133_evo/data/hist` layout -> store. Survivors-only grade. |

Windows: draft only, in `CRYPTO_WINDOWS_DRAFT.md`. With the ledger, use
`Ledger(data_grade=labcfg.read_crypto_data_grade(), slicer=panel_crypto.slice_panel)`.
