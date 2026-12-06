# Track B — automated mass search, US daily (rules fixed before the first real run, 2026-11-28)

Purpose: search a large, enumerable space of cross-sectional signals on the **selection window only**, count every
candidate in the ledger, correct for the whole search with a max-t bootstrap, and send at most a handful of
survivors to the validation window as a new pre-registered list. Nothing here changes track A, `signals.py`,
`HYPOTHESES_US_V0.md` or the `us` entry of `windows.json`.

Data grade: the store is `survivors_only`, so **every track-B result is preliminary ("예비")**.

## 1. Data access (closing the ledger's documented hole)

- `python -m lab.search.prepare` is the only track-B code that reads the store. It cuts the panel with
  `Ledger.selection_panel` (rows after 2017-12-31 never leave it) and writes `lab_data/search/sel_us_<snap>.npz`
  with the point-in-time universe (track-A constants: top 300, monthly refresh, liquidity screen) and the QQQ hedge.
- Every search process loads only that file; `load_selection` refuses a file whose last date or `eval_end` is after
  the selection end in `windows.json`, and the runner refuses a file whose snapshot is not the store's manifest.
- Evaluation days: 2012-01-03 .. 2017-12-29 (1,509 rows); earlier rows are warm-up only.

## 2. Candidate space (grammar G1, features F1)

- 71 causal features (`features.py`): momentum/reversal windows, volatility, beta/alpha/idiosyncratic vol/correlation
  to QQQ, max/min/skew, distance to highs/lows, moving-average gaps, intraday vs overnight returns, range, close
  location, up-day share, Amihud, turnover, dollar-volume trends, size, net issuance.
- Signals (`grammar.py`): single features (both signs), rank blends of two features (4 sign pairs x 3 weights),
  rank interactions (2 signs), conditional sorts (sign x high/low half of a second feature): 54,812 signals.
- Configurations: rebalance {5, 21} x q {0.1, 0.2, 0.3} x mode {ls, lh} = 12 → **657,744 candidates**.
- Portfolio accounting = `lab.backtest.run_backtest` (lag 1, equal weight, drift, `costs_us` at cost_mult 1);
  `fasteval` reproduces it to 1e-12 when every name is tradable (tested); the only simplification is
  "all names tradable on execution days".

## 3. Counting

- Before any batch is evaluated, the runner copies the ledger to `/opt/v133_lab/backups/` and calls
  `record_trials('us', 'B', '<grammar>', batch_hash, n_evals)` for every pending batch. `n_evals` = signals x 12.
- K_B (the track-B trial count) = `SUM(n_evals)` of track `B` rows for market `us`. A crashed run is still counted.
- Later grammars (G2, …) are new versions; they add to K_B and to the bootstrap maximum below.

## 4. Statistic and multiple-testing correction

- Statistic per candidate: Newey–West (5 lags) t of daily net returns over the evaluation days.
- Correction: studentised max-t **stationary bootstrap** (1,000 resamples, mean block 21 days, seed 20261128),
  one fixed resampling matrix for every track-B candidate ever evaluated on these evaluation days; per resample the
  maximum over all candidates is kept and runs combine by `max`. Critical value `c` = 95% quantile of the maxima
  (family-wise error 5% over the whole search, correlation between candidates accounted for).
- Reported for reference only: Bonferroni t over K_B.

## 5. Survivor rule (selection window)

A candidate survives the search when all hold:
1. `t >= c` (c from section 4 over all track-B candidates evaluated so far);
2. annualised net Sharpe at cost_mult 2 > 0;
3. compounded net return > 0 in at least 60% of the calendar years 2012–2017 (≥ 4 of 6);
4. the exact `run_backtest` on the selection panel (untradable names handled) gives `t >= c` as well.

## 6. From survivors to validation

- Survivors are ordered by t; greedy clustering: a survivor joins the cluster of the first leader whose daily net
  return correlation with it is `>= 0.5` in absolute value; otherwise it becomes a new leader.
- At most **5 leaders** (highest t first) form the proposed list `US_B1`. Its definition (signal id, configuration,
  code commit, grammar hash) is frozen and registered before any validation data is read.
- Spending a validation read needs the user's approval. Evaluation on the validation window only
  (2018-01-01 .. 2020-12-31), no re-tuning. Pass on validation: NW t >= `bonferroni_t(0.05, m)` (m = list size),
  Sharpe at cost_mult 2 > 0, ≥ 2 of 3 calendar years positive. Results stay preliminary while the grade is
  `survivors_only`; the sealed window stays closed.
- No survivor: the result is reported as such; the grammar is not re-run with tweaks (a changed grammar is a new
  version and is counted).

## 7. Grammar G2 — fundamentals (added 2026-11-28, before the G2 run)

- Data: SEC companyfacts PIT store (`fundamentals/`, imported into the US store 2026-11-28, snapshot `24509288…`;
  prices and universe identical to G1's file). `lab.search.fund`: filings with `asof <= dates[t-1]`, USD only,
  latest fiscal year (`a0`), prior year (`a1`, 365 ± 35 days), latest quarterly balance (`q`); stale after 15 months
  (annual) / 200 days (quarterly); `debt` and `gross_profit` derived inside each filing.
- 37 F2 features (`features_fund.py`): value (book/earnings/cash-flow/sales/gross-profit/EBIT/FCF yields, EV
  ratios, cash and debt to market cap), quality (gross profitability, ROA, ROE, margins, cash-flow ROA, accruals,
  capex/D&A intensity, SG&A ratio, interest cover, current ratio, leverage, cash/assets, NOA), growth/change
  (assets, revenue, earnings, cash flow, gross profit, margin, ROA, equity, capex, leverage). Financial firms
  (current SIC 6xxx, static) are NaN in every F2 feature.
- Signals (`grammar_g2.py`): every signal contains at least one F2 feature — singles, rank blends and interactions of
  F2×F2 and F2×F1 pairs, conditional sorts F2|F2, F2|F1, F1|F2. 72,520 signals × the same 12 configurations
  = **870,240 candidates**, counted in the ledger as family `G2`.
- Correction and survivor rule: sections 4–6 unchanged. The bootstrap maximum is taken over G1 **and** G2
  (same evaluation days and resampling matrix), so the critical t can only rise.
- Interaction with track A V1: the V1 draft (`staging/hyp_v1/HYPOTHESES_US_V1.draft.md`, sha256
  `c412bf31fe7018555f1321a6e6a2301d713995f6336649d41093fcd1c9dfdf2b`) was written before any G2 result. Any change
  to it after this run is a post-G2 change and must be stated in the V1 file when it is frozen.

## 8. G3 — genetic search daemon, US and crypto (added 2026-11-28, before the first G3 generation)

- Engine `lab/search/gp.py`, one process per market (`v133-lab-gp@us`, `v133-lab-gp@crypto`), running continuously.
  Genome = expression tree (≤ 15 nodes, depth ≤ 5) over the market's base features (US: F1 + F2 = 108; crypto: F3 =
  56) with rank / sign / extremeness / time-series difference and mean / sum / difference / product / max / min /
  conditional-sort operators, plus rebalance, q ∈ {0.1, 0.2, 0.3} and mode ∈ {ls, lh} genes.
- **Fitness uses the training part of the selection window only**: US 2012-01-01..2015-12-31, crypto
  2022-01-01..2024-04-30 (NW t of daily net minus 0.03 per node). The survivor rule (section 5) uses the full selection
  window, so the last third is never optimised directly.
- Counting: each generation's new, never-seen genomes are recorded (`record_trials`, family `G3`) **before**
  evaluation; re-scoring after a restart is not a new trial. A genome whose NAV goes to zero inside a block is counted
  and gets no fitness.
- Correction: the bootstrap maximum over **every candidate of the market** (US: G1 + G2 + G3; crypto: G3) with the
  same evaluation days and resampling matrix; the critical t rises as the search grows. US and crypto are separate
  families of tests (separate markets in the ledger).
- Crypto: 4h bars, top 50 by trailing 30-day median quote volume (daily refresh), BTC perp hedge excluded from the
  universe, rebalance every 6 rows (1 day) or 42 rows (1 week), flat 6.5 bps per side (`costs_crypto`, funding inside
  returns), beta window 60 days, statistics on UTC-daily compounded returns (1,277 days, 2022-01-01..2025-06-30).
  Crypto has no validation window (owner decision): survivors are frozen and judged by forward records from
  2026-12-16 on (`windows.json` crypto entry, not yet frozen).
- US survivors still need the user's approval for one validation read (section 6). Nothing in G3 reads data after the
  selection end (selection files only).
- Monitoring: `lab/ops/watchdog.py` every 15 minutes (no language model): service health, progress, ledger audit,
  store manifests, selection-file bounds, disk/memory; alerts and any screen pass go to the comms board (Telegram).
  Claude reviews twice a day.
- **No optional stopping** (added 2026-11-28 15:00 KST, after the first crypto screen pass at a low early bar): a
  candidate that clears the critical t while the search is young can fall below it later. Survivor lists are
  therefore decided only at fixed cut-off dates, against the critical t over every candidate evaluated up to the
  cut-off. Crypto forward list: cut-off **2026-12-15** (forward record from 2026-12-16). US: a cut-off is proposed to
  the user together with the validation-read request. Interim screen passes are reported, never acted on.
- **Gate amended (2026-11-28 15:30 KST, stricter):** the first G3 version gated on the full selection window, which
  contains the training days the search optimises. Measured on the first ~170k G3 candidates: candidates with full t
  ≥ 5 had mean training t 6.6 but mean t 0.85 on the last third. A max-t bootstrap is not valid for an adaptively
  generated set on the days that steered it. New G3 gate: **t on the test days only** (US 2016-01-01..2017-12-31,
  503 days; crypto 2024-05-01..2025-06-30, 426 days), which fitness, survival and the diversity filter never see;
  bootstrap max over every G3 candidate of the market on those days (earlier candidates re-scored once, not
  recounted). Family alpha: US 0.025 for G3 and 0.025 for G1/G2 (split of 5%); crypto 0.05. Survivor rule 2–4 apply
  on the test days (Sharpe at cost ×2 > 0 on test days, positive years ≥ 60% over the selection window, exact
  backtest t on test days ≥ c). I looked at the test-day t of the kept candidates when measuring this; no candidate
  was selected from it.

## 9. G3L — US price-only genetic search trained on 2002–2011 (added 2026-11-28, before its first generation)

- Engine market `us_long` (`v133-lab-gp@us_long`), ledger market `us`, family `G3L`. Same G3 engine and operators,
  F1 price features only (fundamentals start 2010). Fitness on 2002-01-02..2011-12-30 (history before the selection
  window: never a counted window); **gate on the whole selection window 2012-01-03..2017-12-29 (1,509 days)**, which
  fitness, survival and diversity never see.
- Universe: top 300 by 63-day mean dollar volume (one class per company, ≥ $1M, ≥ 252 days of history), monthly
  refresh, data ≤ t-1 (`market.dv_universe`); costs `costs_us` (unranked = 10 bps where market cap is missing).
- Survivors-only caveat: training and test omit later-delisted names; results stay preliminary and the run is
  rebuilt after the delisted names are merged (section 10, planned).
- Family alpha (fixed now, before results): US 5% = G1/G2 2.5% (finished) + G3 0.5% (stopped 2026-11-28) +
  G3L 0.5% + G4 0.5% + wide-universe G3L 0.5% + wide G4 0.5%. Crypto 5% = G3, G4, wide G3, wide G4 at 1.25% each.

## 10. Wider universes (added 2026-11-28, before their first evaluation)

- Crypto wide (`crypto_wide`): same as crypto but top **100** by trailing 30-day median quote volume; families `G3W`
  (genetic, gate on the crypto test days 2024-05-01..2025-06-30, alpha 1.25%) and `G4` on market `crypto_wide`
  (walk-forward ridge, gate 2023-01-01..2025-06-30, alpha 1.25%). Ledger market `crypto`.
- US wide (planned): after the delisted names are merged into the store (new snapshot), top 1,000 by dollar volume
  with costs_us (10 bps beyond rank 300); alphas reserved in section 9.

## 11. Propose-only markets (added 2026-11-28 20:30 KST, owner: apply the crypto_wide method to US, widen crypto)

`us_wide` (US dollar-volume top 1000, daily, train 2002-2011, test days 2012-2017, ledger market us, family G3UW)
and `crypto_xwide` (crypto top 200 by quote volume, 4h, train to 2024-04-30, test days 2024-05-01..2025-06-30,
ledger market crypto, family G3X). The US 5% and crypto 5% are fully allocated (sections above), so these families
get **no alpha: critical t = inf, no track-B pass is possible**. Every candidate is counted in the ledger as usual.
They only propose candidates for track C (`lab/CANDIDATES.md` section 9). `us_long` (G3L) is stopped (its candidate
failed the 2018-2020 check); its counted trials stay in the ledger and in its family correction.

## 12. G3E — crypto evolution engine v2 with open-interest / premium features (added 2026-11-29, before its first generation)

Owner decision 2026-11-29 22:00 KST: focus on the crypto genetic search (more CPU to crypto, a v2 engine as a new
run, new crypto-specific features). Written and committed before the run's first generation.

- **CPU.** `v133-lab-gp@us_wide` stopped and disabled (its trials stay counted). The lab search slice keeps its
  CPUQuota of 200% (provider ticket, 2026-11-29); G3E runs inside the same slice.
- **Data.** `lab.collectors.import_crypto_ext` copies (read-only source `/opt/v133_evo/data/hist`, the source of
  the main crypto store) hourly open interest and premium-index bars into the extension store
  `lab_data_crypto_ext/` on the store's 4h grid (values known at the 4h bar close; manifest with sha256). 392 of
  the 514 store symbols have both series; the others get NaN for these features.
- **Features F3E** (`lab/search/features_crypto2.py`, 10): open-interest notional change over 1d / 1w / 30d,
  OI-vs-price divergence (1w), OI notional / mean quote volume (1w), premium index mean over 1d / 1w / 30d, its
  1d-vs-30d z-score and 1d-minus-1w change. Never read past the panel's last bar (the selection file ends
  2025-06-30); stale values (> 1 day) are missing.
- **Engine** (`lab/search/gp2.py`, family `G3E`, engine market `crypto_e2`, ledger market crypto, track B): G3's
  genome, operators, evaluation, counting before evaluation, test-day statistic and checkpoints, with
  (a) fitness `sqrt(2) * min(t_first_half, t_second_half)` of the train-day daily net at **cost x2**, minus 0.03 per
  node; (b) four islands (`sha256(key) mod 4`), tournaments within an island, 15% cross-island crossover,
  `pop/4` survivors per island; (c) niching: |rho| > 0.70 to a better survivor is dropped (G3: 0.95).
  Universe: quote-volume top 100; rebalances 6 / 42; train 2022-01-01..2024-04-30; test 2024-05-01..2025-06-30.
- **Propose-only** (`ALPHA = None`, critical t = inf): no track-B pass can come from G3E. Its candidates reach
  track C only through a rule written before the cut (CANDIDATES.md); its trials are crypto trials.
