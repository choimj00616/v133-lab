# Crypto 1d lab (owner decision 2026-12-05 12:45 KST: FX and commodities stopped, all effort on crypto daily bars)

Code: `lab/c1d/` (uses `lab.macro.engine`, `lab.macro.learn`, the crypto store and the ledger). Everything below
was written before the first crypto-1d statistic was computed.

## 1. Data

* Bybit USDT perps, daily bars + funding from the research store (`lab_data_crypto`, 514 symbols, 2021-01-01 ..
  2026-11-27, grade `survivors_only`: delisted contracts are missing, so every past-data result is preliminary).
* Open interest and premium index on 4h buckets (`lab_data_crypto_ext`, 392 symbols; the last bucket of each UTC
  day is that day's value).
* Forward data: the lab's own hourly Bybit collector with a cumulative instrument registry
  (`lab_data_crypto_fwd`), the only source for the judgment.

## 2. Procedure (one strategy = the whole procedure)

Universe: point-in-time top N by 30-day quote volume, >= 30 daily bars. 44 ingredients (`lab.c1d.features.NAMES`:
22 price, 3 relation to BTC, 5 liquidity, 5 funding, 9 open interest / premium), each ranked across the universe
per day. Pooled ridge predicts the rank of the next `horizon`-day return (decision at the close of day t, execution
at the close of day t+1, returns include funding). Long the top fraction / short the bottom fraction by score,
equal weight, scaled to 20% annual volatility (gross <= 3), rebalanced every `horizon` days. Cost 10 bps one way
(above the 6.5 bps floor), stress x2.

## 3. Hyper-parameters: inner walk-forward on the selection window only (`lab.c1d.tune`)

The panel is cut at 2025-06-30 by the ledger. Grid (243): ingredient set {all 44, without open-interest/premium
35, price+BTC+liquidity 30} x ridge penalty {0.1, 1, 10} x horizon {3, 7, 14} x fraction {0.1, 0.2, 0.3} x
universe {50, 100, 150}. Four expanding folds (fit through 2023-06 / 2023-12 / 2024-06 / 2024-12, test the next six
months). Score = t of the joined out-of-fold daily net (cost x1). **Chosen = highest joined t among configurations
with cost-x2 Sharpe > 0 in at least 3 of 4 folds.** The 243 evaluations are recorded as crypto trials. The best of
243 is optimistic by construction; it is never reported as a result.

## 4. Stages

1. `reference` — coefficients fitted on rows known by 2025-06-30, evaluated on 2025-07-01..2026-11-27 (the old
   system searched on these days and CR_C2's reference results there were seen; reference only, never a pass).
2. `forward` — coefficients fitted on rows known by 2026-11-27, frozen in the spec before 2026-12-16; decisions
   recorded weekly before the returns exist; one sealed read after the forward window. This is the judgment.
   Pass rule: t >= max(Bonferroni over K_total, 2.5), cost-x2 Sharpe > 0, >= 60% positive calendar quarters.
   K_total = 8 (CR_C1, CR_C2 entries) + 1.

The windows entry, the spec file and the forward recorder are written after the tuning (section 3) and before any
reference read.

### 3a. Round 1 result (2026-12-05 12:57 KST) — nothing works as specified

All 243 configurations: joined out-of-fold t between -2.18 and +0.05 (median -1.23); the rule's choice has t -0.02.
Diagnosis on the same selection data (free): the fitted score ranks coins well out of fold (rank IC 0.124, t 5.6;
39 of 44 ingredients keep their sign), but the book loses before costs (gross t -1.3). The score prefers
low-volatility, older, BTC-like coins and shorts volatile young ones with equal dollar weights: the book is short
market beta in a rising market, and the rank target ignores the right tail of the volatile coins.

### 3b. Round 2 (written before it was run): portfolio construction and target

Grid (96) at ridge penalty 1, universe 100: leg weighting {equal, inverse 30-day volatility} x BTC beta hedge
{no, yes} x training target {raw rank, rank of the BTC-residual return, rank of the volatility-scaled return} x
horizon {7, 14} x fraction {0.2, 0.3} x ingredients {all 44, without open-interest/premium}. Same folds, same
score, same selection rule as section 3; the 96 evaluations are recorded as trials. If no configuration reaches a
joined out-of-fold t of 2.0, no spec is written from this round (reported as such).

### 3c. Round 2 result (2026-12-05 13:20 KST) — no spec

96 configurations: joined out-of-fold t between -1.58 and +0.54 (median -0.77); none reaches 2.0, so by the rule
of 3b no spec is written. Inverse-volatility legs, the beta hedge and the volatility-scaled target each helped
(average t -0.91 → -0.55, -0.86 → -0.60, -0.81 → -0.54) but not enough.
Why a good ranking does not pay (free diagnosis, same data): by score quintile the **median** 7-day return rises
monotonically in all four folds (e.g. 2023H2: -1.4%, 0.0%, 0.3%, 0.4%, 0.5%), but the **mean** does not (4.0%,
2.2%, 2.0%, 1.8%, 1.5%): the lowest-score quintile holds the coins that occasionally gain 50-65% in a week. The
score identifies lottery-like coins; shorting them loses on average. This is a property of the market in these
years, not a coding error (ingredients, target timing and construction are tested for look-ahead).
