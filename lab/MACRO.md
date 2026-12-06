# Rebuilt lab — pre-registered combined portfolios (FX / commodities / crypto-1d)

Owner decision 2026-12-05 11:35 KST: all 4h work stopped (`CANDIDATES.md` section 13); the lab is rebuilt for FX,
commodities and crypto daily bars, with **known factors fixed before any performance is seen and one combined
portfolio judged per market** (owner's choice). Plan: `docs/REBUILD_PLAN_20261205.md`. Code: `lab/macro/`.

## 1. Rules common to every market

* No search. A spec file `lab/MACRO_<MARKET>_V<n>.json` fixes universe, sleeves, combination, costs, stages and the
  pass rule. Its hash (file + `lab/macro/{run,engine,factors,panel}.py` sources + the market's frozen windows hash)
  is registered in the ledger before the first evaluation of any kind; a changed spec is a new version and counts
  again.
* Order: freeze → `selfcheck` (free, selection window only, the same code path as a read) → `prelim` (one
  validation read) → `confirm` (one sealed read, **only with the owner's approval**, data grade `pit`).
* Timing: decision at the close of day t, execution at the close of t+1 (`lab.macro.engine`), decision rows
  anchored to the first row of the full panel. Cost = turnover x one-way bps; the stress run doubles it.
* Sleeves are unit long-short books; each is scaled to 10% annual volatility with its own trailing 126-day
  cost-free hold returns (rows <= t), capped at 5x; the portfolio is the mean of the scaled sleeves, gross <= 6.
* Pass rule (combined portfolio only; sleeves are shown for information): Newey-West t >=
  max(one-sided Bonferroni t at 5% over K_total, **2.5**), Sharpe at cost x2 > 0, >= 60% positive calendar years.
  The 2.5 floor is stricter than Bonferroni for a first list (1.64) and is there because three markets are tried.
* A stage runs once. Results are written as they are; no re-run with changed parameters.

## 2. FX — `MACRO_FX_V1` (written 2026-12-05, before any FX return statistic was computed)

* Data: BIS daily reference rates (`WS_XRU`) and central-bank policy rates (`WS_CBPOL`) via
  `lab.macro.collect_fx`; Yahoo is a cross-check only. Only coverage/quality facts were looked at
  (`lab_data_macro/raw/fx/QA_REPORT.md`): nine G10 currencies complete from 1999-01-04 (7,148 rows).
* Universe: USD against EUR, JPY, GBP, CHF, CAD, AUD, NZD, SEK, NOK. Fixed, standard, no delisting → data grade
  `pit` (`lab_data_macro/fx/DATA_GRADE`). Emerging currencies are not in V1.
* Return of a long currency position: spot change + policy-rate differential (`lab.macro.panel.build_fx`). The
  policy rate approximates the deposit / forward-implied rate; JPY has no published rate 2001-03..2006-03 and
  keeps its last value. This approximation is why the stress run (cost x2) must stay positive.
* Sleeves: carry (rate differential, long 3 / short 3), 12-month time-series trend (sign of the 252-day return per
  currency), 3-month cross-sectional momentum (63-day return, long 3 / short 3). The 5-year value sleeve of the
  plan is dropped: the ledger's sealed slice allows at most 800 days of warm-up, less than five years.
* Rebalance every 21 rows, lag 1, cost 2 bps one way.
* Windows (`windows.json` market `fx`): selection 1999-01-04..2006-12-31 (engine check), validation
  2007-01-01..2014-12-31 (8 years), sealed 2015-01-01..2026-11-30 (about 12 years). Budgets: validation 2 per
  quarter / 4 lifetime, sealed 2.
* K_total = 1 → threshold t >= 2.5 (the floor).

## 3. Commodities — not specified yet

Free data reachable from this server (`lab_data_macro/raw/cmdty/QA_REPORT.md`): Yahoo front futures are not
roll-adjusted (spurious returns on roll days), expired contracts cannot be downloaded, single-commodity
excess-return indices have no history, US commodity ETFs/ETNs are survivors only (the dead notes return 404),
WisdomTree ETCs need heavy cleaning. A past-data judgment at grade `pit` is therefore not possible today. The
collector stores every live futures contract daily so that roll-correct returns accumulate from 2026-12 on.
The market design waits for an owner decision (forward-only judgment, or a preliminary survivors-only study).

## 4. Crypto 1d — not specified yet

Judged by a forward record (the 2022-2026 data were looked at many times). Spec to be written before 2026-12-16.

## 5. Results

* **MACRO_FX_V1 `prelim` (2026-12-05, validation read #8, 2007-01-01..2014-12-31): not passed.** Combined t 0.20,
  Sharpe 0.07 (cost x2 0.05), +0.6% a year at 7.7% volatility, max drawdown -17.8%, 5 of 8 positive years.
  Sleeves (information): carry t 0.59, 12m trend -0.28, 3m momentum -0.57. Selection-window self-check
  (2000-01..2006-12): t 2.61, Sharpe 0.92. The sealed window (2015-01..2026-11) has not been read; `confirm` needs
  the owner's approval.

## 6. FX — `MACRO_FX_V2`: many ingredients, learned weights (written 2026-12-05, before any V2 statistic)

Owner (2026-12-05): "collect as many ingredients as possible and put them in; learning filters the useless ones".
Implemented as **one pre-registered procedure = one test** (K_total = 2 with V1; threshold stays t >= 2.5):

* Universe: G10 (9) + 15 emerging currencies that have a BIS policy rate (KRW MXN ZAR BRL TRY PLN HUF CZK INR ILS
  CLP COP THB IDR PHP); panel from 1995-01-02 (`lab.macro.panel2`). Member rule (rows <= t): >= 252 bars,
  |policy-rate differential| <= 30% p.a. (no hyper-inflation regime), trailing 1-year volatility >= 2% p.a. (no
  hard peg). Costs: 2 bps one way for G10, **10 bps** for emerging currencies; stress x2.
* 36 ingredients (`lab.macro.features2.NAMES`): 15 price (momentum 5d..12m, volatility, skew, distance to the
  1-year high/low, dollar beta, idiosyncratic volatility), 4 carry, 11 macro relative to the US (equity index,
  inflation, real rate, 10-year yield, slope, real effective exchange rate), 6 sensitivities (VIX, US 10y, S&P 500,
  gold, oil, copper). Extra data: `lab.macro.collect_fx_extra` (Yahoo, BIS, OECD); monthly series enter only
  after a publication lag (CPI 75 days, yields 30, REER 60); files are latest vintage, not point-in-time.
* Learner (`lab.macro.learn`): every ingredient -> cross-sectional rank; pooled ridge predicting the rank of the
  next 21-day return (decided at t, executed at t+1); **one fixed penalty lam = 1** (no tuning: shrinkage is the
  filter). Portfolio: long the top third / short the bottom third by score, scaled to 10% volatility, rebalanced
  every 21 rows.
* Stages: `prelim` — coefficients fitted on rows known by 2006-12-31, statistics on 2007-2014 (one validation
  read); the same run fits and stores the coefficients through 2014-12-31. `confirm` — those stored coefficients on
  the sealed window 2015-01..2026-11 (the sealed slice has only 800 days of warm-up, so nothing is refitted there);
  owner approval required.
* Known weaknesses, stated before the run: (a) the validation days 2007-2014 were already seen for V1 (three
  simple sleeves failed there), so `prelim` is not a clean test — the sealed window is; (b) the policy rate is a
  proxy of the tradable rate, weakest for emerging currencies (non-deliverable markets, capital controls), which
  is why their cost is 5x; (c) about 11 years x 15-24 currencies is little data for 36 ingredients.
* `selfcheck` on the selection window is in-sample (the model is fitted on those days) and only exercises the code.

* **MACRO_FX_V2 `prelim` (2026-12-05, validation read #9, 2007-01-01..2014-12-31): not passed.** t 0.58, Sharpe
  0.21 (cost x2 0.10), +2.2% a year at 10.7% volatility, max drawdown -19.8%, 5 of 8 positive years, cost 1.1% a
  year. In-sample self-check (1999-2006, the training days): t 5.01, Sharpe 1.72. Largest learned weights:
  inflation differential, carry, carry changes, real-rate differential (the carry family); 55,979 training
  samples. The coefficients fitted through 2014 are stored in read #9 for `confirm`; the sealed window has not
  been read.

## 7. Owner decision 2026-12-05 12:45 KST — FX and commodities stopped; all effort on crypto 1d

FX: `MACRO_FX_V1` and `MACRO_FX_V2` both failed `prelim`; the sealed window 2015-01..2026-11 was never read
(sealed 0 of 2; the V2 coefficients through 2014 stay stored in read #9). Commodities: no spec was written. The
daily collector timer `v133-lab-macro-collect` is disabled (the futures-contract archive stops growing; raw data
stay in `lab_data_macro/raw`). Code and specs stay in the repo. Crypto 1d: `lab/CRYPTO1D.md`.
