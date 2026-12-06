# Track A hypothesis list — US daily, v0 (DRAFT until frozen)

Purpose: a fixed, small list of **unfitted** cross-sectional signals with a published economic rationale, run once on
the US panel with no parameter tuning. The list, the portfolio rule and the verdict rule below are hashed
(`ledger` meta + file sha256) **before any run reads data after 2020-12-31**. After freezing, nothing here changes;
additions go to a new versioned file and count as additional tests.

Data grade note: on `survivors_only` data every result from this list is labelled *preliminary* and the sealed
window stays closed (enforced by `lab.ledger`).

## Portfolio rule (identical for every hypothesis)

- Universe: top 300 by market cap among the store's NASDAQ-labelled common stocks (one share class per company),
  membership refreshed monthly from data dated `<= t-1`. Market cap and prices are point-in-time; the exchange
  label and the security list are NOT (see "Known at freeze").
- Liquidity / plausibility screen (eligibility at each refresh, data `<= t-1`): median dollar volume
  (`close * volume`) over the previous 63 trading days (at least 20 finite values) `>= $1,000,000` **and**
  `>= 0.0002 x market cap` (0.02 % of the cap per day). Reason: on the free store some old bars carry a later reverse-split basis and some first share
  counts carry unit errors, which inflate market caps 10-1000x; dollar volume does not depend on either. Thresholds
  fixed 2026-11-28 from the 2010-2020 membership table (no returns looked at), never changed afterwards.
- Signal value at day `t` uses data `<= t`; higher value = more attractive (long side).
- Names need the full look-back of the signal to be ranked; names without it are excluded that day.
- `q = 0.2` (top/bottom 60 names), equal weight within a leg, `lag = 1`.
- Rebalance: `slow` signals every 21 trading days, `fast` signals every 5 trading days (column below).
- Two measurements per hypothesis: `lh` (long top quintile, beta-hedged with QQQ) and `ls` (long top, short bottom).
- Costs: `lab.costs_us` defaults; stress run at `cost_mult = 2`.

## Verdict rule (per hypothesis)

- Evaluation period, **preliminary run** (data grade `survivors_only`): 2012-01-01 .. 2020-12-31 (9 calendar
  years; the start was moved from 2010-01-01 because the free share-count data fill a top-300 universe only from
  2011-09 on — decided from coverage counts only), i.e. the
  selection and validation windows together, obtained through **one** validation read of the ledger for the whole
  frozen list (the list is a single pre-registered spec). Data after 2020-12-31 is not read by this run.
- **Confirmation run: not part of this frozen list.** The confirm stage of V0 is disabled in code
  (`confirm_enabled: false`). A confirmation protocol (per-hypothesis verdicts instead of one bundle, and a warm-up
  long enough for H19's 5-year look-back) will be registered as a separate spec before any sealed read. The sealed
  window stays closed until then, and in any case while the data grade is `survivors_only`.
- Primary statistic: Newey–West t (5 lags) of daily **net** returns in mode `lh` over the evaluation period.
- Pass: `t >= bonferroni_t(0.05, K)` where `K` = number of hypotheses in the frozen list (K = 20 → 2.81),
  **and** net Sharpe positive at `cost_mult = 2`, **and** the sign of yearly net return positive in at least 60% of years.
- A preliminary pass means "worth confirming", not "validated".
- Reported alongside, not part of the pass rule: `ls` results, results from 2015 onward only (post-publication for
  most of these), yearly table, turnover, the number of historical index members with no price history.
- Everything that does not pass is recorded as tested-and-failed in the ledger (it still counts toward K).

## Known at freeze (limitations of the data this list is run on)

- Data grade `survivors_only`: securities listed on 2026-07-31 only; no delisted names (survivorship bias, size not
  measured).
- The exchange label is the 2026-07-31 value: any company that moved to NASDAQ after 2012 is treated as NASDAQ in
  2012-2020, and companies that left NASDAQ are missing (which names moved is not verified from this store). This is
  a selection that uses information from after the evaluation period.
- Foreign private issuers filing 20-F (e.g. PDD, JD, BIDU, NTES, ASML, AZN, ARM) are absent: the share-count source
  is SEC 10-K/10-Q cover data.
- Share history is keyed to the current CIK: companies reorganised under a new CIK enter only from the new CIK's
  first filing (Alphabet from 2016-02, Broadcom from 2018-06, Linde from 2018-11, NXPI from 2012-04, ZG from 2016-11).
- One security per company: the store holds a single sid per CIK (the one the importer kept; `universe_meta`
  reports 0 multi-class companies), so the class-selection rule never acts. Whether the kept class is the more
  liquid one (e.g. FWONA, LBRDA, ZG) is not verified; its share count is the company-level count.
- The liquidity screen removes the illiquid tail that H14 (Amihud) and H15 (turnover) sort on; their spread is
  measured inside a screened universe.
- ADS ratios: present-day ratios applied to all history for 8 issuers; AMRN and DBVT overridden to no ratio because
  their ADS ratio changed after 2020 (`lab_data/ads_ratios_lab.OVERRIDE.md`).
- Before the freeze, 2010-2020 universe membership, market caps, dollar volume, coverage and single-name daily moves of
  members were inspected outside the ledger for data QA (to set the start date and the screen). No signal value and
  no portfolio return was computed for that inspection.

## The list (K = 20)

Look-backs are in trading days. `r` = daily total return, `mkt` = QQQ daily return, `resid` = residual of a rolling
252-day regression of `r` on `mkt` (coefficients from data `<= t`).

| ID | Name | Definition (value at `t`) | Sign | Speed | Source |
|---|---|---|---|---|---|
| H01 | mom_12_1 | cumulative `r` over `t-252 .. t-21` | + | slow | Jegadeesh & Titman 1993 |
| H02 | mom_6_1 | cumulative `r` over `t-126 .. t-21` | + | slow | Jegadeesh & Titman 1993 |
| H03 | mom_12_7 | cumulative `r` over `t-252 .. t-126` | + | slow | Novy-Marx 2012 |
| H04 | high_52w | total-return price index at `t` / its max over `t-252 .. t` | + | slow | George & Hwang 2004 |
| H05 | resid_mom_12_1 | sum of `resid` over `t-252 .. t-21` divided by its std | + | slow | Blitz, Huij & Martens 2011 |
| H06 | mom_12_1_voladj | H01 divided by std of `r` over `t-252 .. t` | + | slow | Barroso & Santa-Clara 2015 (risk-managed momentum, cross-sectional form) |
| H07 | rev_5 | cumulative `r` over `t-5 .. t` | − | fast | Lehmann 1990 |
| H08 | rev_21 | cumulative `r` over `t-21 .. t` | − | fast | Jegadeesh 1990 |
| H09 | resid_rev_21 | sum of `resid` over `t-21 .. t` | − | fast | Da, Liu & Schaumburg 2014 |
| H10 | low_vol_252 | std of `r` over `t-252 .. t` | − | slow | Blitz & van Vliet 2007 |
| H11 | low_ivol_21 | std of `resid` over `t-21 .. t` | − | fast | Ang, Hodrick, Xing & Zhang 2006 |
| H12 | low_beta_252 | regression beta over `t-252 .. t` | − | slow | Frazzini & Pedersen 2014 |
| H13 | low_max_21 | max daily `r` over `t-21 .. t` | − | fast | Bali, Cakici & Whitelaw 2011 |
| H14 | illiq_amihud_252 | mean of `abs(r) / dollar volume` over `t-252 .. t` | + | slow | Amihud 2002 |
| H15 | low_turnover_252 | mean of `volume / shares` over `t-252 .. t` | − | slow | Datar, Naik & Radcliffe 1998 |
| H16 | vol_shock_21 | mean dollar volume `t-21 .. t` / mean dollar volume `t-252 .. t` | + | fast | Gervais, Kaniel & Mingelgrin 2001 |
| H17 | small_size | log market cap (point-in-time) | − | slow | Banz 1981 |
| H18 | net_issuance_252 | log(split-adjusted shares known at `t`) − log(shares known at `t-252`) | − | slow | Pontiff & Woodgate 2008 |
| H19 | seasonal_same_month | mean return, over the previous 5 years, of the calendar month that contains date `t` + 15 calendar days (the middle of the 21-day holding period) | + | slow | Heston & Sadka 2008 |
| H20 | skew_low_252 | skewness of `r` over `t-252 .. t` | − | slow | Boyer, Mitton & Vorkink 2010 (lottery preference) |

Sign `−` means the signal passed to the backtest is the negative of the definition.

## Deliberately not in v0

- Fundamental signals (book-to-market, earnings yield, gross profitability, asset growth, accruals): need a
  point-in-time fundamentals table parsed from SEC filings. Planned as `HYPOTHESES_US_V1` — a separate list with
  its own K added to this one for the multiple-testing count.
- Anything with a free parameter chosen by looking at results. Parameter variation belongs to Track B and is
  counted in the trial ledger.
