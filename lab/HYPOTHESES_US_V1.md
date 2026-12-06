# Track A hypothesis list — US fundamentals, v1

Purpose: a fixed, small list of **unfitted** accounting-based cross-sectional signals with a published economic
rationale, run once on the US panel with no parameter tuning. Same discipline as `HYPOTHESES_US_V0.md`: the list, the
portfolio rule and the verdict rule are hashed (`ledger` meta + file sha256) **before any run reads data after
2020-12-31**, and before any V1 signal value or V1 portfolio return is computed. After freezing, nothing here changes;
additions go to a new versioned file and count as additional tests. Frozen 2026-11-28 from the draft
`staging/hyp_v1/HYPOTHESES_US_V1.draft.md` (sha256 `c412bf31fe7018555f1321a6e6a2301d713995f6336649d41093fcd1c9dfdf2b`,
written before any track-B G2 result). Every change against that draft is listed in "Changes against the draft" at the
end; the list table, the definitions, the portfolio rule and the verdict rule are unchanged.

Data grade note: on `survivors_only` data every result from this list is labelled *preliminary* and the sealed window
stays closed (enforced by `lab.ledger`).

## Portfolio rule (identical to V0, for every hypothesis)

- Universe: top 300 by market cap among the store's NASDAQ-labelled common stocks (one share class per company),
  membership refreshed monthly from data dated `<= t-1`, plus the V0 liquidity / plausibility screen (median dollar
  volume over 63 trading days `>= $1,000,000` and `>= 0.0002 x market cap`). Thresholds as frozen in V0.
- Signal value at day `t` uses data `<= t`; higher value = more attractive (long side). Names missing any input of a
  signal are excluded that day. Ranking only, so no winsorisation is applied.
- `q = 0.2` (top/bottom 60 names), equal weight within a leg, `lag = 1`.
- Rebalance: every V1 signal is `slow` (21 trading days); accounting values change at most a few times a year.
- Two measurements per hypothesis: `lh` (long top quintile, beta-hedged with QQQ) and `ls` (long top, short bottom).
- Costs: `lab.costs_us` defaults; stress run at `cost_mult = 2`.
- Market cap `M` = panel `mcap` at row `t` (close at `t-1` x split-adjusted shares known at `t-1`); point-in-time.

## Verdict rule (per hypothesis)

- Evaluation period, preliminary run: 2012-01-01 .. 2020-12-31, one validation read of the ledger for the whole V1 list
  (a single pre-registered spec, its own `spec_hash`). Data after 2020-12-31 is not read. No confirmation run here;
  the same separate-spec requirement as V0 applies before any sealed read.
- Primary statistic: Newey-West t (5 lags) of daily **net** returns in mode `lh`.
- Pass: `t >= bonferroni_t(0.05, K_total)`, **and** net Sharpe positive at `cost_mult = 2`, **and** yearly net return
  positive in at least 60% of years. A preliminary pass means "worth confirming", not "validated".
- **K is cumulative.** `K_total = 20 (V0) + 12 (V1) = 32`. Formula: `lab.stats.bonferroni_t(alpha, K) = Phi^-1(1 - alpha/K)`
  (standard normal quantile, **one-sided**; this is the function that reproduces V0's K = 20 -> 2.81).
  `K_total = 32`: `Phi^-1(1 - 0.05/32) = 2.955`, **threshold 2.96**. Because each hypothesis has a pre-registered sign,
  one-sided is the V0 convention; for reference the two-sided variant `Phi^-1(1 - 0.05/(2*32))` is 3.163 and is reported
  alongside, not used for the pass rule. (Decision for the owner: keep V0's one-sided rule, or switch both lists.)
- V0 verdicts already issued are not changed retroactively; if V0 is re-reported it is also shown against K_total.
- Reported alongside: `ls` results, 2015-onward only, yearly table, turnover, names eligible per month (coverage) for
  each hypothesis, the number of names dropped by the staleness rule. Everything that does not pass is recorded as
  tested-and-failed in the ledger (it still counts toward K).

## Point-in-time accounting rules (apply to every definition below)

- **Availability**: a filed value is usable at day `t` only if its filing date `filed <= t`. For a given
  `(concept, period_end)` use the value from the latest filing with `filed <= t` (amendments filed `<= t` count;
  later restatements do not). Prior-year values (`_{-1}`, `_{-2}`, `_{-3}`) are looked up the same way, for the
  fiscal year whose `period_end` is 365 +/- 35 days earlier than the current one; if none, the name is excluded.
- **Fiscal period**: **latest annual (10-K, full fiscal year)** for flows (revenue, cost_of_revenue, gross_profit,
  operating_income, net_income, operating_cash_flow, capex) and the balance sheet at that fiscal year-end (total_assets,
  equity, total_debt, cash). No trailing-four-quarter variants (avoids Q4 = FY - 9M derivation); TTM would be a
  separate, additional hypothesis set.
- **Staleness**: ignore the latest annual value if `t - period_end > 15 months` (about 90-day filing lag plus one year);
  the name is excluded that day, never filled from older years.
- `gross_profit` = reported value, else `revenue - cost_of_revenue`; neither available -> missing. `capex` is the
  positive cash outflow. `equity` = parent stockholders' equity. Names with `equity <= 0` or `total_assets <= 0` or
  `revenue <= 0` are excluded from any signal that divides by that item.
- Financial firms (SIC 6000-6999) are excluded from every V1 hypothesis (see the table at the end).

## The list (K_V1 = 12)

`M` = market cap. `_{-1}` = prior fiscal year (same availability rule). `TA` = total_assets, `EQ` = equity.

| ID | Name | Definition (value at `t`) | Sign | Speed | Source |
|---|---|---|---|---|---|
| V1-01 | book_to_market | `EQ / M` | + | slow | Rosenberg, Reid & Lanstein 1985; Fama & French 1992 |
| V1-02 | earnings_yield | `net_income / M` (negative earnings kept, they rank low) | + | slow | Basu 1977 |
| V1-03 | cashflow_yield | `operating_cash_flow / M` | + | slow | Lakonishok, Shleifer & Vishny 1994 |
| V1-04 | gross_profitability | `gross_profit / TA` | + | slow | Novy-Marx 2013 |
| V1-05 | operating_profitability | `operating_income / EQ` (approximation of the source: FF use revenue - COGS - SG&A - interest expense over book equity; SG&A and interest are not canonical concepts) | + | slow | Fama & French 2015 |
| V1-06 | roe | `net_income / EQ_{-1}` (beginning-of-year equity) | + | slow | Haugen & Baker 1996; Hou, Xue & Zhang 2015 |
| V1-07 | low_asset_growth | `TA / TA_{-1} - 1` | − | slow | Cooper, Gulen & Schill 2008 |
| V1-08 | low_abnormal_capex | `CE / mean(CE_{-1}, CE_{-2}, CE_{-3}) - 1` with `CE = capex / revenue`; needs 4 consecutive annual values and a positive mean | − | slow | Titman, Wei & Xie 2004 |
| V1-09 | low_accruals_cf | `(net_income - operating_cash_flow) / mean(TA, TA_{-1})` (cash-flow form of accruals) | − | slow | Sloan 1996; cash-flow form per Hribar & Collins 2002 |
| V1-10 | low_noa | `(EQ + total_debt - cash) / TA_{-1}` (net operating assets = operating assets - operating liabilities, which collapses to equity + debt - cash; minority interest and preferred are ignored) | − | slow | Hirshleifer, Hou, Teoh & Zhang 2004 |
| V1-11 | high_leverage | `total_debt / M` (market leverage) | + | slow | Bhandari 1988 |
| V1-12 | piotroski_f8 | sum of 8 binary signals (below), 0..8 | + | slow | Piotroski 2000 (8 of 9 signals) |

Sign `−` means the signal passed to the backtest is the negative of the definition.

V1-12 signals (each 1 if true, else 0; `ROA = net_income / TA_{-1}`, `CFO = operating_cash_flow / TA_{-1}`):
(1) `ROA > 0`; (2) `CFO > 0`; (3) `ROA > ROA_{-1}` (`ROA_{-1}` uses `TA_{-2}`, so a third balance sheet is needed);
(4) `CFO > ROA`; (5) `total_debt / TA < total_debt_{-1} / TA_{-1}`; (6) `gross_profit / revenue` above the prior-year
ratio; (7) `revenue / TA_{-1}` above `revenue_{-1} / TA_{-2}`; (8) no net issuance: split-adjusted shares known at `t`
`<=` shares known one year earlier (from the V0 shares store, `asof` rule). Piotroski's ninth signal (change in current
ratio) needs current assets and current liabilities and is **not** included. Piotroski applied the score within the
highest book-to-market tercile; here it is applied across the whole universe, a deliberate simplification (no B/M
conditioning, so the result is not a replication of the paper).

## Required canonical concepts

Named as in the table being built: `total_assets`, `total_liabilities`, `equity`, `revenue`, `cost_of_revenue`,
`gross_profit`, `operating_income`, `net_income`, `operating_cash_flow`, `capex`, `cash`, `total_debt`. Each annual
row must carry `period_end`, `filed` (filing date) and an annual-versus-quarterly flag.

| Hypothesis | Needs |
|---|---|
| V1-01 | equity |
| V1-02 | net_income |
| V1-03 | operating_cash_flow |
| V1-04 | gross_profit (or revenue + cost_of_revenue), total_assets |
| V1-05 | operating_income, equity |
| V1-06 | net_income, equity (prior year) |
| V1-07 | total_assets (two years) |
| V1-08 | capex, revenue (four years) |
| V1-09 | net_income, operating_cash_flow, total_assets (two years) |
| V1-10 | equity, total_debt, cash, total_assets (prior year) |
| V1-11 | total_debt |
| V1-12 | net_income, operating_cash_flow, total_assets (three years), total_debt, gross_profit, revenue (two years), shares |

Beyond the list: (a) **company sector label (SIC code)**, a static attribute from the SEC submissions data, needed to
exclude financials; without it the exclusion cannot be applied and the run is blocked rather than silently run with
financials. (b) `shares` is already in the store (not an accounting item). (c) `total_liabilities` is not used by any V1
definition (harmless if present; usable only as an `equity` cross-check, which is a QA matter, not a signal input).
(d) Optional for a later 9-signal F-score: `current_assets`, `current_liabilities`; and for the exact FF2015
profitability: `sga_expense`, `interest_expense`. None is needed for V1 as drafted.

## Financials: excluded or not, per hypothesis

V1 rule: exclude SIC 6000-6999 from all twelve. Reason per paper (to be verified against each paper before the freeze;
items marked `?` I could not confirm from memory): V1-01 yes, FF 1992 exclude financials. V1-04 yes, Novy-Marx 2013
excludes them. V1-05 yes (FF factor samples follow the FF convention) `?`. V1-07 yes (CGS 2008 sample is
non-financial) `?`. V1-02, V1-03, V1-06, V1-08, V1-09, V1-11, V1-12: not tied to a source choice; excluded because
`cost_of_revenue`, `capex`, `operating_cash_flow`, `total_debt` and "operating" versus "financing" liabilities have no
comparable meaning for banks and insurers (deposits and insurance reserves are operating liabilities; interest is
revenue). V1-10: excluded for the same reason (the NOA identity treats all debt as financing). Using one rule for the
whole list avoids a per-hypothesis degree of freedom.

## Known at freeze (limitations of the data this list is run on)

- Everything listed under "Known at freeze" in V0 applies unchanged: `survivors_only` grade, 2026 exchange label,
  20-F filers (PDD, JD, BIDU, NTES, ASML, AZN, ARM) absent, share history keyed to the current CIK, one security per
  company, ADS ratios.
- Survivors-only fundamentals: companies that failed or were acquired have no filings in the store. Profitability and
  low-investment signals are therefore flattered; accruals and leverage signals are the most exposed (distress names
  missing). Size of the bias not measured.
- XBRL coverage: structured filings start 2009 (large accelerated filers) to 2011 (smaller companies). Names without the
  required history are excluded; V1-08 (four annual values) and V1-12 (three balance sheets) have the thinnest coverage in
  2012-2013. Eligible-name counts per hypothesis are reported with the results.
- Prior-year values in structured "company facts" data may first appear as comparatives in a later filing; under the
  availability rule they then count as known only from that later `filed` date. This can make growth signals missing,
  never look-ahead.
- Concept tagging differs by company (gross profit, total debt, cash are not uniformly tagged); the canonical table's
  mapping rules decide the definitions, and a mapping change changes the spec.
- Market cap, price and shares are the V0 panel's; any unit error in shares affects the `/ M` signals (V1-01 .. V1-03,
  V1-11) and is only partly caught by the liquidity screen.
- Several hypotheses are strongly correlated (B/M, earnings and cash-flow yield; gross and operating profitability, ROE).
  Bonferroni over K_total treats them as independent and is conservative.
- Annual-only data: a signal can be up to 15 months old. The edge from newer quarterly information is not tested.
- **Track-B overlap (disclosure).** Before this freeze, track-B grammar G2 (`lab/search`, 2026-11-28) evaluated close
  analogues of V1-01..V1-07, V1-09, V1-10 and V1-11 (book/earnings/cash-flow yield, gross profitability, operating
  margin, ROE, asset growth, accruals, NOA, debt / market cap; G2 versions differ in details) as part of 870,240
  candidates on the 2012-2017 selection window, and their single-factor t values (mode lh, q 0.2, monthly) were seen:
  B/M 0.20, E/P -0.62, CF/P 0.52, GP/A -0.29, ROE 0.17, low asset growth 1.40, low accruals -0.08, low NOA 1.34,
  debt/M 1.24. The list itself was written before that (draft hash above) and was not changed because of it. No V1
  portfolio was computed with this code before the freeze; a coverage count (names with a value per year, no
  returns) was run as a rehearsal.

## Deliberately not in v1

- Trailing-four-quarter and quarterly signals (earnings surprise, SUE, ROA changes), analyst-based signals, text and
  non-accounting data, industry-adjusted variants (adding sector neutralisation is a free choice made after the fact).
- Composite scores and quality indices other than the single Piotroski count (Asness-Frazzini-Pedersen QMJ, FF five-factor
  combinations): their component weights are free parameters.
- Sales growth, R&D intensity, dividend yield, net payout yield, buyback yield (net issuance is already V0 H18):
  deferred to a later list to keep K small.
- Value-conditioned versions (Piotroski inside high B/M, profitability inside value): conditioning thresholds would be
  free parameters.
- Anything with a free parameter chosen by looking at results; parameter variation belongs to Track B.

## Open items settled at the freeze (2026-11-28)

1. **One-sided** Bonferroni, as V0 (`lab.stats.bonferroni_t`): `K_total = 32` -> **t >= 2.955**. The two-sided value
   3.163 is reported alongside only.
2. Ties (V1-12 is an integer score): the backtest rule applies unchanged (`lab.backtest.target_weights`: stable sort,
   among equal values the lower column index ranks lower; `k = floor(q n)` per leg).
3. SIC: `sic.parquet` (current SIC from SEC submissions, static, not point in time) is in the store; sids without a SIC
   row are excluded like financials. Concept mapping: `lab.collectors.fundamentals.CONCEPT_MAP` (us-gaap tags ->
   canonical concepts) as stored in snapshot `24509288…`; `gross_profit` = reported, else `revenue - cost_of_revenue`
   in the same filing; `total_debt` (one filing, one period) = `debt_total` if reported; else the long-term
   noncurrent part (or `debt_long_term_total - debt_long_term_current`) + current debt, where current debt is
   `debt_current` if reported (it already contains short-term borrowings and current maturities), else
   `short_term_borrowings + debt_long_term_current` as reported; else `debt_long_term_total` (it contains current
   maturities) + `short_term_borrowings`; else current debt alone; else **0** when that filing reports total assets
   for the period and no debt tag at all (debt-free firms); otherwise missing. `cash` = the canonical `cash` concept;
   `equity` = `book_equity`. Fiscal-year values come from annual reports (10-K, 10-K/A, 10-KT) only; a 10-Q's
   comparative year-end balance sheet does not define a fiscal year. Implementation: `lab/signals_v1.py` (its
   source is in the list hash). V1-12 signal (8) counts H18 <= 1e-9 as no net issuance (floating-point rounding).
5. Data: the run is pinned to store snapshot `24509288c51031e4…` (hashed; another snapshot is refused). Filings dated
   after the panel's last row are not read.
6. Reported alongside (not part of the verdict): the 2018-01-01 .. 2020-12-31 sub-period, the part of the
   evaluation period that track-B G2 never saw.
4. Financials: the single rule (exclude SIC 6000-6999 from all twelve) is kept; the `?` items were not re-verified
   against the papers. This changes nothing in the run (one rule for all).

## Changes against the draft (all made after track-B G2 results were seen)

- Status lines and the "Open items" section (settled as above); no definition, sign, speed, portfolio or verdict text
  was changed. The evaluation period stays 2012-01-01 .. 2020-12-31 as drafted: shortening it to the unseen
  2018-2020 part after seeing that these factors were near zero in 2012-2017 would itself be a result-driven choice.
- "Known at freeze" gained the track-B disclosure below; its last bullet was corrected (it said no V1 signal value had
  been computed, which stopped being true with G2).
- After an independent code review (2026-11-28, before any V1 portfolio was computed): debt-free firms get
  `total_debt = 0` instead of being excluded; current debt is no longer double counted; fiscal years come from 10-K
  filings only; the issuance tolerance in V1-12; the snapshot pin; the 2018-2020 sub-period report (settled items
  3, 5, 6). These change the implementation of the drafted definitions, not the list.
