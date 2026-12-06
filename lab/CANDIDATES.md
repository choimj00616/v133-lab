# Track C — candidate lists from the search (rules, written 2026-11-28 before any candidate was picked)

Track B (mass search) cannot pass anything with useful power: its max-t critical values (5-7) over 1-6 years of
test days need an annual Sharpe of about 3-5. From now on track B only **proposes**. A few candidates are taken out
of its results by the fixed rule below, frozen as a versioned list, and judged on data the search never saw, with a
Bonferroni threshold over the few candidates. No pass criterion of any track is changed; costs are unchanged.

## 1. Picking candidates (condense rule C1)

Runs and their gate statistic (the statistic each run already reports; nothing new is computed for ranking):

| market | run | gate statistic (days) |
|---|---|---|
| us | `G1_20261128`, `G2_20261128` | t on the whole selection window 2012-2017 (`results.feather`) |
| us | `G3_us_20261128` | `t_test`, test days 2016-2017 |
| us | `G3L_us_long_20261128` | `t_test`, test days 2012-2017 (generations up to the cut, recorded in the list) |
| crypto | `G3_crypto_20261128` | `t_test`, test days 2024-05-01..2025-06-30 (generations up to the cut) |
| crypto | `G3W_crypto_wide_20261128` | `t_test`, same days (generations up to the cut) |

G4 (walk-forward ridge) is not used: its best gate t is below 3 in every market (section 1, step 2).

Per run:
1. Every distinct candidate the run evaluated (GP runs: every key in `gens/`, the maximum `t_test` row per key).
2. Eligible: gate t >= 3.0 and Sharpe at cost x2 on the gate days > 0.
3. The 200 eligible with the highest gate t (ties: key text order). Their daily net on the gate days is
   recomputed with the run's own fast evaluator on the run's own selection file (no new data).
4. Greedy clustering in gate-t order: a candidate joins the first cluster head with |correlation| >= 0.5 of daily
   net on the gate days, else it starts a new cluster.
5. Heads taken: **us: the first head of each run; crypto: the first two heads of each run.**

Across runs of one market: run order us `G3L, G3, G2, G1`, crypto `G3W, G3`. A head whose daily net has
|correlation| >= 0.5 with an earlier taken head on their common days is dropped (not replaced).

Fixed economic entries: **none** (amended 2026-11-28 19:00 KST, before any list was frozen, see section 6).

## 2. Lists

`lab/CANDIDATES_<LIST>.json` (us: `US_C1`, crypto: `CR_C1`): every entry with its key, universe, source run
and gate statistics, plus the condense cut. The list hash (sha256 over the canonical JSON of the list file, the
evaluator source, the portfolio/pass constants and the market's frozen windows hash) is registered in the ledger
(`register_spec('track_c_<market>', '<list>')`). A changed list is a new list and its entries count again.

## 3. Evaluation

The official backtests (`run_backtest` / `run_backtest_crypto`), the run's own cost model (costs_us defaults,
crypto 6.5 bps per side), cost x2 stress, the entry's own rebalance / q / mode. Signals are recomputed from the
entry's features on the released slice with the same definitions as in the search. Decision rows are anchored to
the first row of the run's selection file (so the rebalance phase is the search's). Statistics on daily net returns
(crypto 4h rows compounded per UTC day), Newey-West t with 5 lags.

Pass rule (all three): t >= one-sided Bonferroni t for alpha 0.05 over K_total; Sharpe at cost x2 > 0; share of
positive periods >= 60% (us: calendar years, crypto: calendar quarters, a period counts when it has >= 20 days).
K_total: us = this list + 32 earlier US lists (V0 20 + V1 12); crypto = this list (first crypto list).

## 4. Stages (each runs once per list; every read goes through `lab.ledger`)

* **crypto `reference`** — one validation read of 2025-07-01..2026-11-27. This window is **contaminated** (the old
  system `/opt/v133_evo` searched and gated on it), so the result is a reference check only: it can stop a weak
  candidate early but never counts as a pass. Statistics on the validation days only.
* **crypto `forward`** — the sealed window 2026-12-16..2027-12-15, recorded by the lab's own forward recorder from
  Bybit public data (decisions logged before the returns exist). One sealed read after 2027-12-15. This is the
  judgment. Every entry of the list is judged, whatever `reference` showed.
* **us `prelim`** — one validation read; statistics on 2018-01-01..2020-12-31 only (the search never saw these
  days). Preliminary (survivors-only data) and informational.
* **us `confirm`** — the sealed window 2021-01-01..2026-11-27, only once the store grade is `pit` (the ledger refuses
  otherwise). Every entry of the list is judged, whatever `prelim` showed. This is the judgment.

Results on survivors-only data are always labelled preliminary.

## 5. Why picking now is not optional stopping

`lab/search/SEARCH_B.md` (no optional stopping) forbids declaring track-B survivors at a time chosen after looking. Track C declares no
survivor: it picks candidates (at any time, by rule C1) for a test on days the search never used, with its own
threshold. When the candidates were picked cannot bias that test. The track-B cut-off dates stay as they are.

## 6. Amendment 2026-11-28 19:00 KST (before any list was frozen)

The first version of section 1 added two fixed crypto entries, `low_beta_ls` and `low_beta_lh`
(`neg(f:c_beta_180)|rb42|q0.2|ls/lh`, top 100), described as "what the crypto_wide search pointed to". That
description was a misreading: the search's heads use `c_beta`/`c_rho` inside composite trees whose top leg leans to
**high** BTC correlation. A direction check on selection data (6 evaluations, recorded in the ledger as track C
family `C1-direction-check` before they ran) gave test-day t (iid) for `neg(f:c_beta_180)` of -0.53 (top 100, ls),
+0.36 (top 50, ls), -1.36 / -1.81 (lh), and correlations of 0.08-0.33 with the crypto_wide heads. The two entries
are removed and **not replaced** (adding the better-looking `f:c_rho_180` after seeing it would be picking by hand).
Removing candidates before freezing, on selection data, does not touch the days the lists are judged on.

## 7. Amendment 2026-11-28 19:30 KST — CR_C1 reference crashed; CR_C2

`CR_C1` (frozen 43e1d6d6) ran its `reference` stage: validation read 3 was charged and released, then the official
backtest of one entry raised `portfolio wiped out or non-finite on row 10270 (2025-09-08 16:00)` (the entry's NAV
reached <= 0; no single coin moved > 100% on that row — a data check of the price panel, no strategy return looked
at) and the run stopped before any statistic was written. Information revealed: one of the four entries lost its
whole NAV in the validation window by 2025-09-08; which one and every other number are unknown. Read 3 stays
unclosed in the ledger (spent).

Fix: an entry whose backtest reaches NAV <= 0 now fails on its own (verdict false, reason recorded) and the other
entries are still evaluated — the search's fast evaluator already counted such candidates as NaN. The evaluator is
part of the list hash, so `CR_C1` can never run again; **`CR_C2`** holds the same four entries unchanged and, by
section 2, they count again: K_total = 4 + 4 = 8. Its `reference` stage uses a second validation read (the
revealed fact cannot change what is tested: the entries are fixed). The forward recorder records `CR_C2`.
A crashed stage now refuses to re-run instead of reporting "already ran".

## 8. Owner decision 2026-11-28 19:40 KST — weekly watches of the crypto forward record

The owner chose to watch the forward record weekly before the judgment. Implemented without touching the ledger
schema or the sealed budget: `Ledger.grant_monitor` records the grant for one list hash (`CR_C2`), and
`Ledger.monitor_slice` records every watch (insert-only `specs` rows, committed before any data is returned; at most
one watch per 6 days). A watch never closes, passes or bans anything. Watching cannot change the list, its pass
rule or its judgment date (all in the list hash); stopping or re-defining early on what a watch shows is not
allowed. The judgment stays the single sealed read after 2027-12-15. A list frozen later is judged only on data
after its own freeze date (the watched days are not clean for it). Tool: `lab/ops/forward_monitor.py`, weekly.

## 9. Rule C2 and schedule (written 2026-11-28 20:30 KST, before the new runs started)

Same steps 1-4 as C1 (gate t >= 3, cost x2 Sharpe > 0 on the gate days, top 200, greedy |rho| >= 0.5 clusters).
A head with |rho| >= 0.5 on common gate days with any entry of an earlier list of the market, or with an earlier
taken head, is dropped (not replaced).

* **US_C2** — cut 2026-12-05 12:00 KST (generations up to then): run `G3UW_us_wide_20261128`, the first **3**
  heads. Stages as US_C1 (`prelim` 2018-2020, `confirm` sealed once the grade is pit). K_total = 36 + K.
* **CR_C3** — cut 2026-12-15 12:00 KST, frozen before 2026-12-16 00:00 UTC: runs in the order
  `G3X_crypto_xwide_20261128`, `G3W_crypto_wide_20261128`, `G3_crypto_20261128`, the first **2** heads of each.
  Stages as CR_C2 (`forward` on the sealed window 2026-12-16..2027-12-15 is the judgment; weekly watches as
  section 8; `reference` needs a validation read, the 2026Q4 quota is spent, so at the earliest in 2027Q1).
  K_total = 8 + K (CR_C1 4 + CR_C2 4 + this list).
* Lists frozen after 2026-12-16 are judged on forward data after their own freeze date only (a later sealed span
  needs a new window entry; the current crypto sealed budget is 2 = CR_C2 + CR_C3).

## 10. Amendment 2026-11-28 21:10 KST (before the run below produced anything)

Owner decision: merge the collected delisted NASDAQ names. 1,754 of 1,994 merged (240 dropped: 235 same CIK and
5 same name with an overlapping range in the store, i.e. renamed survivors). New US snapshot 90b659a8; the grade
stays `survivors_only` (about a third of delisted names), so the sealed window stays closed. US_C2 now reads the run
`G3UW_us_wide_dl_20261128` (us_wide on the merged data); the earlier `G3UW_us_wide_20261128` (survivors only, a few
hours old) is stopped, its trials stay counted. Track C v2 judges every US entry under both delisting returns
(-30% for unknown reasons, and 0%): it passes only if it passes under both.

## 11. Owner decision 2026-11-29 — US_P1: one combined portfolio of simple factors, judged on 9 clean years

Written and committed before `lab.search.simple` was run (nothing of it had been evaluated; a timing probe ran
without printing statistics). Owner choices: train 2002-2011 / evaluate 2012-2020, US_C2 replaced, inverse-vol
weights from the train days, us_wide search kept running (propose-only).

* **Why the window is clean.** The frozen US windows stay as they are (selection 2012-2017, validation 2018-2020,
  sealed 2021-01-01..2026-11-27). Every existing US search gated on 2012-2017, so its candidates are clean only on
  2018-2020. US_P1 is produced by a process that **never loads a row after 2011-12-31** (the selection file is cut
  before features, universe or returns are computed; `lab/search/simple.py` asserts it): for this list
  2012-2020 (nine years) are days its construction never saw. Hand-picked elements (e.g. US_C1-04) are excluded
  for the same reason; the library is mechanical.
* **Extraction** (`lab/search/simple.py`, rules in its docstring): us_wide constants (dollar-volume top 1000,
  costs_us, QQQ hedge, beta window 60), library = every F1 feature `f:a` and every pair `add(f:a,f:b)`,
  `sub(f:a,f:b)` (one operator, depth <= 2) at rb 5 and 21, q 0.1, ls; mirrors `neg(...)` evaluated for expressions
  with train t < -2.5. Gate on 2002-2011: NW t >= 3 at cost x1 and Sharpe at cost x2 > 0 under both delisting
  variants (panel -30% and 0%). Survivors by train t descending; greedy |rho| <= 0.4 on train daily net; at most
  5, at least 3 (else no list). Weights `w_i ∝ 1/sd_i` (train daily net), fixed in the list. Every evaluation is
  recorded with `Ledger.record_trials` (us, track C, family P1).
* **Entry.** One entry `US_P1-01` of kind `combo` (evaluator `lab.candidates3`, spec `track_c3_us/US_P1`): daily
  `sum_i w_i net_i`, every sleeve its own `run_backtest` book and costs (no netting between sleeves). Only the
  combined series is judged; sleeves are shown for information.
* **Stages.** `prelim_long`: one validation read with `include_selection` (ledger-released panel through
  2020-12-31), statistics on 2012-01-01..2020-12-31; preliminary (survivors-only data). `confirm`: the sealed
  window once the grade is pit — the judgment, unchanged.
* **Pass rule (unchanged criteria).** t >= one-sided Bonferroni t for alpha 0.05 over K_total = 1 + 36 (US_V0 20,
  US_V1 12, US_C1 4) = 37 → t >= 3.00; Sharpe at cost x2 > 0; positive calendar years >= 60% (>= 6 of 9); passes
  under the panel delisting return and under 0%.
* **Parity pre-flight (free).** The official evaluator on the store panel cut at 2011-12-31 must reproduce each
  sleeve's extraction train t within 0.10 (fasteval's documented untradable-day simplification plus the store
  panel's longer warm-up history) before any read.
* **US_C2 cancelled** (section 9). Its timer was disabled on 2026-11-29 before the cut, so no head was ever taken
  and nothing was read; the us_wide trials stay counted. K_total of later US lists does not include US_C2.

### 11a. Result of the extraction (2026-11-29 04:02 KST)

`lab.search.simple run` (commit 7036be9): 10,082 library keys + 1,646 mirrors evaluated on 2002-2011 (recorded
as US trials, family P1). Gate survivors: 2 under the panel delisting return, the same 2 under 0%
(`neg(add(f:logdv_63,f:mom_5_0))|rb21` train t 3.16, `neg(add(f:intra_5,f:logdv_63))|rb21` t 3.11; |rho| > 0.4).
One uncorrelated survivor < 3: **no list written, as the rule says.** Nothing after 2011-12-31 was loaded, so
2012-2020 remain unseen for any later extraction rule (a changed rule needs an owner decision and a new list id).

### 11b. Owner decision 2026-11-29 04:10 KST — US_P2 (written before US_P2 ran)

Same extraction and evaluation as US_P1 (section 11) with one change: the train-day gate is NW t >= 2.0 (instead
of 3.0; mirrors for train t < -1.5). Everything the gate uses lies in 2002-2011, so 2012-2020 stay unseen; the
pass rule of the evaluation (t >= Bonferroni t over K_total = 37, cost x2 Sharpe > 0, >= 6 of 9 positive years,
both delisting variants) is unchanged. US_P1 has no list and is not counted in K. Run:
`python -m lab.search.simple run --list US_P2`, then `lab.candidates3 freeze / parity / run --stage prelim_long`.

### 11c. 2026-11-29 13:30 KST — US_P2's prelim_long crashed; US_P3

US_P2 (spec 62e75984…, frozen 09:14, parity OK 11:45) ran `prelim_long` at 12:07: validation read 6 was charged
and released (`include_selection`: the store panel from 1980-03-17 through 2020-12-31), and the run was killed by
its 14 GB memory cap at 12:53, before any statistic was computed or written (log ends at the release; no report).
The read stays spent and unclosed; the stage is not re-run (as CR_C1, section 7).

Fix (evaluator only, no rule change): `lab.candidates3.from_anchor` drops the rows before the list anchor
2000-01-03 (copies, so the 1980 slice is freed) in `run` and `parity` — the extraction and the parity pre-flight
already started there — and the two delisting variants run one after the other with memory released in between.
A memory rehearsal on the selection panel (no read, statistics never printed) checks the peak first.

**US_P3** = the same single entry (same five sleeves and weights, copied from the US_P2 file). US_P2 counts in K:
K_total = 1 + 32 + 4 (US_C1) + 1 (US_P2) = 38 → t >= 3.01. All other rules of section 11/11b unchanged. Its
`prelim_long` is a new validation read (#7) and runs only with the owner's approval.

## 12. Owner decision 2026-11-29 22:00 KST — G3E in rule C2 for CR_C3 (written before the CR_C3 cut)

Owner: focus on the crypto genetic search (SEARCH_B section 12: engine v2 G3E with open-interest / premium
features). Amendment to section 9, before the cut (2026-12-15 12:00 KST) and before any CR_C3 head was taken:

* **Runs of CR_C3**: `G3X_crypto_xwide_20261128`, `G3W_crypto_wide_20261128`, `G3_crypto_20261128`,
  **`G3E_crypto_e2_20261129`** (last in order, so an earlier run wins a cross-run duplicate), the first 2 heads
  of each (at most 8 entries). Same steps 1-4 and |rho| >= 0.5 drop against CR_C2 and earlier heads.
* **Evaluator of CR_C3**: `lab.candidates4` (spec `track_c4_crypto/CR_C3`), a copy of `lab.candidates2` that
  also computes the F3E features `e_*` from `LAB_CRYPTO_EXT_DIR` (cut at the last bar of the given panel; for
  entries without `e_*` it is identical). `lab.candidates2` is not changed (its source is inside US_P3's hash).
  The forward recorder, the weekly watch and the chart worker use `lab.candidates4` for CR_C3 and the forward
  extension store `lab_data_crypto_fwd/ext` (open interest / premium collected hourly by
  `lab.collectors.bybit_forward` from 2026-09-01; the research extension store comes from the old system's copy
  of the same Bybit series — a documented source difference for the forward record).
* Judgment unchanged: `forward` on the sealed window 2026-12-16..2027-12-15, K_total = 8 + K, weekly watches as
  section 8. Propose-only G3E has no track-B pass; its heads reach the judgment only through this list.

## 13. Owner decision 2026-12-05 11:35 KST — all 4h work stopped (lab rebuilt as FX / commodities / crypto-1d)

The owner chose "stop everything 4h" (asked explicitly, with the irreversibility of the forward record stated).

* **Searches.** `v133-lab-gp2@crypto_e2` (G3E) stopped cleanly at gen 22907 and disabled; G3 / G3W / G3X were
  stopped earlier (12-02, 12-05). All trials stay counted in the ledger. No run is deleted.
* **CR_C3 cancelled before its cut** (timer `v133-lab-c2-CR_C3` disabled 2026-12-05; the cut was 2026-12-15): no
  head was ever taken, no list file exists, nothing was read. Sections 9 and 12 are closed without a list.
* **CR_C2 forward stage abandoned.** The recorder, the weekly watch and the chart-signal worker timers are
  disabled. No sealed read and no watch was ever made (crypto reads: 2 validation reference reads only; sealed 0
  of 2). The rehearsal chain (8 rows, head `bc807a1c…`) and the frozen list stay as records; CR_C2 has no
  judgment and will not get one. Its 4 entries (and CR_C1's 4) stay counted in K for any later crypto list.
* The Bybit collector (`v133-lab-bybit-fwd`, hourly public data with the cumulative instrument registry) keeps
  running: it is data, and the crypto-1d lab needs the registry for a point-in-time forward universe.
* Nothing frozen is edited: `windows.json` entries, list files and evaluators `candidates*.py` stay as they are.
