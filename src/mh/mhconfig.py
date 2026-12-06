"""Constants for the mid-horizon lanes.  Cost guards are derived from the main
config so they can never be weaker than the arena's cost model.

A *lane* is one time frame the research lab evolves on: ``1d · 4h · 1h · 15m · 5m``.
``MH_TF`` selects exactly one lane per process (unset = ``4h``, the frozen legacy lane).
Every bar count below is derived from hours/days through ``bars()`` so a lower frame can
never silently inherit a 4 h window (``WARM=420`` used to mean 70 days on 4 h and 35 hours
on 5 m).  The 4 h lane's integer constants are preserved bit-for-bit: ``bars(1680) == 420``,
``bars(720) == 180``, ``bars(2160) == 540``, ``int(547.5*24/4) == 3285``.
"""
import os
import sys
import time

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import config as _main  # noqa: E402

BASE = _main.BASE
HIST_DIR = os.path.join(BASE, "data", "hist")
STATE_DIR = os.environ.get("MH_STATE_DIR", os.path.join(BASE, "state"))
REPORT_DIR = os.path.join(BASE, "reports")
LOG_DIR = os.path.join(BASE, "logs")
DB_PATH = os.environ.get("MH_DB", os.path.join(BASE, "db", "mh.sqlite"))

REST = "https://api.bybit.com"
HIST_START_MS = 1609459200000          # 2021-01-01 UTC
CRYPTO_SYMBOL_TYPES = ("", "innovation")   # excludes stock / ETF / commodity / forex perps
OI_PREMIUM_TOP = 250                   # OI / premium-index fetched for the top-N by turnover

# ---- cost model (per side, bps of traded notional) -------------------------
# perp taker: half the arena round trip + fixed slippage, never below the arena
PERP_COST_BPS_SIDE = _main.FEE_BPS_ROUND_TRIP / 2.0 + _main.SLIP_BPS_FIXED   # 6.5
SPOT_FEE_BPS_SIDE = 10.0               # Bybit spot taker 0.10 %
SPOT_COST_BPS_SIDE = SPOT_FEE_BPS_SIDE + _main.SLIP_BPS_FIXED                 # 11.0
assert PERP_COST_BPS_SIDE >= 6.5 and SPOT_COST_BPS_SIDE >= 11.0, "cost guards must not be weakened"

# ------------------------------------------------------------------ lanes
# bar_hours : bar length on the decision grid (execution is one bar later, or 1 h for
#             bar_hours >= 1 so the 4 h accounting stays exactly what the archive was built on)
# months    : evaluation window from the newest bar (None = full history since 2021-01-01).
#             Storage is always full history; the window is a setting, so widening it later
#             never needs a new backfill.
# univ      : point-in-time liquidity universe (max rank) of the lane
# budget    : full-fidelity evaluations requested per cycle (upper bound; time binds first)
# time_s    : hard stop of one cycle in seconds
# cache     : per-worker feature cache budget (bytes)
# carry/ml  : lanes that may evolve delta-neutral carry books / LightGBM genomes
# series_d   : store elite return streams aggregated per day (sub-4h lanes: the bar-level
#             stream of a 5 m lane is 100 k floats, 40 elites would be 2.6 GB)
# mem_high / mem_max : cgroup hints used when the runner installs the unit (informational)
#
# 2026-11-16 21:00 Opus 합의안 ②: 15m/5m **GP 슬롯 제거**.  같은 보유 rung(4h~3d)을 쓰는
# 5m/15m 레인은 결정 격자만 촘촘한 4h 실험이라 새 정보 없이 시행 수만 늘렸다(4h 엘리트 48%가
# 같은 {size,updown_42,fund_chg}).  회수한 15/48 슬롯은 4h·1h·1d 로 돌리고, 5m/15m 은
# **4h 북의 실행 타이밍 오버레이**(`mh.overlay`, weight 0 인 GP 레인 대신 별도 job)로 재정의한다.
LANES = {
    "1d":  dict(bar_hours=24.0, months=None, univ=150, workers=8, budget=16000, time_s=1620,
                cache=0.5e9, carry=True, ml=True, series_d=False, weight=8),
    "4h":  dict(bar_hours=4.0, months=None, univ=150, workers=8, budget=4800, time_s=1620,
                cache=1.2e9, carry=True, ml=True, series_d=False, weight=20),
    "1h":  dict(bar_hours=1.0, months=None, univ=150, workers=8, budget=1600, time_s=1620,
                cache=1.0e9, carry=True, ml=True, series_d=True, weight=20),
    "15m": dict(bar_hours=0.25, months=int(os.environ.get("MH_WINDOW_MONTHS_15M", "36")), univ=60,
                workers=8, budget=1800, time_s=1620, cache=0.6e9, carry=False, ml=False,
                series_d=True, weight=0),
    "5m":  dict(bar_hours=1.0 / 12.0, months=int(os.environ.get("MH_WINDOW_MONTHS_5M", "24")),
                univ=50, workers=6, budget=700, time_s=1620, cache=0.4e9, carry=False,
                ml=False, series_d=True, weight=0),
}

# ---- execution-timing overlays (5m / 15m 의 새 역할) -----------------------
# 4h 북의 결정은 bar_end + 1h 에 체결된다(EXEC_MS).  그 1시간 안에서 더 나은 체결 시점이
# 있는지가 남은 질문이고, 그것은 GP 탐색이 아니라 오버레이 측정이다.  슬롯 weight 는
# 짧은 job(<=180s) 빈도일 뿐이다.
OVERLAYS = {
    "ovl15m": dict(lane="15m", weight=2, time_s=240),
    "ovl5m": dict(lane="5m", weight=2, time_s=240),
}

# ---- TERMS_V2 (2026-11-20 단일 동결) --------------------------------------
# 정보를 늘리는 유일한 경로(V2)를 한 번만 공개한다.  두 번 나누면 분기 경로가 두 번 생긴다.
#  * kline_60 보조 5피처: clv · ret_1h_resid · turn_hhi · prefund_drift · rsj
#  * 공식 체결 아카이브 7피처: tflow_imb · big_imb · ntr_shock · avg_size · vpin_5m · kyle_1d · absorb_1d
# 기본은 V1(동결 이전과 비트동일).  `MH_TERMS=V2` 는 동결 시각 이전에는 **거부**한다(fail closed):
# 사전 등록 전에 새 터미널을 쓰면 같은 예산 비교가 성립하지 않는다.
TERMS_VERSIONS = ("V1", "V2")
TERMS_VERSION = os.environ.get("MH_TERMS", "V1").upper()
if TERMS_VERSION not in TERMS_VERSIONS:
    raise SystemExit(f"MH_TERMS={TERMS_VERSION!r} is not one of {TERMS_VERSIONS}")
TERMS_V2_FREEZE_MS = 1795104000000        # 2026-11-20 00:00 UTC = 11-20 09:00 KST
if TERMS_VERSION == "V2" and int(time.time() * 1000) < TERMS_V2_FREEZE_MS:
    raise SystemExit(
        "TERMS_V2 is frozen until 2026-11-20 00:00 UTC (11-20 09:00 KST): "
        "the definition and its code hash have to be pre-registered first")
AUX_FIELDS = ("clv", "ret_1h", "turn_hhi", "prefund_drift", "rsj")   # kline_60 보조
FLOW_DIR = os.path.join(HIST_DIR, "flow_60")                            # 공식 체결 아카이브 집계
FLOW_FIELDS = ("f_ntr", "f_notional", "f_net", "f_bign", "f_bignet", "f_vpin", "f_kyle")
# 공개 지연(2026-11-17 실측). public.bybit.com 의 일별 체결 아카이브는 **다음 날 01:09~01:10 UTC**
# 에 올라온다(최악 25.4h: 11-15 파일 → 11-16 01:10 UTC). flowhist 는 11:25/19:25 KST
# (= 02:25/10:25 UTC)에 전일 파일을 받으므로, 한 1h 봉의 값은 **봉 종료 + 26h** 이후에만 알 수 있다.
# panel 은 flow 7필드를 이 지연만큼 밀어서 붙인다(레인 바 단위 올림: 1h 26봉 · 4h 7봉 = 28h · 1d 2봉 = 48h).
# 사전등록 값(정의·임계값)은 밀기 전 봉 기준 그대로이고, V2 해시에는 이 상수도 포함된다.
FLOW_PUBLIC_LAG_HOURS = 26.0
LANE = os.environ.get("MH_TF", "4h")
if LANE not in LANES:
    raise SystemExit(f"MH_TF={LANE!r} is not a lane; choose from {sorted(LANES)}")
_L = LANES[LANE]

BAR_HOURS = float(_L["bar_hours"])
BAR_MS = int(round(BAR_HOURS * 3_600_000))
# flow 필드 공개 지연을 레인 바 수로 올림한 것(1h 26 · 4h 7 · 1d 2).  panel._flow_arrays 가 쓴다.
FLOW_LAG_BARS = int(-(-FLOW_PUBLIC_LAG_HOURS // BAR_HOURS)) if BAR_HOURS >= 1.0 else 0
BARS_PER_DAY = int(round(24.0 / BAR_HOURS))
BARS_PER_YEAR = int(round(365.0 * 24.0 / BAR_HOURS))
# execution is one bar after the decision bar's close; for bar_hours >= 1 it is one hour
# (the 4 h lane books xpx at bar_end + 1 h and its archive is compared on that basis)
EXEC_MS = 3_600_000 if BAR_HOURS >= 1.0 else BAR_MS
WINDOW_MONTHS = _L["months"]
UNIVERSE_TOP = _L["univ"]
WORKERS = _L["workers"]
EVAL_BUDGET = _L["budget"]
TIME_BUDGET_S = _L["time_s"]
CACHE_BYTES = _L["cache"]
ALLOW_CARRY = _L["carry"]
ALLOW_ML = _L["ml"]
SERIES_DAILY = _L["series_d"]
LANE_WEIGHT = _L["weight"]
PANEL_CACHE = os.environ.get("MH_PANEL") or os.path.join(
    HIST_DIR, f"panel_{LANE}{'' if TERMS_VERSION == 'V1' else '_' + TERMS_VERSION.lower()}.npz")
# Column compression (design 12-3 option C, pre-registered): a lane whose grid x stored
# symbols would exceed its cell budget keeps only names whose point-in-time universe
# residency clears a threshold from RESIDENCY_LADDER; the finest rung that still fits
# the lane's budget is used.  The 4 h lane never compresses (bit identity).
CELL_BUDGET = {"1d": 4_000_000, "4h": 0, "1h": 12_000_000, "15m": 14_000_000, "5m": 18_000_000}[LANE]
# WP-E wave 2: a compressed lane whose ever-in-universe columns do not fit fails closed in
# panel.build (the error names the budget needed).  The owner raises it per run/unit with
# MH_CELL_BUDGET=<cells> (memory knob only: more columns, never fewer, never look-ahead).
if os.environ.get("MH_CELL_BUDGET"):
    CELL_BUDGET = max(int(CELL_BUDGET), int(os.environ["MH_CELL_BUDGET"])) if CELL_BUDGET else 0
RESIDENCY_LADDER = (0.05, 0.10, 0.15, 0.25)
COL_RESIDENCY = float(os.environ.get("MH_COL_RESIDENCY", "0"))     # 0 = adaptive ladder


def bars(hours):
    """Bar count of ``hours`` on this lane's grid (never below 1)."""
    return max(1, int(round(float(hours) / BAR_HOURS)))


def bars_days(days):
    return bars(float(days) * 24.0)


# ---- panel --------------------------------------------------------------
MIN_LISTED_DAYS = 30
LIQ_WINDOW_DAYS = 30

# ---- spot hedgeability (carry) -----------------------------------------
# A delta-neutral carry needs a Bybit USDT spot pair that really existed at that bar.
# ``spot_first_ms`` (histfetch) is the first weekly spot kline; the lag keeps the listing
# bar and the first illiquid days out of the book.
SPOT_HEDGE_LAG_DAYS = 7
PROMOTE_CARRY_SPOT_SHARE = 0.999       # invariant: a held carry bar must have a real hedge leg

# ---- validation ---------------------------------------------------------
HOLDOUT_DAYS = 120                     # minimum holdout length (days, converted per lane)
HOLD_BARS = max(30, int(round(HOLDOUT_DAYS * 24.0 / BAR_HOURS)))
# A6: the holdout start is a FIXED wall-clock instant, not "T - HOLD_BARS".  Otherwise
# every new panel bar pushes older holdout bars into the selection region and the
# holdout stops being out-of-sample.  2026-07-18 00:00 UTC.
HOLDOUT_START_MS = 1784332800000
# H2: sealed forward region the gate may never read (2026-11-16 00:00 UTC).  It is the only
# clean out-of-sample for the next month; the gate reads [holdout, H2) instead of [holdout, T).
# It is compared as a wall-clock instant (ms), never as a bar index: on a 5 m lane an index
# would land in a completely different week.
H2_START_MS = 1794787200000
N_FOLDS = 6
MIN_POS_FOLDS = 4
PROMOTE_DSR = 0.95
PROMOTE_NULL_P = 0.05
PROMOTE_MAX_BTC_CORR = 0.30
PROMOTE_MIN_HOLDOUT_SHARPE = 0.0
# sub-daily lanes (1 h and below): bar returns are not iid (volatility clustering / microstructure),
# so SR and DSR are computed on **daily** net returns.  The 4 h and 1 d lanes keep bar units
# (4 h = the archive's basis; 1 d bars already are days).
DAILY_SR = BAR_HOURS < 4.0
WARM = bars(1680)                      # 70 days of warm-up before scoring (420 on 4 h)
SERIES_TF = BARS_PER_DAY if DAILY_SR else 1
# ML retrain floor: 360 bars is the historical 4 h floor (60 days); other lanes scale it to
# 15 days so the ML_RETRAIN genes stay distinguishable
ML_RETRAIN_FLOOR = 360 if LANE == "4h" else bars(360)

# ---- evolution ----------------------------------------------------------
ISLANDS = ("free", "trend", "carry", "flow")
# WP-J J5 (2026-11-22, coordinator decision): search-space restriction for NEWLY generated /
# mutated / crossed GP trees (was MAX_DEPTH 6 / MAX_NODES 25).  Grounds: reports/
# selection_overfit_20261118.md - elites with 13+ nodes had holdout SR -0.02 against +0.88 / +1.16
# for 4-12 nodes.  That holdout had already been re-read, so this is a search-space reduction,
# not evidence.  Archived trees above the cap still load and evaluate; a child is clipped to the
# cap (genome._clip_tree), as before.
MAX_DEPTH = 4
MAX_NODES = 12
CANDIDATE_MULT = 4                     # generated = budget * mult, surrogate keeps the best
ELITES_PER_ISLAND = 40
MIGRATE_EVERY = 3
SHARE_RANDOM = 0.15
SHARE_MUTATE = 0.45
SHARE_CROSS = 0.35
SHARE_ML = 0.05 if ALLOW_ML else 0.0
NOVELTY_MAX_CORR = 0.90                # child return stream vs better elite
# minimum overlap of two streams, in the unit the streams are stored in: 4 h keeps its
# historical 1000 bars (167 days); sub-4h lanes store per-day streams, so 200 days there.
NOVELTY_MIN_OVERLAP = 1000 if LANE == "4h" else max(200, bars(4000) // SERIES_TF)
NOVELTY_MAX_SKIP = 0.02                # >2 % uncomparable pairs -> keep elite set unchanged
# promotion-gate queue: fair per-kind quota so one kind (carry) cannot starve another (gp)
# 3 per cycle x 48 slots/day = 144/day: the null p-value is not corrected for the number of
# gate attempts, so the attempt rate is capped instead of letting a 30-min timer multiply it.
GATE_LIMIT = 3
GATE_KINDS = tuple(k for k, ok in (("gp", True), ("carry", ALLOW_CARRY), ("ml", ALLOW_ML)) if ok)
# surrogate: fidelity=2 labels only, and never the newest generations (generation split)
SURROGATE_LAG_GENS = 2
PAPER_TOP_ELITES = 20                  # shadow forward-paper for best elites
# archive management (a 30-min runner writes ~150 k rows/day at 1.5 KB each)
F1_KEEP_DAYS = 7
F2_KEEP_DAYS = 7
CARRY_PLACEBO_R = 100                  # random-membership placebo books per carry gate
GATE_RULE = "v2_nall_var2+spot_hedge_v1"
# 툴/패널/TF 를 바꾼 세대 표식: 게이트·리포트가 같은 예산 비교를 구분할 수 있게 남긴다.
TERMS_TAG = TERMS_VERSION
# First generation evaluated under the spot-hedgeable carry accounting (2026-11-16 patch).
# The surrogate must not learn fitness labels from the old (illusion) carry accounting.
CARRY_ACCOUNTING_GEN = 16
# time-shift null (days -> bars).  On 4 h this is exactly integers(540, 3285) / >=300 bars.
SHIFT_LO = max(1, int(round(90.0 * 24.0 / BAR_HOURS)))
SHIFT_HI = max(SHIFT_LO + 1, int(round(547.5 * 24.0 / BAR_HOURS)))
SHIFT_MIN = 300 if LANE == "4h" else bars(1200)      # >= 50 days of overlap
SHIFT_MIN_SUCCESS = 50                 # fewer successful shifts -> fail closed (4h exempt)
NULL_FAIL_CLOSED = LANE != "4h"
# regime gate / vol target windows
GATE_Q_WINDOW = BARS_PER_YEAR
GATE_MIN_PERIODS = bars(2160)          # 90 days (540 on 4 h)
VOL_TARGET_WINDOW = bars(168)          # 7 days (42 on 4 h)
CARRY_APR_WINDOW = bars(168)           # 7 days of funding (42 on 4 h)

# ---- 2026-11-21 audit upgrade (WP-F).  Additive only: no existing constant changes value ----
# Holdout epochs (A3/A4/G1/G3).  An epoch = (selection end, holdout start, holdout end/seal),
# versioned in the shared store next to the lane DB (``db.shared_connect``).  Epoch 0 is the
# legacy epoch and is *defined by* HOLDOUT_START_MS / H2_START_MS above (read at call time),
# so behaviour is unchanged until the owner opens epoch 1 with ``python -m mh.db epoch-open``.
LEGACY_EPOCH_ID = 0
EPOCH_MIN_HOLDOUT_DAYS = 121           # == gate_v3.HO_DAYS: no epoch holdout may be shorter
# WP-J J3 (2026-11-22, coordinator decision): a NEW forward epoch's holdout lasts this many days
# (``python -m mh.db epoch-open --days N``, N >= EPOCH_MIN_HOLDOUT_DAYS).  The V3 holdout
# statistic is now computed from the ACTUAL holdout length of the active epoch
# (``ho_t = ho_sr * sqrt(days / 365)``, a correct t = SR * sqrt(years)); with the old fixed
# 121-day factor a 365-day holdout would have demanded an observed annual SR >= 1.74 instead of
# t >= 1.  HO_T_MIN stays 1.0.  The gate hash changes, so the mandatory null calibration
# (D3d) has to be re-run, and it covers the new statistic.  Legacy epoch 0 and every 121-day
# epoch give a bit-identical ho_t.
EPOCH_FORWARD_HOLDOUT_DAYS = 365
# Review round (coordinator decision, replaces "budget 1"): a non-legacy epoch has a FIXED read
# budget of B = 10 gate candidates in total (all lanes, all DBs).  Every budgeted read is
# corrected with the full Bonferroni factor B from the first read on.  Other values are rejected;
# changing B is a code change (and needs a new calibration: mhconfig is in the gate hash).
EPOCH_READ_BUDGET = 10
EPOCH_DEFAULT_READ_BUDGET = EPOCH_READ_BUDGET
EPOCH_MAX_READ_BUDGET = EPOCH_READ_BUDGET
# WP-J J4 (2026-11-22, coordinator decision): who may spend the B = 10 reads.  Without an
# allocation they were consumed first-come within about a day of maturity.  Per LANE (C.LANE;
# shared across every DB of that lane, e.g. mh and mh_v2 1h, and the v3ind DB which runs on lane
# 1h); a lane not in the table gets 0; the epoch total stays EPOCH_READ_BUDGET.  This never
# increases the number of reads.  Grounds: the 1h lane had the best gated holdout mean (+0.80)
# and the only positive fitness-vs-holdout correlation (+0.43); 1d +0.92 mean but a single
# lineage; 4h correlation -0.52.
EPOCH_READ_ALLOC = {"1h": 4, "4h": 3, "1d": 3}
assert sum(EPOCH_READ_ALLOC.values()) == EPOCH_READ_BUDGET, "read allocation must sum to the budget"
assert all(int(v) >= 0 for v in EPOCH_READ_ALLOC.values()), "negative read allocation"
# null resolution on budgeted epochs: 999 replicates (min p 0.001; x B=10 -> 0.01 <= 0.05)
NULL_REPS_BUDGETED = 999
NULL_REPS_LEGACY = 100                 # epoch 0 keeps the historical 100 shifts / placebo books
# G11 review: a key-specific error parks after GATE_MAX_ERRORS; an error text shared with other
# keys only delays parking to GATE_MAX_ERRORS * GATE_SYSTEMIC_DELAY (never 'never')
GATE_SYSTEMIC_DELAY = 3
# D3d review: the binding null for calibration is persistence-preserving; at least this many
# independent replicates (distinct far-apart circular shifts) must contribute
CALIBRATION_NULL_METHOD = "circ_shift_v1"
CALIBRATION_MIN_REPLICATES = 5
# minor 11: a forward selection end must be at or after the panel's last bar minus this
EPOCH_PANEL_TOL_MS = 2 * 86_400_000
# D2: a forward epoch's selection end may lie at most this far in the past (clock skew only):
# its holdout is data that does not exist yet
EPOCH_FORWARD_TOL_MS = 3_600_000
# D12 follow-up (v3ind lane only): the pre-holdout history is split.  The first
# V3IND_SCREEN_FRAC of the bars between the first scorable bar and the epoch's selection end is
# the terminal-screening window (v3ind/select.py); the GP selection folds start after it.  The
# split instant is resolved once per epoch and stored in the shared store
# (``lane_selection_start``), so it does not drift as the panel grows.  Lane identity: env
# ``MH_LANE_TAG`` (request to v3ind/lane.py), else the v3ind DB / panel file names lane.py sets.
V3IND_SCREEN_FRAC = 0.4
LANE_TAG = os.environ.get("MH_LANE_TAG", "").strip().lower() or (
    "v3ind" if ("v3_ind" in os.path.basename(DB_PATH) or "v3ind" in os.path.basename(PANEL_CACHE)) else "")
# D3d: no promotion without a null calibration of the whole search+gate path for the current
# (epoch, lane, panel version, gate code hash) whose one-sided 95 % false-pass bound is <= this
CALIBRATION_MAX_FP_UB = 0.05
SHARED_DB_NAME = "mh_shared.sqlite"    # epochs + read counters + trial union, one per db/ folder
# G9: the time-shift null fails closed on EVERY lane (the 4 h exemption ``NULL_FAIL_CLOSED`` above
# is kept for the legacy statistic, which is still computed; the gate takes the max of both).
NULL_FAIL_CLOSED_ALL = True
# G11: a candidate whose gate attempt raised this many times is parked (no gated_ts, visible)
GATE_MAX_ERRORS = 3
# G15: the BTC correlation bound is also applied on the holdout window (same bound)
PROMOTE_MAX_BTC_CORR_HO = PROMOTE_MAX_BTC_CORR
# G4: carry stress on the selection window (cost x2 and funding flipped on the first bar after
# each entry) must keep the selection SR above 0
CARRY_STRESS_COST_MULT = 2.0
# I16: TRUNCATE the WAL when it grows past this after a cycle (PASSIVE checkpoint otherwise)
WAL_TRUNCATE_BYTES = 256 * 1024 * 1024

# ---- constants other 2026-11-21 packages read with getattr(C, ...) (values = their defaults) ----
# WP-E backtest.py (F3/F5/F9): liquidity add-on, participation cap, delisting loss.  These only
# ever add cost / loss on top of PERP_COST_BPS_SIDE; none of them makes a trade cheaper.
LIQ_COST_FREE_RANK = 10                # ranks below pay the base cost only
LIQ_COST_SLOPE_BPS = 1.5               # bps per doubling of rank beyond the free rank
MH_BOOK_USD = 1_000_000.0              # assumed book notional for the participation cap
MAX_PARTICIPATION = 0.01               # of trailing 30-day daily turnover
DELIST_LOSS = 0.5                      # terminal loss share of a name that disappears
GONE_TOL_DAYS = 7.0                    # tail lag that is a late fetch, not a delisting
assert LIQ_COST_SLOPE_BPS >= 0 and DELIST_LOSS >= 0, "cost add-ons must not be negative"
# WP-G paper.py (H8/H9/H11): forward-paper refresh / gap guards
PAPER_LATE_HOURS = max(2.0 * BAR_HOURS, 6.0)
PAPER_GAP_GIVEUP_HOURS = 72.0
PAPER_MAX_REFRESH_FAIL_FRAC = 0.10
PAPER_MIN_PANEL_N = 50
PAPER_MIN_PANEL_N_FRAC = 0.70
PAPER_REFRESH_MAX_AGE_H = 12.0
# WP-E wave 2 backtest.py (D11): gross cap, minimum order, fill-floor order size / cache life.
# Leverage above 1x stays possible ONLY through backtest's explicit MH_ALLOW_LEVERAGE guard.
MH_MAX_GROSS = 1.0
MH_MIN_ORDER_USD = 100.0
MH_FILL_NOTIONAL_USD = 0.02 * MH_BOOK_USD
MH_FILL_TTL_H = 6.0
assert MH_MAX_GROSS <= 1.0, "gross above 1x only via the explicit MH_ALLOW_LEVERAGE guard"
# WP-E review: cross-sectional mask window (days) read by panel/feats via getattr
CS_MASK_DAYS = 30
# WP-D l2rec.py (E12): partial flush cadence of the L2 recorder (seconds)
L2_FLUSH_SEC = 300


def __getattr__(name):
    """PEP 562 lazy attribute.  ``SELECTION_START_MS`` (read by v3ind/select.py through getattr)
    is the stored v3ind GP-selection start of the active epoch (0 = not resolved yet: the screener
    then fails closed).  Read-only, never computed here."""
    if name == "SELECTION_START_MS":
        from mh import db as _db
        return int(_db.stored_lane_start_ms("v3ind"))
    raise AttributeError(name)
