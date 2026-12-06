"""Shared configuration for the V133 evolution platform (/opt/v133_evo)."""
import os

BASE = os.environ.get("EVO_BASE", "/opt/v133_evo")
DATA = os.path.join(BASE, "data")
TICKS = os.path.join(DATA, "ticks")
DB_PATH = os.path.join(BASE, "db", "arena.sqlite")
STATE = os.path.join(BASE, "state")
LOGS = os.path.join(BASE, "logs")
REPORTS = os.path.join(BASE, "reports")

CATEGORY = "linear"
REST_BASE = "https://api.bybit.com"
WS_PUBLIC = "wss://stream.bybit.com/v5/public/linear"

SNAPSHOT_SEC = 2.0            # one microstructure row per symbol every 2 s
FLUSH_SEC = 300.0             # parquet chunk size (5 min)
MAX_SYMBOLS = 50              # top liquid 24/7 crypto perps (was 20)
MIN_TURNOVER_24H = 10e6       # USDT; 50 crypto perps clear this as of 2026-11-14
UNIVERSE_REFRESH_SEC = 900    # re-rank universe every 15 min

# bybit /v5/market/instruments-info "symbolType" values that are NOT 24/7 crypto:
# tokenised equities / ETFs / commodities have exchange sessions, gaps and
# different overnight microstructure, so they are excluded from this universe.
EXCLUDE_SYMBOL_TYPES = {"stock", "ETF", "commodity"}

# Tokenised equities / metals / oil on Bybit perps: different session structure,
# excluded from the crypto microstructure universe. Kept as a belt-and-braces
# fallback on top of EXCLUDE_SYMBOL_TYPES (new tokenised names can land here
# before their symbolType is filed).
STOCK_LIKE = {
    "SOXLUSDT", "NVDAUSDT", "SNDKUSDT", "SPCXUSDT", "QQQUSDT", "XAUUSDT", "XAGUSDT",
    "CLUSDT", "TSLAUSDT", "AAPLUSDT", "METAUSDT", "MSFTUSDT", "GOOGLUSDT", "AMZNUSDT",
    "COINUSDT", "MSTRUSDT", "SPYUSDT", "HOODUSDT", "PLTRUSDT", "INTCUSDT", "AMDUSDT",
    "OPENUSDT", "GMEUSDT", "BABAUSDT", "NFLXUSDT", "ORCLUSDT", "CRCLUSDT", "AVGOUSDT",
    "TSMUSDT", "MUUSDT", "SMCIUSDT", "MRVLUSDT", "ARMUSDT", "BKKTUSDT", "SPXUSDT",
    "SOXSUSDT", "SOXXUSDT", "KORUUSDT", "EWYUSDT", "TQQQUSDT", "SQQQUSDT", "VXXUSDT",
    "UVXYUSDT", "ARKKUSDT", "IBITUSDT", "FBTCUSDT", "BITOUSDT", "XLEUSDT", "XLFUSDT",
    "USOUSDT", "GLDUSDT", "SLVUSDT", "TLTUSDT", "IWMUSDT", "DIAUSDT", "VOOUSDT",
    "VTIUSDT", "EWJUSDT", "FXIUSDT", "MSTXUSDT", "CONLUSDT", "NVDLUSDT", "TSLLUSDT",
    "GGLLUSDT", "AMZOUSDT", "PLTRUSDT", "CRWVUSDT", "SNOWUSDT", "UBERUSDT", "PYPLUSDT",
    # added 2026-11-14 when the universe expanded to 50
    "XAUTUSDT", "SKHYNIXUSDT", "SKHYUSDT", "SNXXUSDT", "CBRSUSDT", "AMDSTOCKUSDT",
    "DRAMUSDT", "NBISUSDT", "MUUUSDT",
}

# Always try to keep these liquid majors in the universe when they qualify.
PREFER = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "SUIUSDT"]

# --- Cost model (paper only, never real money) ---
FEE_BPS_SIDE = 5.5            # Bybit linear taker 0.055 %
FEE_BPS_ROUND_TRIP = 11.0
SLIP_BPS_FIXED = 1.0          # extra impact beyond crossing the spread
PAPER_NOTIONAL_USD = 100.0    # per simulated trade
# Pair (market-neutral) trade: both legs round-trip, so 2 x (11 fee + 1 slip) = 24 bps.
PAIR_FEE_BPS = 2 * FEE_BPS_ROUND_TRIP
PAIR_SLIP_BPS = 2 * SLIP_BPS_FIXED
PAIR_COST_BPS = PAIR_FEE_BPS + PAIR_SLIP_BPS
# Entry edge filter (2026-11-15): a pair entry needs an expected convergence of at
# least 1.5 x the round-trip cost (36 bps at 24 bps of cost).  Before it, entries
# fired on 1-20 bps spreads that z_exit closed at a 24 bps loss (70 trades, -24.47 bps
# average).  The multiple is a hard floor in PairRunner: genomes can ask for more
# edge, never less.
MIN_EDGE_COST_MULT = 1.5
MIN_EDGE_BPS = PAIR_COST_BPS * MIN_EDGE_COST_MULT      # 36.0 bps

# --- Simulator version (WP-A upgrade 2026-11-21) ---
# 2 = corrected arena fill model: entries fill FILL_DELAY_ROWS snapshots after
# the signal, slippage is charged on entry AND exit (the recorded slip_bps now
# equals what was charged), adverse funding is charged for settlements crossed
# during a hold, pair legs are priced at bid/ask.  Trades booked by the old
# simulator have sim_ver NULL/1 in the ledger (see ledger.py) and stay apart.
SIM_VERSION = 2
FILL_DELAY_ROWS = 1            # snapshots between the signal row and the fill row
FILL_MAX_WAIT_SEC = 10.0       # an entry not filled within this is cancelled (no trade)
# Funding: what a held position pays at each settlement it crosses is charged; what
# it receives is credited per FUNDING_CREDIT_MODE (wave-2 section below, D4).
# FUNDING_CREDIT_RECEIVED is the wave-1 switch, kept only as a legacy override:
# when set to True/False explicitly it wins over FUNDING_CREDIT_MODE.
FUNDING_CREDIT_RECEIVED = None
FUNDING_FALLBACK_HOURS = 8    # settlement grid (00/08/16 UTC) when the feed has no nextFundingTime

# --- Feed integrity (collector / arena) ---
BOOK_STALE_SEC = 10.0          # no order-book message for this long -> the symbol's row is not published
FEED_MAX_AGE_SEC = 10.0        # arena: a live batch older than this is not traded as current
POS_SNAPSHOT_SEC = 10.0        # arena: open positions persisted this often (and at shutdown)
RESTORE_MAX_AGE_SEC = 1800.0   # arena: older snapshots are booked as "restart" exits, not resumed
PENDING_TRADES_MAX = 200000    # arena: unbooked trades kept in memory before spilling to disk
LEDGER_INSERT_TIMEOUT_SEC = 3.0   # arena batch insert busy wait (was the 15 s connect default)
WAL_CHECKPOINT_SEC = 600.0     # arena: passive WAL checkpoint cadence
# Universe stability (collector / bybit.rank_universe)
UNIVERSE_HYSTERESIS_RANKS = 10 # an incumbent is only dropped once it ranks below MAX_SYMBOLS + this
MIN_UNIVERSE_SYMBOLS = 25      # a refresh resolving fewer symbols than this is refused
MIN_LISTING_DAYS = 7           # instruments listed more recently than this are skipped
# Bybit REST client
BYBIT_BAN_COOLDOWN_SEC = 600.0 # HTTP 403 (IP ban) -> no REST call for this long

# --- WP-B optional constants (strategies.py / v133_bridge.py / disc_bridge.py read
# them with getattr defaults; listed here so the values are visible in one place) ---
TP_MIN_COST_MULT = 1.5             # take-profit floor as a multiple of the round-trip cost
PAIR_CORR_RET_SEC = 30             # pair correlation on returns over this horizon (s)
V133_FEED_SKEW_MS = 0              # vt>=2 feed entries: tolerated clock skew (ms); 0 = never before its ts
# D5 (coordinator 2026-11-21): unversioned (vt 1) history lines become replayable only
# 30 s after their ts, so replay no longer gets the 20-30 s publish head start.
V133_HISTORY_PUBLISH_LAG_MS = 30000
DISC_CLIP_Z = 6.0                  # disc_rule: clip of normalised feature z-scores
# D7 point-in-time pair universe (pairs="auto", pair_ver 2) - strategies.AutoPairs
PAIR_AUTO_LOOKBACK_SEC = 14400     # trailing return-correlation window
PAIR_AUTO_MIN_WINDOW_SEC = 3600    # nothing is eligible before this much history
PAIR_AUTO_RESELECT_SEC = 3600      # re-selection cadence
PAIR_AUTO_MAX_PAIRS = 8
PAIR_AUTO_MIN_CORR = 0.3
# Replay: a pair leg without a quote this long is flattened ("stale").  Must equal
# arena.STALE_POS_SEC (arena.py refuses to import otherwise).
PAIR_STALE_SEC = 180

# --- WP-C constants (evolve.py / exittune.py / discover.py read them with getattr;
# defaults identical to the code's own fallbacks) ---
PROMOTE_FDR_Q = 0.05               # BH false-discovery level of candidate promotion
PROMOTE_FDR_MIN_TESTS = 20
PROMOTE_MIN_TSTAT = 2.0            # time-clustered t a promoted candidate needs
PROMOTE_MIN_SPAN_HOURS = 24.0
PROMOTE_MIN_CLUSTERS = 8
PROMOTE_CLUSTER_MIN_HOURS = 4.0      # coordinator 2026-11-22 (was WP-C's default 1.0)
PROMOTE_CLUSTER_HOLD_MULT = 2.0
ACTIVE_KEEP_MIN_TSTAT = 1.0        # unused since 2026-11-22 (demotion uses ACTIVE_DEMOTE_* below)
ACTIVE_DEMOTE_MIN_TRADES = 20
ACTIVE_DEMOTE_POST_TSTAT = 0.0     # demote when the post-promotion t falls to/below this...
ACTIVE_DEMOTE_STREAK = 2           # ...on this many consecutive evolution cycles
PROMOTE_HAC_LAG_HOURS = 12         # HAC (long-run variance) lag cap for the promotion t, hours
PROMOTE_HAC_LAG_FRAC = 1.0 / 6.0   # HAC lag as a fraction of the scored span (min of the two)
PROMOTE_MAX_WINDOW_HOURS = 336     # promotion statistics use at most the last 14 days of trades
EVOLVE_SWING_HOLDOUT_MULT = 8.0    # swing children: holdout >= this x the genome's hold
EVOLVE_HOLDOUT_MAX_FRAC = 0.75     # ...but never more than this share of the replay window
EB_MIN_TRADES = 5                  # empirical-Bayes shrinkage inputs
EB_MIN_STRATEGIES = 20
SHRINK_K_MIN = 30.0
SHRINK_K_MAX = 1000.0                # coordinator 2026-11-22 (was WP-C's default 5000)
SHRINK_K_FALLBACK = 300.0
SHRINK_PRIOR_MAX_BPS = -11.0
CHAMPION_FDR_Q = 0.05
CHAMPION_FDR_MIN_TESTS = 20
EVOLVE_HOLDOUT_FRAC = 1.0 / 3.0    # newest third of the replay window judges children
EVOLVE_HOLDOUT_MIN_HOURS = 2.0
EVOLVE_HOLDOUT_EMBARGO_MIN = 0.0
META_MAX_FOLDS = 24
META_MAX_TRAIN_ROWS = 300000
EXIT_TUNE_TRAIN_FRAC = 0.6
EXIT_TUNE_MIN_VAL_TRADES = 5
EXIT_TUNE_EXCLUDE_RECENT_HOURS = 5.0   # = EVOLVE_HOURS x EVOLVE_HOLDOUT_FRAC + 1 h
DISCOVER_SPLIT_FRACS = (0.5, 0.75)     # train / validation / test = 50 / 25 / 25 %
DISCOVER_TEST_FDR_Q = 0.05
DISCOVER_TEST_FDR_MIN_TESTS = 10

# --- sim v2 wave 2 (D4 / D8 / D9) ---
# D4: funding a position RECEIVES is credited only when the settlement time came from
# the feed (ticker nextFundingTime); on the 00/08/16 fallback grid it is only charged.
# Values: "feed" (default, D4), False (never credit), True (always credit).
FUNDING_CREDIT_MODE = "feed"
# D8: the arena publishes the symbols it holds; the collector keeps quoting a held
# symbol that left the top-N until it is flat, bounded by these limits (after which
# the arena's 180 s stale-close applies as before).
HELD_SYMBOLS_FILE_MAX_AGE_SEC = 120.0  # a held-symbols file older than this is ignored
KEEP_HELD_MAX_SYMBOLS = 20             # at most this many off-universe symbols kept alive
KEEP_HELD_MAX_SEC = 13 * 3600.0        # ...each for at most this long after leaving (12 h swing + 1 h)
# D9: slippage per fill = max(SLIP_BPS_FIXED, cost-table floor) + impact.
# impact = SLIP_IMPACT_BPS_PER_DEPTH x (paper notional / same-side top-of-book USD),
# capped at SLIP_IMPACT_MAX_BPS.  Never below SLIP_BPS_FIXED.
SLIP_IMPACT_BPS_PER_DEPTH = 10.0
SLIP_IMPACT_MAX_BPS = 50.0
# Optional per-symbol one-way cost table from the mh L2 fill model (incl. the taker fee
# and the half spread): {"by_symbol": {SYM: bps}, "default_bps": bps}.  The arena
# turns it into a slip floor = cost - FEE_BPS_SIDE - half spread of the fill row.
SLIP_COST_TABLE_PATH = os.path.join(STATE, "fill_cost_table.json")

# --- Order-flow feature thresholds (features.py) ---
WHALE_MIN_USD = 50_000.0      # single taker fill at/above this is a whale print
VPIN_BUCKET_MIN_USD = 20_000.0

# --- Arena / evolution limits ---
# 축 3 (2026-11-15): the tick is now vectorised (vecsig.py), so the pool ceiling is
# no longer set by the interpreted hot loop.  Measured on this box with the live
# pool cycled to each size (bench_evo_live_pool.py, 120 ticks, 50 symbols):
#     2,416 -> avg  49 ms, p95  67 ms     5,000 -> avg  82, p95 122
#    10,000 -> avg 168, p95 265         15,000 -> avg 230, p95 375
#    20,000 -> avg 211, p95 381         25,000 -> avg 449, p95 659
#    30,000 -> avg 579, p95 850         40,000 -> avg 777, p95 1,140
# The 2 s budget and the p95 <= 1,200 ms line only run out past 40,000, but
# evolve.py saturates all 8 cores for ~17 min every 2 h, so the ceiling keeps a
# 3x margin under that load: 20,000 (p95 381 ms, RSS ~390 MB) is the measured
# safe line, 3.3x the pool the old scalar loop could carry.
MAX_LIVE_STRATEGIES = 20000
MAX_OPEN_PER_STRATEGY = 2      # concurrent paper positions per strategy
MAX_TRADES_PER_STRATEGY_DAY = 250   # rolling 24 h budget per strategy (see arena)
MIN_TRADES_FOR_RANK = 30
RETIRE_EXPECTANCY_BPS = -1.0
RETIRE_MAX_TSTAT = -2.0       # retire only statistically-negative 72 h performance
MIN_ACTIVE_STRATEGIES = 40     # never retire below this many active strategies
MAX_RETIRE_PER_CYCLE = 900     # 20,000 풀에서도 회당 자식 1,500개가 들어올 자리를 만든다
MAX_CHILDREN_PER_CYCLE = 1500  # 사이클당 자식 생성 수 (500 -> 1,500: 풀 20,000 채우기)
# A 1,500-child cycle replays ~45 min on 8 workers (measured 1.8 s/child), well
# inside the 2 h slot; RAM is set by the history, not the child count.
# Share of each cycle's children built by 2-parent crossover.  The 35 % is taken
# from the *exploration* allotment (see CHILD_ELITE_SHARE), so crossover keeps
# recombining lineages while the elite allotment exploits the proven ones.
CROSSOVER_SHARE = 0.35

# --- 성적 비례 집중 번식 (2026-11-15) -------------------------------------
# A cycle's children are no longer spread evenly over the parents: 65-70 % of the
# budget goes to elite parents (72 h expectancy > 0, or the top 25 % by
# expectancy), weighted by their own expectancy, and the remaining 30-35 % is
# exploration/diversity (every other family, including the new axes).
CHILD_ELITE_SHARE = 0.675      # 500 children -> ~338 elite / ~162 explore
ELITE_TOP_FRACTION = 0.25      # "상위 25 %" = elite even without a positive edge
# Local grid burst around each elite parent: the key parameters are walked in
# tight steps (±4/8/14 %) instead of one random mutation.
ELITE_BURST_PER_PARENT = 24    # 엘리트 전략당 국소 격자 후보 수 (수십 개)

# --- 보유 기간 정책: 단타 축소 / 스윙·중기 보유 대폭 확대 (2026-11-15) --------
# 실측 (2026-11-15 08:16, 직전 72 h): hold < 30 m 77,480 건 평균 -11.40 bps,
# 30 m-2 h 3,078 건 +71.10 bps, 2 h-12 h 1,073 건 +126.29 bps.  같은 V133 피드라도
# 보유 기간이 수수료 11 bps 를 넘느냐가 손익을 갈랐다 (v133_swing +22.9 vs
# v133_ext_src -11.0).  그래서 자식 예산·퇴출 순서·시드를 보유 기간으로 나눈다.
SCALP_HOLD_SEC = 1800          # hold < 30 min = 초단타
SWING_HOLD_MAX_SEC = 43200     # 12 h
SWING_CHILD_FLOOR = 0.80       # 자식 예산 중 스윙·중기 보유 몫 하한
SCALP_CHILD_CAP = 0.12         # 단타 계열 자식 예산 상한 (11 bps 비용 대비 기대폭이 좁다)
SCALP_RETIRE_MIN_TRADES = 30   # 단타 퇴출 판정에 필요한 거래 수 (72 h)
SCALP_RETIRE_EXPECTANCY_BPS = -1.0   # 이 값 미만 + t <= RETIRE_MAX_TSTAT 이면 정리 대상
# 보유 기간으로 정의되는 패밀리 (게놈의 hold 값과 무관하게 스윙) 및 단타 패밀리.
SWING_FAMILIES = ("v133_swing", "v133_swing_mtf", "swing_atr",
                  "swing_mtf", "swing_flow", "swing_break",
                  # 축 1: the offline alpha rules hold 15 min-4 h, so their exit
                  # grid must reach 12 h like the other swing families
                  "disc_rule")
SCALP_FAMILIES = ("momo_1m", "oi_thrust", "imb_momo", "tight_spread", "btc_lead",
                  "range_break", "squeeze_break", "revert_z")
# 피드·하이브리드 계열은 게놈의 hold 로 스윙/단타가 갈린다 (같은 신호, 다른 보유).
HORIZON_AGNOSTIC_FAMILIES = ("v133_ext", "v133_ext_src", "v133_hybrid")
# 피드·하이브리드 게놈이 스윙 보유일 때 mutation 이 쓸 타이밍 격자 (30 m~12 h).
SWING_TIMING_GRID = {"hold": (1800, 43200), "tp": (40, 3000), "sl": (40, 3000),
                     "cool": (60, 3600), "trail_give": (10, 300)}
# 이번 배포에서 편입하는 스윙 시드 수 (seed_swing_strategies.py).
SWING_SEED_TARGET = 40

# --- 아레나 범위 (2026-11-22): 단타 계열 개발 종료, 스윙 + pair_arb 만 재측정 -------
# "all"        = 이전 동작 그대로 (모든 시드 / 자식 예산 / 승격).
# "swing_pair" = 시드·reseed 는 스윙 패밀리 + pair_arb (피드 계열은 hold >= 1800 s 게놈만),
#                evolve 는 범위 밖 패밀리에 자식 예산 0 (유효 SCALP_CHILD_CAP = 0) 이고
#                범위 밖 전략은 승격하지 않는다.  퇴출·강등은 그대로 자동 (위험 감소 방향).
# 이미 DB 에 있는 전략은 건드리지 않는다.  환경변수 ARENA_SCOPE 로 덮어쓴다.
# 비용·TP/SL 한도·승격 문턱·버전 마커는 이 스위치와 무관하다.
ARENA_SCOPE = os.environ.get("ARENA_SCOPE", "swing_pair").strip().lower()
# An unknown value must not silently restore the full behaviour (review minor 1): only the exact word "all" lifts the
# restriction; anything else ("swing-pair", "", a typo) is treated as "swing_pair".
if ARENA_SCOPE != "all":
    ARENA_SCOPE = "swing_pair"
ARENA_SCOPE_PAIR_FAMILIES = ("pair_arb",)


def arena_scope_active():
    """True when the swing/pair-only scope restricts seeding, breeding and promotion."""
    return str(ARENA_SCOPE).strip().lower() != "all"


def arena_family_in_scope(family, params=None):
    """Is a genome inside the arena scope?  Always True under ARENA_SCOPE="all".

    swing_pair: SWING_FAMILIES + pair_arb; HORIZON_AGNOSTIC_FAMILIES only when the
    genome's hold >= SCALP_HOLD_SEC (1800 s); everything else is out of scope.
    """
    if not arena_scope_active():
        return True
    fam = family or ""
    if fam in SWING_FAMILIES or fam in ARENA_SCOPE_PAIR_FAMILIES:
        return True
    if fam in HORIZON_AGNOSTIC_FAMILIES:
        try:
            return float((params or {}).get("hold") or 0.0) >= SCALP_HOLD_SEC
        except (TypeError, ValueError):
            return False
    return False
# Fresh candidates are protected from performance retirement (t <= -2) until they
# are this old AND have this many trades: a 2-hour cycle must not kill a new
# candidate on small-sample noise. The 30 h zero-signal cull still applies.
CANDIDATE_PROTECT_HOURS = 24
CANDIDATE_PROTECT_MIN_TRADES = 20
CANDIDATE_MAX_IDLE_HOURS = 30  # no-signal candidates older than this are retired
CANDIDATE_MIN_AGE_EVICT_H = 6  # weakest candidates are evicted after this age (also bounded by the protection rule)
CANDIDATE_MIN_TRADES_PROMOTE = 20
CHILD_MIN_TRADES = 10          # replay trades required before a child is admitted
# Replay floor measured 2026-11-14: with 30 mutations over 12 h of 50-symbol history
# the best child replayed -6.8 bps net and the -5.0 floor admitted 0 of 30, so the
# pool could never grow toward 300. -10.0 keeps the filter (incumbent live pool is
# around -20 bps) while letting ~5-15 children per cycle through to a live paper trial.
CHILD_MIN_EXPECTANCY_BPS = -10.0  # replay net expectancy floor (fees deducted); best children fill the pool
CHILD_ADMIT_MAX_PER_CYCLE = 900   # hard cap on children admitted per cycle (2 h)
                                  # 300 -> 900: a 20,000 pool needs real churn
EVOLVE_HOURS = 12              # feature history replayed for children (memory bound)
CHAMPION_MIN_TRADES = 40
CHAMPION_MIN_DAYS = 3
CHAMPION_MIN_TSTAT = 2.0
META_MIN_TRAIN_ROWS = 150
META_PROB_THRESHOLD = 0.55

# --- V133 indicator feed (state/v133_signals.json, written by v133_feeder.py) ---
# The 19 indicators of V133 d159026 ind_local.  A ``v133_ext_src`` strategy names
# a subset in its ``sources`` parameter; ``mode`` decides how the subset votes
# combine (sum = net, all = strict AND, quorum = N-of-M agreement).
V133_SOURCES = (
    "prism", "pandora", "ult_beam", "ult_cluster", "ult_ltzone", "liner",
    "bb_multi", "ult_cloud", "key_levels", "echo", "ob_walls",
    "liq", "bubble", "vp", "delta", "cvd",
    "atropos", "panterra", "alt_hexagon",
)
# Sources that carry a slow "context" weight in the feeder (used for seeding:
# a context source alone is a weak trigger, so combos pair it with a trigger).
V133_CONTEXT_SOURCES = ("echo", "ult_cloud", "key_levels", "ult_ltzone")
# Direction-only sources for the V133 x microstructure hybrid: the slow structural
# votes that decide which way a hybrid may trade at all.
V133_DIR_SOURCES = ("ult_cloud", "prism", "key_levels", "ult_ltzone", "ult_beam", "echo")
# Microstructure entry families a hybrid may combine the V133 direction gate with.
HYBRID_ENTRY_FAMILIES = ("revert_z", "liq_fade", "imb_momo", "cvd_absorb",
                         "squeeze_break", "tight_spread", "range_break", "momo_1m")
# Minimum history span before evolve.py trusts the V133 feed replay.  Below it the
# replay still runs on the covered window, but the run is flagged short_history.
V133_REPLAY_MIN_HOURS = 6.0

# Optional strategy-family plugins loaded by strategies.load_plugins().
# A plugin module registers families via strategies.register_signal().
PLUGIN_MODULES = ("v133_bridge", "disc_bridge")

# --- 축 1: offline alpha discovery (discover.py + v133-evo-discover.timer) ------
# Runs on the spare cores between evolution cycles, replays the accumulated 2 s
# tick history (plus the V133 19-source history) and injects only rules that keep
# a market-beta-free forward edge above the 11 bps round-trip fee out of sample.
# 2026-11-21 (coordinator): 14 h -> 21 h.  Under the 50/25/25 split the 4 h horizon's
# validation labels need 25 % of the window > horizon + embargo (14,400 + 3,600 s),
# i.e. a window > 20 h (the exit replay stops one 4 h hold + embargo before the
# validation end, the test slice needs > 16 h).  21 h leaves 15 min of 4 h
# validation entries and 1.25 h of test rows; memory ~0.75 GB (was ~0.5 GB).
DISCOVER_HOURS = 21.0           # history window searched
DISCOVER_HORIZONS_SEC = (900, 1800, 3600, 7200, 14400)   # 15 m - 4 h
DISCOVER_TRAIN_FRAC = 0.70      # UNUSED since WP-C (DISCOVER_SPLIT_FRACS); kept for old readers
DISCOVER_EMBARGO_SEC = 3600     # 1 h gap between train and OOS (no overlap)
DISCOVER_MIN_OOS_ALPHA_BPS = 11.0   # >= the round-trip fee: pure alpha must clear it
DISCOVER_MIN_TSTAT = 2.0        # OOS t-stat of the rule's alpha
DISCOVER_MIN_TRADES = 30        # OOS trades a rule must produce
DISCOVER_MIN_SYMBOLS = 8        # ...on at least this many symbols (breadth, not one spike)
DISCOVER_MIN_NET_BPS = 11.0     # exact-simulation net expectancy floor (fees included)
DISCOVER_TOP_UNIVARIATE = 14    # features kept for the 2/3-feature combinations
DISCOVER_MAX_RULES = 12         # rules injected into the arena per run
DISCOVER_TAIL_QS = (0.90, 0.95, 0.975)   # score quantiles that define an entry
DISCOVER_MAX_SYMBOLS = 50
DISCOVER_CACHE_ROOT = os.path.join(DATA, "discover")
DISCOVER_WORKERS = 6            # leaves 2 cores for the arena/collector
DISCOVER_MIN_FEED_HOURS = 2.0   # V133 vote features need this much feed history

# --- 축 2: regime x direction scoring + offline exit (TP/SL) tuning ------------
# A crash week makes every short genome look good and the pool drifts to one
# regime/direction.  Fitness is therefore scored per (regime, side) bucket and
# the breeding budget keeps a floor for each bucket that has a proven parent.
REGIME_TREND_BPS = 25.0     # |1 h trend| (bps) that separates trend from range
REGIME_VOL_X = 1.30         # vol_ratio that separates high from low volatility
REGIME_BUCKETS = ("trend_up", "trend_down", "range_hi", "range_lo")
REGIME_MIN_TRADES = 8       # trades a bucket needs before it is scored
REGIME_BUCKET_CHILD_FLOOR = 0.06   # min share of children per direction bucket
SL_SHARE_PENALTY = 12.0     # fitness penalty per 1.0 of excess stop-loss share
SL_SHARE_TARGET = 0.35      # stop-outs / all exits at or below this is healthy
EXIT_TUNE_ENABLED = True
EXIT_TUNE_GRID = {
    "tp_mult": (0.8, 1.0, 1.25, 1.6),
    "sl_ratio": (0.5, 0.65, 0.8, 1.0),   # sl as a fraction of tp
    "trail": (0, 1),
    "trail_frac": (0.25, 0.45),
    "hold_mult": (0.5, 1.0, 2.0),
}
EXIT_TUNE_MIN_NET_BPS = 5.0    # a tuned exit must beat this net expectancy on replay
EXIT_TUNE_MAX_SL_SHARE = 0.45  # reject a config whose stop-outs dominate like this
EXIT_TUNE_SAMPLE = 16          # parents the offline tune fits its policy on

# --- Pair arbitrage candidate pairs (축 3) ---
# Liquid, economically-linked Bybit perps from the 50-symbol universe.  A pair is
# only traded while both legs are in the live universe (``resolve_pairs`` filters),
# so e.g. ARBUSDT-OPUSDT stays dormant until OPUSDT re-enters the top 50.
PAIR_CANDIDATES = (
    "BTCUSDT-ETHUSDT", "ETHUSDT-SOLUSDT", "BTCUSDT-SOLUSDT", "ETHUSDT-BNBUSDT",
    "SOLUSDT-AVAXUSDT", "SOLUSDT-SUIUSDT", "NEARUSDT-TIAUSDT", "ADAUSDT-SUIUSDT",
    "DOGEUSDT-1000PEPEUSDT", "TRUMPUSDT-FARTCOINUSDT", "USELESSUSDT-FARTCOINUSDT",
    "XRPUSDT-XLMUSDT", "LTCUSDT-BCHUSDT", "XMRUSDT-ZECUSDT",
    "AAVEUSDT-UNIUSDT", "ONDOUSDT-ENAUSDT", "ARBUSDT-OPUSDT", "ARBUSDT-ZROUSDT",
    "LINKUSDT-AVAXUSDT", "INJUSDT-TIAUSDT", "HBARUSDT-XLMUSDT", "LTCUSDT-DOGEUSDT",
)


def ensure_dirs():
    for d in (DATA, TICKS, STATE, LOGS, REPORTS, os.path.join(BASE, "db")):
        os.makedirs(d, exist_ok=True)
