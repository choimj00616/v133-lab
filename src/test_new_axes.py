#!/usr/bin/env python3
"""단위테스트 — 신규 5대 전략·로직 축 (2026-11-14).

EVO_BASE / V133_SIGNAL_FEED 를 임시 디렉터리로 잡고 실행한다:
    EVO_BASE=/tmp/evo_axes_test python3 scripts/test_new_axes.py

축 1 하이브리드 / 축 2 sequence·veto / 축 3 페어 / 축 4 고래·VPIN·벽 /
축 5 스윙(ATR 동적 손익절)·펀딩 정산 + 변이/교배/아레나 실체결 경로를 검증한다.
"""
import json
import math
import os
import random
import sqlite3
import sys
import tempfile
import time

BASE = os.environ.get("EVO_BASE") or tempfile.mkdtemp(prefix="evo_axes_")
os.environ["EVO_BASE"] = BASE
STATE = os.path.join(BASE, "state")
os.makedirs(STATE, exist_ok=True)
FEED = os.path.join(STATE, "v133_signals.json")
os.environ["V133_SIGNAL_FEED"] = FEED
os.environ["V133_SIGNAL_HISTORY"] = os.path.join(STATE, "v133_signal_history.jsonl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evo_src"))

FAILS = []
N = [0]


def check(name, cond, detail=""):
    N[0] += 1
    if cond:
        print("  ok   %s %s" % (name, detail))
    else:
        print("  FAIL %s %s" % (name, detail))
        FAILS.append(name)


import config  # noqa: E402
import features  # noqa: E402
import strategies  # noqa: E402
import v133_bridge  # noqa: E402

T0 = 1794700000000


def row(sym="TESTUSDT", ts=T0, **kw):
    r = {"ts": float(ts), "symbol": sym, "bid1": 100.0, "ask1": 100.01, "mid": 100.005,
         "spread_bps": 1.0, "depth_usd_25": 500000.0, "imb_l1": 0.0, "imb_l5": 0.0,
         "imb_l25": 0.0, "ret_5s": 0.0, "ret_15s": 0.0, "ret_30s": 0.0, "ret_60s": 0.0,
         "ret_180s": 0.0, "ret_300s": 0.0, "vol_60s": 5.0, "vol_300s": 6.0, "vol_ratio": 1.0,
         "range_60s_bps": 20.0, "pos_range_60s": 0.5, "delta_60s": 0.0, "buy_ratio_60s": 0.5,
         "trades_60s": 100.0, "oi_d60": 0.0, "oi_d300": 0.0, "funding_bps": 0.0,
         "liq_long_60s": 0.0, "liq_short_60s": 0.0, "btc_ret_30s": 0.0, "btc_ret_60s": 0.0,
         "rel_ret_60s": 0.0, "hour": 12.0, "dow": 3.0, "regime": "normal",
         "whale_buy_60s": 0.0, "whale_sell_60s": 0.0, "whale_net_60s": 0.0,
         "whale_cnt_60s": 0.0, "whale_burst": 0.0, "vpin_60s": 0.0, "vpin_300s": 0.0,
         "vpin_trend": 0.0, "wall_bid_usd": 0.0, "wall_ask_usd": 0.0, "wall_imb": 0.0,
         "wall_imb_d60": 0.0, "depth_surge": 1.0, "atr_60s": 10.0, "atr_300s": 25.0}
    r.update(kw)
    return r


def section(t):
    print("\n== %s" % t)


# ---------------------------------------------------------------- axis 4 features
section("축 4 피처 (features.py: 고래/VPIN/벽/ATR)")
st = features.SymbolState("TESTUSDT")
st.on_orderbook({"type": "snapshot",
                 "b": [["100.0", "50"], ["99.9", "3"], ["99.8", "2"]],
                 "a": [["100.1", "2"], ["100.2", "2"], ["100.3", "1"]]}, "snapshot")
st.on_ticker({"lastPrice": "100.0", "markPrice": "100.0", "fundingRate": "0.0001",
              "openInterest": "1000"})
t = T0
for i in range(40):
    t += 2000
    st.on_trade({"p": "100.0", "v": "700", "S": "Buy" if i % 2 == 0 else "Sell", "T": t})
    st.on_trade({"p": "100.0", "v": "1200", "S": "Buy", "T": t})     # 120k USD whale print
r = st.build_row(t)
check("whale fields", r["whale_cnt_60s"] >= 40 and r["whale_buy_60s"] > 0,
      "cnt=%s buy=%.0f" % (r["whale_cnt_60s"], r["whale_buy_60s"]))
check("whale net/burst", 0.0 < r["whale_net_60s"] <= 1.0 and r["whale_burst"] > 0,
      "net=%.2f burst=%.2f" % (r["whale_net_60s"], r["whale_burst"]))
check("vpin range", 0.0 <= r["vpin_60s"] <= 1.0 and 0.0 <= r["vpin_300s"] <= 1.0,
      "v60=%.3f v300=%.3f" % (r["vpin_60s"], r["vpin_300s"]))
check("wall imbalance", -1.0 <= r["wall_imb"] <= 1.0 and r["wall_bid_usd"] > r["wall_ask_usd"],
      "imb=%.3f bid=%.0f ask=%.0f" % (r["wall_imb"], r["wall_bid_usd"], r["wall_ask_usd"]))
check("depth surge", r["depth_surge"] > 0, "surge=%.2f" % r["depth_surge"])
st.mb.clear()
for i in range(80):
    px = 100.0 + 0.30 * ((i % 7) - 3)
    st.mb.append([i, px + 0.25, px - 0.25, px])
st.cur_min = 0
atr5 = st._atr_bps(14, 5)
atr1 = st._atr_bps(14, 1)
check("ATR bps", atr1 > 0 and atr5 > 0, "atr1m=%.1f atr5m=%.1f" % (atr1, atr5))

# ---------------------------------------------------------------- axis 4 signals
section("축 4 신호 (whale_burst / vpin_tox / wall_pressure)")
p = {"burst_min": 2.0, "w_net_min": 0.3, "r_min": 5.0, "max_spread": 12.0}
check("whale long", strategies.sig_whale_burst(row(whale_burst=3.0, whale_net_60s=0.6,
                                                   whale_cnt_60s=4, ret_30s=8.0), p) == 1)
check("whale gate blocks", strategies.sig_whale_burst(row(whale_burst=3.0, whale_net_60s=0.6,
                                                         whale_cnt_60s=4, ret_30s=1.0), p) == 0)
p = {"vpin_min": 0.25, "vpin_ratio": 1.1, "delta_min": 0.15, "r_min": 5.0, "max_spread": 12.0}
check("vpin follow", strategies.sig_vpin_tox(row(vpin_60s=0.5, vpin_300s=0.3, delta_60s=0.3,
                                                 ret_30s=6.0), p) == 1)
p2 = dict(p, fade=1)
check("vpin fade", strategies.sig_vpin_tox(row(vpin_60s=0.5, vpin_300s=0.3, delta_60s=0.3,
                                               ret_60s=20.0), p2) == -1)
p = {"wall_thr": 0.4, "surge_min": 1.2, "r_abs_max": 15.0, "wall_flip": 0.25, "r_min": 4.0,
     "max_spread": 12.0, "mode": "absorb"}
check("wall absorb long", strategies.sig_wall_pressure(row(wall_imb=0.6, depth_surge=1.5,
                                                           ret_30s=0.0), p) == 1)
check("wall absorb short", strategies.sig_wall_pressure(row(wall_imb=-0.6, depth_surge=1.5,
                                                            ret_30s=0.0), p) == -1)
p3 = dict(p, mode="pull")
check("wall pull", strategies.sig_wall_pressure(row(wall_imb_d60=-0.4, ret_30s=8.0), p3) == 1)

# ---------------------------------------------------------------- axis 5
section("축 5 신호 (funding_settle / swing_atr) + ATR 동적 손익절")
p = {"fund_thr": 1.5, "pre_min": 30.0, "post_min": 10.0, "r_min": 6.0, "max_spread": 12.0}
# 2026-11-14T23:45:00Z -> next settlement 00:00 UTC = 15 min away
pre_ts = 1794786300000
check("funding pre-settle fade", strategies.sig_funding_settle(
    row(ts=pre_ts, funding_bps=4.0), p) == -1, "long crowd -> short")
check("funding out of window", strategies.sig_funding_settle(
    row(ts=pre_ts - 3600 * 1000, funding_bps=4.0), p) == 0)
p = {"r_min": 20.0, "oi_min": 0.0, "vol_max": 2.0, "atr_min": 3.0, "max_spread": 15.0,
     "trend_min": 0.25, "dip_min": 5.0}
# 2026-11-15: swing_atr 는 5 분 모멘을 쫓지 않는다. 1 시간 추세(ATR 배수)가
# 같은 방향일 때 5 분 되돌림에서만 진입한다.
check("swing long", strategies.sig_swing_atr(
    row(ret_3600s=60.0, atr_3600s=20.0, ret_300s=-6.0, delta_60s=0.2, oi_d300=0.5), p) == 1,
    "1h uptrend + 5m pullback")
check("swing no trend", strategies.sig_swing_atr(row(ret_300s=1.0, delta_60s=0.2), p) == 0)
check("swing no chase", strategies.sig_swing_atr(
    row(ret_3600s=0.0, atr_3600s=20.0, ret_300s=30.0, delta_60s=0.2, oi_d300=0.5), p) == 0,
    "5m thrust without a 1h trend is not an entry any more")
check("swing pullback short", strategies.sig_swing_atr(
    row(ret_3600s=-60.0, atr_3600s=20.0, ret_300s=30.0, delta_60s=0.2, oi_d300=0.5), p) == -1,
    "1h downtrend + 5m bounce")
check("swing no chase short", strategies.sig_swing_atr(
    row(ret_3600s=-60.0, atr_3600s=20.0, ret_300s=-30.0, delta_60s=-0.2, oi_d300=0.5), p) == 0)
lv_short = strategies.exit_levels("swing_atr", {"hold": 3600, "tp_atr": 2.0, "sl_atr": 1.0,
                                                "atr_src": "atr_300s"}, row(atr_300s=20.0))
lv_long = strategies.exit_levels("swing_atr", {"hold": 43200, "tp_atr": 2.0, "sl_atr": 1.0,
                                               "atr_src": "atr_300s"}, row(atr_300s=20.0))
check("ATR tp/sl", lv_short and lv_long and lv_long[0] > lv_short[0] and lv_short[1] < lv_short[0],
      "1h=%s 12h=%s" % (lv_short, lv_long))
check("ATR fallback on old rows", strategies.exit_levels(
    "swing_atr", {"hold": 3600, "tp_atr": 2.0, "sl_atr": 1.0}, row(atr_300s=0.0, vol_300s=6.0))[0] > 0)

# ---------------------------------------------------------------- axis 2
section("축 2 sequence / veto 해석 (v133_bridge.resolve)")
entry = {"ts": T0, "side": 1, "conf": 0.5, "ttl_sec": 300,
         "votes": {"liq": 0.5, "delta": 0.4, "cvd": 0.3, "key_levels": 0.2},
         "ages": {"liq": 30.0, "delta": 5.0, "cvd": 4.0, "key_levels": 60.0}}
seq = {"mode": "sequence", "sources": "delta,cvd", "seq_first": "liq",
       "seq_confirm": "delta,cvd", "seq_window_sec": 120}
side, conf = v133_bridge.resolve(entry, seq)
check("sequence hit", side == 1 and conf > 0, "side=%s conf=%.3f" % (side, conf))
old = {"ts": T0, "side": 1, "conf": 0.5, "ttl_sec": 300,
       "votes": {"liq": 0.5, "delta": 0.4, "cvd": 0.3}, "ages": {"liq": 600.0, "delta": 5.0, "cvd": 4.0}}
check("sequence window blocks", v133_bridge.resolve(old, seq)[0] == 0)
opp = {"ts": T0, "side": 1, "conf": 0.5, "ttl_sec": 300,
       "votes": {"liq": -0.5, "delta": 0.4, "cvd": 0.3}, "ages": {"liq": 20.0, "delta": 5.0, "cvd": 4.0}}
check("sequence same-side required", v133_bridge.resolve(opp, seq)[0] == 0)
seq_flip = dict(seq, seq_flip=1)
check("sequence flip", v133_bridge.resolve(opp, seq_flip)[0] == 1)
noages = {"ts": T0, "side": 1, "conf": 0.5, "ttl_sec": 300,
          "votes": {"liq": 0.5, "delta": 0.4, "cvd": 0.3}}
check("sequence needs ages", v133_bridge.resolve(noages, seq)[0] == 0)
veto = {"mode": "veto", "sources": "delta,key_levels", "veto_sources": "cvd", "veto_thr": 0.4}
e2 = {"ts": T0, "side": 1, "conf": 0.6, "ttl_sec": 300,
      "votes": {"delta": 0.5, "key_levels": 0.3, "cvd": -0.5}}
check("veto blocks", v133_bridge.resolve(e2, veto)[0] == 0)
e3 = {"ts": T0, "side": 1, "conf": 0.6, "ttl_sec": 300,
      "votes": {"delta": 0.5, "key_levels": 0.3, "cvd": -0.2}}
check("veto passes", v133_bridge.resolve(e3, veto)[0] == 1)
veto_sum = {"mode": "veto", "sources": "delta", "veto_sum": 0.5}
e4 = {"ts": T0, "side": 1, "conf": 0.6, "ttl_sec": 300,
      "votes": {"delta": 0.5, "cvd": -0.3, "vp": -0.3}}
check("veto sum blocks", v133_bridge.resolve(e4, veto_sum)[0] == 0)

# ---------------------------------------------------------------- axis 1
section("축 1 하이브리드 (방향 게이트 × 미시구조 진입)")
with open(FEED, "w") as f:
    json.dump({"ts": T0 - 1000, "signals": {"TESTUSDT": {
        "side": -1, "ttl_sec": 600, "conf": 0.5, "ts": T0 - 1000,
        "votes": {"ult_cloud": -0.5, "key_levels": -0.3, "echo": -0.2}}}}, f)
hp = {"entry": "revert_z", "z_thr": 1.5, "t_imb": 0.0, "max_spread": 20.0,
      "dir_sources": "ult_cloud,key_levels,echo", "dir_mode": "all", "dir_min_conf": 0.05,
      "hold": 300, "tp": 45, "sl": 40}
v133_bridge._cache["checked"] = 0.0
v133_bridge.REPLAY_ACTIVE = False
long_row = row(ret_60s=-60.0, vol_60s=5.0, imb_l25=0.4)      # revert_z would go long
check("hybrid blocks opposite", v133_bridge.sig_v133_hybrid(long_row, hp) == 0)
with open(FEED, "w") as f:
    json.dump({"ts": T0 - 500, "signals": {"TESTUSDT": {
        "side": 1, "ttl_sec": 600, "conf": 0.5, "ts": T0 - 500,
        "votes": {"ult_cloud": 0.5, "key_levels": 0.3, "echo": 0.2}}}}, f)
v133_bridge._cache["checked"] = 0.0
check("hybrid allows aligned", v133_bridge.sig_v133_hybrid(long_row, hp) == 1)
hp2 = dict(hp, dir_mode="all", dir_sources="ult_cloud,key_levels,prism")
with open(FEED, "w") as f:
    json.dump({"ts": T0 - 400, "signals": {"TESTUSDT": {
        "side": 1, "ttl_sec": 600, "conf": 0.5, "ts": T0 - 400,
        "votes": {"ult_cloud": 0.5, "key_levels": 0.3, "prism": -0.2}}}}, f)
v133_bridge._cache["checked"] = 0.0
check("hybrid AND gate blocks", v133_bridge.sig_v133_hybrid(long_row, hp2) == 0)

# replay path of the hybrid (feed history -> strategy -> trades)
rows = []
ts = T0
for i in range(400):
    ts += 2000
    drop = -60.0 if i % 40 == 0 else 0.0
    rows.append(row(ts=ts, ret_60s=drop, imb_l25=0.5, vol_60s=5.0, bid1=100.0, ask1=100.01))
index = {"TESTUSDT": [(T0 - 1000, 600000.0, {"ts": T0 - 1000, "side": 1, "ttl_sec": 600,
                                             "conf": 0.5, "votes": {"ult_cloud": 0.5,
                                                                    "key_levels": 0.3,
                                                                    "echo": 0.2}})]}
strategies.set_feed_history(index, v133_bridge.resolve)
tr = strategies.simulate_series(rows, "v133_hybrid", dict(hp, scope="all"), "TESTUSDT")
check("hybrid replay trades", len(tr) > 0, "%d trades" % len(tr))
v133_bridge.REPLAY_ACTIVE = False
strategies.set_feed_history({}, v133_bridge.resolve)

# ---------------------------------------------------------------- axis 3
section("축 3 페어 트레이딩 (시장중립, 24bps 비용)")
random.seed(7)
rows_a, rows_b = [], []
pa, pb = 100.0, 200.0
prem = 0.0
ts = T0
for i in range(4000):
    ts += 2000
    if i < 1500:                     # warmup: perfectly co-moving
        common = random.gauss(0, 0.0004)
        pa *= (1 + common)
        pb *= (1 + common)
        continue
    prem = 0.985 * prem + random.gauss(0, 0.0012)   # mean-reverting premium
    common = random.gauss(0, 0.0004)
    pa *= (1 + common + prem)
    pb *= (1 + common)
    rows_a.append({"ts": float(ts), "symbol": "AAAUSDT", "mid": pa, "bid1": pa, "ask1": pa})
    rows_b.append({"ts": float(ts), "symbol": "BBBUSDT", "mid": pb, "bid1": pb, "ask1": pb})
hist = {"AAAUSDT": rows_a, "BBBUSDT": rows_b}
pp = {"pairs": "AAAUSDT-BBBUSDT", "z_entry": 1.5, "z_exit": 0.2, "window_sec": 900,
      "hold": 1800, "tp": 90, "sl": 90, "cool": 60, "min_corr": 0.0, "max_open_pairs": 1,
      "cost_bps": config.PAIR_COST_BPS, "scope": "all"}
pt = strategies.simulate_pairs(hist, pp)
check("pair trades", len(pt) > 0, "%d trades" % len(pt))
if pt:
    okcost = all(abs(t["net_bps"] - (t["gross_bps"] - 24.0)) < 1e-6 for t in pt)
    check("pair cost = 24bps", okcost and config.PAIR_COST_BPS == 24.0)
    reasons = set(t["exit_reason"] for t in pt)
    check("pair exit reasons", reasons <= {"z_exit", "tp", "sl", "time"}, str(sorted(reasons)))
    check("pair net mean sane", -400 < sum(t["net_bps"] for t in pt) / len(pt) < 400,
          "mean=%.1f bps" % (sum(t["net_bps"] for t in pt) / len(pt)))
    check("pair both legs priced", all(t["entry_a"] > 0 and t["entry_b"] > 0 for t in pt))
check("pair filter (unknown symbol)", strategies.resolve_pairs({"pairs": "AAAUSDT-ZZZUSDT"},
                                                               {"AAAUSDT"}) == [])
pw = strategies.PairWindow(600)
random.seed(3)
for i in range(60):
    pw.push(T0 + i * 2000, 100.0 * (1 + random.gauss(0, 1e-5)),
            200.0 * (1 + random.gauss(0, 1e-5)))
check("pair window stats", pw.stats() is not None and abs(pw.stats()[2]) <= 1.0,
      "beta=%.2f corr=%.2f" % (pw.stats()[0], pw.stats()[2]) if pw.stats() else "None")

# ---------------------------------------------------------------- mutate / crossover
section("변이 · 교배 (신규 패밀리 전부)")
rng = random.Random(11)
all_new = strategies.new_family_genomes()
bad = []
for g in all_new:
    fam = g["family"]
    for _ in range(6):
        m = strategies.mutate(g["params"], rng, family=fam)
        if "_family" not in m:
            bad.append((fam, "no family tag"))
        if fam == "pair_arb" and not m.get("pairs"):
            bad.append((fam, "empty pairs"))
        if fam == "v133_hybrid" and m.get("entry") not in config.HYBRID_ENTRY_FAMILIES:
            bad.append((fam, "bad entry"))
        if fam in strategies.SWING_TIMING_FAMILIES and not (1800 <= m["hold"] <= 43200):
            bad.append((fam, "hold out of swing range: %s" % m["hold"]))
        if fam in ("v133_ext_src",) and m.get("mode") == "sequence" and not m.get("seq_first"):
            bad.append((fam, "sequence without seq_first"))
check("mutate 신규 패밀리", not bad, str(bad[:4]))
by_fam = {}
for g in all_new:
    by_fam.setdefault(g["family"], []).append(g)
bad = []
for fam, gs in by_fam.items():
    if len(gs) < 2:
        continue
    for _ in range(10):
        c = strategies.crossover(gs[0], gs[1], rng, family=fam)
        if c is None:
            continue
        if fam == "v133_hybrid" and c.get("entry") != gs[0]["params"]["entry"]:
            bad.append((fam, "entry changed"))
        if fam == "pair_arb" and not c.get("pairs"):
            bad.append((fam, "empty pairs"))
        if fam in strategies.SWING_TIMING_FAMILIES and not (1800 <= c["hold"] <= 43200):
            bad.append((fam, "swing hold %s" % c.get("hold")))
        if fam == "v133_ext_src" and c.get("mode") in ("sequence", "veto"):
            bad.append((fam, "crossover invented a gated mode"))
check("crossover 신규 패밀리", not bad, str(bad[:4]))
hyb = strategies.crossover(by_fam["v133_hybrid"][0], by_fam["v133_hybrid"][1], rng, family="v133_hybrid")
other = strategies.crossover(by_fam["v133_hybrid"][0], by_fam["v133_hybrid"][3], rng, family="v133_hybrid")
ea = by_fam["v133_hybrid"][0]["params"]["entry"]
eb = by_fam["v133_hybrid"][3]["params"]["entry"]
check("crossover entry kept from a parent",
      hyb is not None and other is not None and other.get("entry") in (ea, eb),
      "%s/%s -> %s" % (ea, eb, other.get("entry") if other else None))
chk = by_fam["v133_hybrid"][3]
if other is not None and other.get("entry") == chk["params"]["entry"]:
    key = next((k for k in chk["params"] if k in ("z_thr", "liq_min", "buy_ratio",
                                                "vol_ratio_max", "t_imb_l1", "vol_ratio_min",
                                                "r60_min")), None)
    check("crossover donor thresholds kept", other.get(key) == chk["params"][key],
          "%s=%s" % (key, other.get(key)))

# ---------------------------------------------------------------- arena (실체결 경로)
section("아레나 실체결 경로 (pair / hybrid / whale)")
import arena as arena_mod  # noqa: E402
import ledger  # noqa: E402

ledger.init()
con = ledger.connect()
con.execute("DELETE FROM strategies")
con.execute("DELETE FROM trades")
con.commit()
con.close()


def add(name, family, params, scope="all"):
    ledger.upsert_strategy(name, family, params, scope, generation=0, status="active",
                           note="unit test")


add("tst_pair", "pair_arb", dict(pp, pairs="AAAUSDT-BBBUSDT", hold=600))
add("tst_whale", "whale_burst", {"scope": "all", "burst_min": 1.5, "w_net_min": 0.2,
                                 "r_min": 2.0, "max_spread": 30.0, "hold": 60, "tp": 40,
                                 "sl": 40, "cool": 5, "trail": 0, "flip": 0, "trail_give": 10})
add("tst_swing", "swing_atr", {"scope": "all", "r_min": 5.0, "oi_min": -1.0, "vol_max": 3.0,
                               "atr_min": 0.0, "max_spread": 30.0, "tp_atr": 2.0, "sl_atr": 1.0,
                               "hold": 1800, "tp": 100, "sl": 80, "cool": 5, "trail": 0,
                               "flip": 0, "trail_give": 10, "atr_src": "atr_300s"})
with open(FEED, "w") as f:
    json.dump({"ts": int(time.time() * 1000), "signals": {}}, f)

a = arena_mod.Arena()
a.reload()
check("arena loaded new families", len(a.strats) >= 2 and len(a.pair_strats) >= 1,
      "strats=%d pair=%d" % (len(a.strats), len(a.pair_strats)))

# 2 s ticks: three symbols, pair spread oscillating, whale prints on TESTUSDT.
# 120 bps 진폭: 2026-11-15 부터 페어 진입은 기대 수렴폭 >= 36 bps(비용 24 bps x 1.5)
# 를 요구하므로, 25 bps 진폭(edge ~26 bps)은 이제 진입할 수 없다.
# 2026-11-21 (C2): a pair now needs a positive correlation.  The old data held B
# exactly flat, so its correlation was numerical noise (+-1e-13) that the old
# |corr| >= 0 test let through; both legs now share a slow common move.
now = int(time.time() * 1000)
pa, pb = 100.0, 200.0
for i in range(200):
    now += 2000
    wob = 0.012 * math.sin(i / 3.0)
    common = 0.02 * math.sin(i / 40.0)
    pa = 100.0 * (1 + common + wob)
    pb = 200.0 * (1 + common)
    rows = [
        row("AAAUSDT", ts=now, mid=pa, bid1=pa * 0.9999, ask1=pa * 1.0001),
        row("BBBUSDT", ts=now, mid=pb, bid1=pb * 0.9999, ask1=pb * 1.0001),
        row("TESTUSDT", ts=now, whale_burst=3.0, whale_net_60s=0.6, whale_cnt_60s=5.0,
            ret_30s=8.0 if i % 2 == 0 else -8.0, ret_300s=40.0 if i % 2 == 0 else -40.0,
            delta_60s=0.3 if i % 2 == 0 else -0.3, oi_d300=0.5, atr_300s=25.0),
    ]
    a.on_rows(rows)
con = ledger.connect()
trades = [dict(r) for r in con.execute("SELECT * FROM trades").fetchall()]
con.close()
pairs = [t for t in trades if "|" in t["symbol"]]
strats = set(t["strategy"] for t in trades)
check("arena booked trades", len(trades) > 0, "%d trades (%s)" % (len(trades), sorted(strats)))
check("arena pair trades booked", len(pairs) > 0, "%d pair trades" % len(pairs))
if pairs:
    pt0 = pairs[0]
    check("arena pair cost", abs(pt0["net_bps"] - (pt0["gross_bps"] - 24.0)) < 1e-6,
          "net=%.2f gross=%.2f fee=%s" % (pt0["net_bps"], pt0["gross_bps"], pt0["fee_bps"]))
    check("arena pair symbol", pt0["symbol"] == "AAAUSDT|BBBUSDT", pt0["symbol"])
st_ = a._status()
check("arena status counts", st_["strategies"] >= 2 and st_.get("pair_strategies") >= 1, str(
    {k: st_[k] for k in ("strategies", "pair_strategies", "open_positions")}))
whale_trades = [t for t in trades if t["strategy"] == "tst_whale"]
check("arena whale trades", len(whale_trades) > 0, "%d" % len(whale_trades))

print("\n%d checks, %d failed" % (N[0], len(FAILS)))
if FAILS:
    print("FAILED:", FAILS)
    sys.exit(1)
print("ALL PASS")
