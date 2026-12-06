#!/usr/bin/env python3
"""Unit check of the group-3 vote extractors with synthetic payloads (no network).

Payload series are delta-encoded like the site (the client accumulates the ints
and multiplies by q), so the fixtures below encode absolute values that way.
"""
import sys

sys.path.insert(0, "/opt/v133_evo/src")

import pandas as pd  # noqa: E402

import v133_feeder as VF  # noqa: E402

Q = 0.01


def enc(vals):
    prev = 0
    out = []
    for v in vals:
        iv = int(round(float(v) / Q))
        out.append(iv - prev)
        prev = iv
    return out


def bars(closes, turn=None):
    n = len(closes)
    t = [1794640000000 + i * 300000 for i in range(n)]
    return pd.DataFrame({"t": t, "o": closes, "h": [c * 1.001 for c in closes],
                         "l": [c * 0.999 for c in closes], "c": closes,
                         "v": [1.0] * n, "turnover": turn or [1e6] * n})


def liq_series(vals, n):
    return {"series": {"v": {"long": enc([v[0] for v in vals]), "short": enc([v[1] for v in vals])},
                       "q": str(Q), "n": n, "t0": 1794640000, "step": 300}}


def one_series(key, vals, sign=None):
    s = {"series": {"v": {key: enc(vals)}, "q": str(Q), "n": len(vals), "t0": 1794640000, "step": 300}}
    if sign is not None:
        s["series"]["c"] = {"sign": sign}
    return s


ok = True


def check(name, votes, want_side=None, want_src=None, want_none=False):
    global ok
    print("%-30s %s" % (name, votes))
    if want_none:
        if votes:
            print("   !! expected no vote")
            ok = False
        return
    if not votes:
        print("   !! no vote")
        ok = False
        return
    v = votes[0]
    if want_side is not None and v["side"] != want_side:
        print("   !! side %s want %s" % (v["side"], want_side))
        ok = False
    if want_src and v["src"] != want_src:
        print("   !! src %s want %s" % (v["src"], want_src))
        ok = False


b = bars([100.0] * 20)

# --- liq: quiet history ($60k bars), newest bar a 4-6x long-liquidation bar -> fade up
vals = [(0, 0)] * 2 + [(40000, 20000)] * 17 + [(400000, 10000)]
check("liq long cascade -> long", VF.ex_liq(liq_series(vals, 20), b, "5"), 1, "liq")
vals = [(0, 0)] * 2 + [(20000, 40000)] * 17 + [(10000, 400000)]
check("liq short cascade -> short", VF.ex_liq(liq_series(vals, 20), b, "5"), -1, "liq")
vals = [(0, 0)] * 2 + [(30000, 30000)] * 18
check("liq ordinary bar -> none", VF.ex_liq(liq_series(vals, 20), b, "5"), want_none=True)

# --- bubble: an 8M taker cluster in the newest bar
p = {"bubbles": {"list": [[1794640000 + 18 * 300, 100.0, 1, 8_000_000, 500, 90]]}}
check("bubble buy", VF.ex_bubble(p, b, "5"), 1, "bubble")
p = {"bubbles": {"list": [[1794640000 + 18 * 300, 100.0, -1, 3_000_000, 200, 88]]}}
check("bubble sell", VF.ex_bubble(p, b, "5"), -1, "bubble")
p = {"bubbles": {"list": [[1794640000, 100.0, 1, 8_000_000, 500, 90]]}}
check("bubble too old -> none", VF.ex_bubble(p, b, "5"), want_none=True)

# --- vp: close outside the 70 % value area
bb = bars([100.0] * 19 + [103.0])
check("vp above VAH -> long", VF.ex_vp({"vp": {"poc": 100.0, "vah": 101.0, "val": 99.0, "approx": 0}}, bb, "5"), 1, "vp")
bb = bars([100.0] * 19 + [97.0])
check("vp below VAL -> short", VF.ex_vp({"vp": {"poc": 100.0, "vah": 101.0, "val": 99.0}}, bb, "5"), -1, "vp")
check("vp inside value -> none",
      VF.ex_vp({"vp": {"poc": 100.0, "vah": 101.0, "val": 99.0}}, bars([100.0] * 20), "5"), want_none=True)

# --- delta: +25 % of the bar's turnover bought
p = one_series("delta", [0] * 19 + [250000], sign=[0] * 20)
check("delta buy -> long", VF.ex_delta(p, b, "5"), 1, "delta")
p = one_series("delta", [0] * 19 + [-250000], sign=[0] * 19 + [2])
v = VF.ex_delta(p, b, "5")
check("delta sell (approx bar) -> short", v, -1, "delta")
p = one_series("delta", [0] * 19 + [1000], sign=[0] * 20)
check("delta flat -> none", VF.ex_delta(p, b, "5"), want_none=True)

# --- cvd: bought while price fell (absorption)
closes = [100.0] * 14 + [99.5, 99.0, 98.5, 98.0, 97.5, 97.0]
cvd = [-500000] * 14 + [-400000, -300000, -200000, -100000, 0, 100000]
check("cvd absorption -> long", VF.ex_cvd(one_series("cvd", cvd), bars(closes), "5"), 1, "cvd")
closes = [100.0] * 14 + [100.5, 101.0, 101.5, 102.0, 102.5, 103.0]
cvd = [500000] * 14 + [450000, 400000, 350000, 300000, 250000, 200000]
check("cvd distribution -> short", VF.ex_cvd(one_series("cvd", cvd), bars(closes), "5"), -1, "cvd")

print("ALL OK" if ok else "FAILURES")
sys.exit(0 if ok else 1)
