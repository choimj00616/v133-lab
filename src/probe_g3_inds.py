#!/usr/bin/env python3
"""Probe one or more g3 indicators on the server: payload summary + extractor votes."""
import argparse
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # was a fixed /opt path
import config  # noqa: E402
import g3_adapter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT,DOGEUSDT")
    ap.add_argument("--inds", default="liq,bubble,vp,delta,cvd")
    ap.add_argument("--res", default="5")
    a = ap.parse_args()

    import v133_feeder as VF
    dep = VF.check_dependency()           # E15: same checkout check as the feeder
    if dep["problems"]:
        raise SystemExit("V133 checkout not usable: %s" % "; ".join(dep["problems"]))
    if not dep["commit_ok"]:
        print("WARNING: V133 checkout commit %s != expected %s" % (dep["commit"], dep["expected_commit"]))
    store = VF.KlineStore()

    def loader(full, res, end_ms=None):
        src = VF.SRC.get(res)
        if src is None:
            return VF.pd.DataFrame(columns=VF.COLS).astype({"t": "int64"})
        df = store.get(full, src)
        if df is None:
            df = store.load(full, src)
            if df is not None:
                store.bars[(full, src)] = df
        if df is None or not len(df):
            return VF.pd.DataFrame(columns=VF.COLS).astype({"t": "int64"})
        if src != res:
            from ind_local import g1_common as C1
            df = C1.resample(df, res)
        if end_ms is not None:
            df = df[df.t <= end_ms]
        return df.reset_index(drop=True)

    g3_adapter.install(loader)
    from ind_local.registry_g3 import REGISTRY
    from ind_local import _common as C
    from ind_local import g3lib_flow as F

    syms = [s.strip() for s in a.symbols.split(",") if s.strip()]
    for sym in syms:
        base = C.to_base(sym)
        print("=== %s  archive=%s ws_files=%d" % (
            sym, F.archive_days_cached(base)[-2:],
            len(__import__("glob").glob(os.path.join(g3_adapter.FLOW_WS_DIR, "floww_m_%s_*.parquet" % sym)))))
        for ind in a.inds.split(","):
            mod = REGISTRY.get(ind)
            if mod is None:
                print("  %-7s MISSING" % ind)
                continue
            t0 = time.time()
            try:
                p = mod.compute(sym, a.res, None, {})
            except Exception as exc:                                   # noqa: BLE001
                print("  %-7s EXC %r" % (ind, exc))
                continue
            dt = time.time() - t0
            loc = p.get("local") or {}
            summary = {k: p.get(k) for k in ("notice",)}
            extra = ""
            if ind == "bubble":
                bl = (p.get("bubbles") or {}).get("list") or []
                lv = (p.get("levels") or {}).get("list") or []
                extra = "bubbles=%d levels=%d last=%s" % (len(bl), len(lv), bl[-3:])
            elif ind == "liq":
                extra = "record=%s" % (p.get("record"),)
                s = p.get("series") or {}
                extra += " series.v=%s" % (list((s.get("v") or {}).keys()),)
                try:
                    _, vals, _ = C.decode_series(s)
                    lo = [x for x in vals.get("long", []) if x]
                    sh = [x for x in vals.get("short", []) if x]
                    extra += " nonzero long=%d short=%d last=%s/%s" % (len(lo), len(sh), lo[-1:] , sh[-1:])
                except Exception as exc:                               # noqa: BLE001
                    extra += " decode-fail %r" % (exc,)
            elif ind == "vp":
                vp = p.get("vp") or {}
                extra = "poc=%.6g vah=%.6g val=%.6g approx=%s nBars=%s" % (
                    vp.get("poc") or 0, vp.get("vah") or 0, vp.get("val") or 0, vp.get("approx"), vp.get("nBars"))
            elif ind in ("delta", "cvd"):
                s = p.get("series") or {}
                try:
                    _, vals, c = C.decode_series(s)
                    k = "delta" if ind == "delta" else "cvd"
                    seq = vals.get(k) or []
                    extra = "n=%d last=%s sign=%s" % (len(seq), seq[-3:], (c.get("sign") or [])[-3:])
                except Exception as exc:                               # noqa: BLE001
                    extra += " decode-fail %r" % (exc,)
            print("  %-7s %5.0fms grade=%s approx=%s %s | %s" % (
                ind, dt * 1000, loc.get("grade"), loc.get("approx"), p.get("notice"), extra))
            print("        local=%s" % json.dumps({k: v for k, v in loc.items() if k not in ("basis", "notes")}, ensure_ascii=False, default=str)[:400])


if __name__ == "__main__":
    main()
