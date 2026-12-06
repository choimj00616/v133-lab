"""Exclude securities whose data could not be cleaned (user order 2026-11-28: "정리가 안된 종목은 그냥 다 빼버려").

Run on the machine that holds the store (the server)::

    LAB_DATA_DIR=/opt/v133_lab/lab_data python -m lab.ops.exclude_unclean            # dry run: table only
    LAB_DATA_DIR=/opt/v133_lab/lab_data python -m lab.ops.exclude_unclean --apply    # move files + new manifest

A security is excluded when it has at least one DATA DEFECT that the cleaning passes did not resolve. Every rule uses
only share counts, corporate-action events, volume, the ADS reference table and the cleaning report -- never returns.
Large real price moves are NOT a reason (removing them would bias results).

Rules (``code``: meaning)
- ``multi_class``: company with several share classes whose company-level count cannot be split by class
  (CME, IBKR, AFRM, FOX; resume doc section 7).
- ``share_base_mismatch``: issuer looks foreign (``ads_ratio.looks_foreign``) and its latest SEC count / Yahoo current
  count, after removing share splits dated after the latest filing, is >= 1.8x off and was not corrected (an ADS or
  other share base that applies to the whole history). Not applied to domestic issuers: there the 2026 comparison
  reflects 2026 events (mergers, class counting on Yahoo), not a store defect.
- ``ads_ratio_uncertain``: an ADS ratio was applied or overridden and the security has share splits after its first
  share observation (the ratio history is unknown).
- ``first_value_unverifiable``: the cleaning pass could not verify the first share observation (unit errors there
  are invisible: KFFB, CDZI).
- ``level_switch``: the cleaning pass met a persistent >= 3x level change in the share series dated <= 2020-12-31
  that no share split in the preceding 450 days (or the next 30) explains (a unit error fixed only after later
  filings, or an unexplained re-basing). Its effect is local in time, so later ones do not touch 2012-2020 data.
- ``share_drop_no_split``: consecutive filings where the count falls by >= 1.8x with no share split between them
  (a reverse split missing from the events: old bars then carry a later price basis; CRIS, LRMR, DNTH).
- ``stale_bars``: more than 20 % of the security's bars have zero volume (OTC/stale history: ATLX, PPCB, BTCS).

Apply: ``bars/``, ``events/``, ``shares/`` files of excluded sids are MOVED to ``excluded/<kind>/`` (nothing is
deleted; moving them back restores the store), ``excluded/EXCLUDED.csv`` lists sid, ticker, codes and evidence,
and a new manifest (new snapshot id) is written. ``excluded/`` holds no top-level parquet the loaders read
(``list_sids`` reads only ``bars/``), but the manifest hashes it, so the snapshot records the exclusion.
The hedge instrument is never excluded.
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lab import labcfg, store
from lab.collectors.ads_ratio import looks_foreign
from lab.panel import is_share_split

log = logging.getLogger(__name__)

HEDGE_SID = "US:HEDGE:QQQ"
MULTI_CLASS_TICKERS = ("CME", "IBKR", "AFRM", "FOX")
MISMATCH_TOL = float(np.log(1.8))
LEVEL_SWITCH_LAST = np.datetime64("2020-12-31")
LEVEL_SWITCH_SPLIT_BEFORE_D = 450
LEVEL_SWITCH_SPLIT_AFTER_D = 30
DROP_RATIO = 1.8
LEVEL_SWITCH_RATIO = 3.0
STALE_ZERO_VOL_SHARE = 0.20
STALE_MIN_BARS = 60
ADS_RULES_APPLIED = ("ads_ratio", "ads_ratio_derived", "ratio_changed_not_applied")
ADS_RULES_UNCORRECTED = ("unresolved", "minor_deviation")


def _ticker(sid: str) -> str:
    return sid.split(":")[-1]


def share_splits(ev: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    sp = ev[ev["kind"] == "split"]
    vals = sp["value"].to_numpy(dtype=float)
    keep = np.array([is_share_split(v) for v in vals], dtype=bool) if len(vals) else np.zeros(0, bool)
    return pd.to_datetime(sp["date"]).to_numpy().astype("datetime64[D]")[keep], vals[keep]


def drops_without_split(sh: pd.DataFrame, sp_dates: np.ndarray, ratio: float = DROP_RATIO) -> list[tuple[str, str, float]]:
    """Consecutive distinct-asof filings whose count falls by >= ``ratio`` with no share split in (asof_prev, asof]."""
    if len(sh) < 2:
        return []
    s = sh.sort_values(["asof", "period_end"]).drop_duplicates("asof", keep="last")
    a = pd.to_datetime(s["asof"]).to_numpy().astype("datetime64[D]")
    v = s["shares"].to_numpy(dtype=float)
    out = []
    for k in range(1, len(v)):
        if v[k] > 0 and v[k - 1] / v[k] >= ratio and not ((sp_dates > a[k - 1]) & (sp_dates <= a[k])).any():
            out.append((str(a[k - 1]), str(a[k]), float(v[k] / v[k - 1])))
    return out


def mismatch_residual(ratio_raw: float, sec_asof: np.datetime64 | None, sp_dates: np.ndarray, sp_vals: np.ndarray
                      ) -> float:
    """``ratio_raw`` (SEC / Yahoo) times the share splits dated after the latest filing (they explain it)."""
    if sec_asof is None:
        return float(ratio_raw)
    after = sp_dates > sec_asof
    return float(ratio_raw * (np.prod(sp_vals[after]) if after.any() else 1.0))


def unexplained_switches(switches: list, sp_dates: np.ndarray) -> list:
    """Level switches dated <= LEVEL_SWITCH_LAST with no share split in (asof - 450 d, asof + 30 d]."""
    out = []
    for d0, r in switches:
        if d0 > LEVEL_SWITCH_LAST:
            continue
        lo = d0 - np.timedelta64(LEVEL_SWITCH_SPLIT_BEFORE_D, "D")
        hi = d0 + np.timedelta64(LEVEL_SWITCH_SPLIT_AFTER_D, "D")
        if not ((sp_dates > lo) & (sp_dates <= hi)).any():
            out.append((d0, r))
    return out


def evaluate() -> pd.DataFrame:
    """One row per flagged sid: sid, ticker, codes (';'-joined), evidence (json)."""
    d = labcfg.data_dir()
    sids = [s for s in store.list_sids(kind="bars") if s != HEDGE_SID]
    ads = pd.read_csv(d / "ads_ratios_lab.csv").set_index("sid")
    rep = json.loads((d / "shares_clean_report.json").read_text(encoding="utf-8"))
    unver = {x if isinstance(x, str) else x.get("sid") for x in (rep.get("unverifiable_first_sids") or [])}
    switches: dict[str, list] = {}
    for sw in rep.get("level_switches") or []:
        r = float(sw.get("ratio", 1.0))
        if r >= LEVEL_SWITCH_RATIO or r <= 1.0 / LEVEL_SWITCH_RATIO:
            switches.setdefault(sw["sid"], []).append((np.datetime64(str(sw.get("asof"))[:10], "D"), round(r, 3)))
    ident = store.read_identity().set_index("sid")
    rows = []
    for s in sids:
        codes: dict[str, object] = {}
        tk = _ticker(s)
        ev = store.read_events(s)
        sp_d, sp_v = share_splits(ev)
        sh = store.read_shares(s)
        if tk in MULTI_CLASS_TICKERS:
            codes["multi_class"] = tk
        if s in ads.index:
            a = ads.loc[s]
            name = str(ident.loc[s, "name"]) if s in ident.index else ""
            if a["rule"] in ADS_RULES_UNCORRECTED and np.isfinite(a["ratio_raw"]) and looks_foreign(name):
                sec_asof = (pd.to_datetime(sh["asof"]).max().to_datetime64().astype("datetime64[D]")
                            if len(sh) else None)
                res = mismatch_residual(float(a["ratio_raw"]), sec_asof, sp_d, sp_v)
                if abs(np.log(res)) > MISMATCH_TOL:
                    codes["share_base_mismatch"] = round(res, 3)
            if a["rule"] in ADS_RULES_APPLIED and len(sh):
                first = pd.to_datetime(sh["asof"]).min().to_datetime64().astype("datetime64[D]")
                if (sp_d > first).any():
                    codes["ads_ratio_uncertain"] = f"{a['rule']} ratio {a['ratio']}"
        if s in unver:
            codes["first_value_unverifiable"] = True
        sw_bad = unexplained_switches(switches.get(s, []), sp_d)
        if sw_bad:
            codes["level_switch"] = [(str(d0), r) for d0, r in sw_bad[:3]]
        dr = drops_without_split(sh, sp_d)
        if dr:
            codes["share_drop_no_split"] = dr[:3]
        b = store.read_bars(s)
        if len(b) >= STALE_MIN_BARS:
            z = float((b["volume"].to_numpy(dtype=float) <= 0).mean())
            if z > STALE_ZERO_VOL_SHARE:
                codes["stale_bars"] = round(z, 3)
        if codes:
            rows.append({"sid": s, "ticker": tk, "codes": ";".join(codes),
                         "evidence": json.dumps(codes, default=str)})
    return pd.DataFrame(rows, columns=["sid", "ticker", "codes", "evidence"])


def apply(flagged: pd.DataFrame) -> dict:
    d = labcfg.data_dir()
    out = d / "excluded"
    moved = {"bars": 0, "events": 0, "shares": 0}
    for kind in moved:
        (out / kind).mkdir(parents=True, exist_ok=True)
    for s in flagged["sid"]:
        for kind in moved:
            src = {"bars": store.bars_path, "events": store.events_path, "shares": store.shares_path}[kind](s)
            if src.exists():
                shutil.move(str(src), str(out / kind / src.name))
                moved[kind] += 1
    prev = out / "EXCLUDED.csv"
    allrows = flagged if not prev.exists() else pd.concat([pd.read_csv(prev), flagged]).drop_duplicates("sid")
    allrows.to_csv(prev, index=False)
    return {"moved": moved, "n_excluded_total": int(len(allrows)), "snapshot_id": store.write_manifest()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    f = evaluate()
    n_bars = len(store.list_sids(kind="bars")) - 1
    print(f"flagged {len(f)} of {n_bars} securities with bars")
    counts = {}
    for c in f["codes"]:
        for k in c.split(";"):
            counts[k] = counts.get(k, 0) + 1
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")
    if args.apply:
        print(json.dumps(apply(f)))
    else:
        f.to_csv(labcfg.data_dir() / "exclude_unclean.dryrun.csv", index=False)
        print("dry run: wrote exclude_unclean.dryrun.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
