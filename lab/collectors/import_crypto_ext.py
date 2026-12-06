"""Import Bybit open interest and premium-index history into the crypto *extension* store (read-only source).

    python -m lab.collectors.import_crypto_ext [--raw-dir /opt/v133_evo/data/hist] [--out-dir <ext dir>]

Source (read only, layout of ``/opt/v133_evo/data/hist``, the same source as ``lab.collectors.import_crypto``):
* ``oi_60/<SYM>.parquet``: ``ts`` (epoch ms, hourly snapshot time), ``oi`` (open interest, base units).
* ``premium_60/<SYM>.parquet``: ``ts`` (epoch ms, 1h bar open), ``open high low close`` of the premium index.

Output (``LAB_CRYPTO_EXT_DIR``, default ``/opt/v133_lab/lab_data_crypto_ext``), one file per symbol of the research
crypto store (``crypto_identity``), on the store's 4h grid (``ts`` = 4h bar open, UTC buckets 00/04/../20):
* ``oi_4h/<SYM>.parquet``: ``ts``, ``oi`` = the last hourly snapshot inside the bucket (snapshot time <= open + 3h,
  i.e. strictly before the bar close), ``n`` = snapshots in the bucket.
* ``prem_4h/<SYM>.parquet``: ``ts``, ``prem`` = close of the last hourly premium bar inside the bucket (that bar
  closes at the 4h bar close), ``prem_mean`` = mean of the hourly closes in the bucket, ``n``.
Both values are known at the 4h bar close. ``MANIFEST.json`` lists every file with its sha256 and row count.
The extension store holds rows after the selection end like the main store does; readers must cut at the panel
they were given (``lab.search.features_crypto2`` never reads a row after the panel's last bar).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lab import labcfg

log = logging.getLogger(__name__)
H4 = 4 * 3_600_000
DEFAULT_RAW = Path("/opt/v133_evo/data/hist")


def ext_dir() -> Path:
    return Path(os.environ.get("LAB_CRYPTO_EXT_DIR", "/opt/v133_lab/lab_data_crypto_ext"))


def to_4h_oi(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["ts", "oi"]].dropna().sort_values("ts").drop_duplicates("ts", keep="last")
    d = d[np.isfinite(d.oi) & (d.oi >= 0)]
    b = (d.ts // H4) * H4
    g = d.groupby(b)
    return pd.DataFrame({"ts": g.ts.max().index.astype("int64"), "oi": g.oi.last().to_numpy(),
                         "n": g.oi.size().to_numpy().astype("int16")})


def to_4h_prem(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["ts", "close"]].dropna().sort_values("ts").drop_duplicates("ts", keep="last")
    d = d[np.isfinite(d.close)]
    b = (d.ts // H4) * H4
    g = d.groupby(b)
    return pd.DataFrame({"ts": g.ts.max().index.astype("int64"), "prem": g.close.last().to_numpy(),
                         "prem_mean": g.close.mean().to_numpy(), "n": g.close.size().to_numpy().astype("int16")})


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(raw: Path, out: Path) -> dict:
    ids = pd.read_parquet(labcfg.crypto_data_dir() / "crypto_identity.parquet")
    syms = sorted(s.split(":")[-1] for s in ids.sid)
    stats = {"symbols_in_store": len(syms), "oi": 0, "prem": 0, "missing_oi": [], "missing_prem": []}
    files = {}
    for kind, src, fn in (("oi_4h", "oi_60", to_4h_oi), ("prem_4h", "premium_60", to_4h_prem)):
        (out / kind).mkdir(parents=True, exist_ok=True)
        for s in syms:
            p = raw / src / f"{s}.parquet"
            if not p.exists():
                stats["missing_" + kind.split("_")[0]].append(s)
                continue
            o = fn(pd.read_parquet(p))
            q = out / kind / f"{s}.parquet"
            o.to_parquet(q, index=False)
            files[f"{kind}/{s}.parquet"] = {"sha256": _sha(q), "rows": int(len(o)),
                                            "first_ts": int(o.ts.iloc[0]) if len(o) else None,
                                            "last_ts": int(o.ts.iloc[-1]) if len(o) else None}
            stats[kind.split("_")[0]] += 1
    snap = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    man = {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source": str(raw), "snapshot_id": snap,
           "stats": stats, "files": files}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    return {"snapshot_id": snap, **{k: v if not isinstance(v, list) else len(v) for k, v in stats.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.collectors.import_crypto_ext")
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(run(a.raw_dir, a.out_dir or ext_dir()), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
