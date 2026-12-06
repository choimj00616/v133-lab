"""Sample arena_status.json into a jsonl series (before/after the 400-panel shrink)."""
import json
import os
import sys
import time

import tempfile

BASE = os.environ.get("EVO_BASE", "/opt/v133_evo")   # same variable as src/config.py
P = os.path.join(BASE, "state", "arena_status.json")
# read-only on the arena: it only reads arena_status.json and appends to its own output file
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(tempfile.gettempdir(), "arena_samples.jsonl")
dur = int(sys.argv[2]) if len(sys.argv) > 2 else 1800
t0 = time.time()
with open(out, "a") as f:
    while time.time() - t0 < dur:
        try:
            d = json.load(open(P))
            f.write(json.dumps({"t": round(time.time() - t0, 1), "ts": d.get("ts"),
                                "n": d.get("ticks"), "avg": d.get("tick_avg_ms"),
                                "max": d.get("tick_max_ms"), "lag": d.get("lag_s"),
                                "strat": d.get("strategies"), "open": d.get("open_positions"),
                                "path": d.get("tick_path"), "vg": d.get("vec_groups"),
                                "vs": d.get("vec_strategies"), "ss": d.get("scalar_strategies")}) + "\n")
            f.flush()
        except Exception as e:  # noqa: BLE001
            f.write(json.dumps({"t": round(time.time() - t0, 1), "err": repr(e)}) + "\n")
            f.flush()
        time.sleep(15)
