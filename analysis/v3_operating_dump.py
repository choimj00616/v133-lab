#!/usr/bin/env python3
"""운영 게이트 V3(`src/mh/gate_v3.py`) 를 골든 픽스처 입력으로 돌려 결과 JSON 을 만든다.

사전등록 `reports/prereg_gate_v3.md` §11-8·9 의 절차:

    venv/bin/python analysis/v3_operating_dump.py \
        --fixture reports/v3_golden_fixture_20261119.json --out /tmp/op_v3.json
    venv/bin/python analysis/v3_spec_ref.py --verify-operating /tmp/op_v3.json \
        --fixture reports/v3_golden_fixture_20261119.json \
        --fixture-sha 5b480e68a6885664964b16b34be1c492a956224b848b769908e5dc55dd6932c2

운영 모듈의 함수(`n_eff`·`dsr_v3`·`holdout_stats`·`decide`)를 **직접 import** 해서 쓰고,
참조 구현(`analysis/v3_spec_ref.py`)은 import 하지 않는다(자기 대조 금지).
읽기 전용 · DB·패널·서비스 접근 없음.
"""
import argparse
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

os.environ.setdefault("MH_TF", "4h")
os.environ.pop("MH_GATE_V3", None)             # 덤프는 플래그와 무관하게 함수만 쓴다

from mh import gate_v3 as G  # noqa: E402


def run_case(case):
    """픽스처 케이스 1개 → 참조 구현 `expected()` 와 같은 모양의 dict."""
    if "xsel" in case:
        return G.decide(case["xsel"], case["xho"], case["lane"], int(case["n_global"]), case["series"])
    return {"n_eff": G.n_eff(case["series"], int(case["n_global"])), "decide": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default=os.path.join(BASE, "reports", "v3_golden_fixture_20261119.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    doc = json.load(open(args.fixture))
    out = {}
    for name, blk in sorted(doc["cases"].items()):
        out[name] = run_case(blk["input"])
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("WROTE", args.out, "cases", len(out))
    for name, v in sorted(out.items()):
        ne = v.get("n_eff", {})
        print("%-18s %-12s K=%-3s S_used=%-4s N_eff=%-10s DSR=%-10s ho_t=%-10s -> %s"
              % (name, ne.get("status"), ne.get("K"), ne.get("S_used"),
                 ("%.4f" % ne["n_eff"]) if ne.get("n_eff") is not None else "-",
                 ("%.6f" % v["dsr_v3"]["dsr"]) if v.get("dsr_v3", {}).get("status") == "ok" else "-",
                 ("%.6f" % v["holdout"]["ho_t"]) if v.get("holdout", {}).get("status") == "ok" else "-",
                 v.get("decide")))


if __name__ == "__main__":
    main()
