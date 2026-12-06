"""(4) Weekly new-ingredient proposals for the old system's 1d lane (specification only).

The model receives the raw panel fields and the existing ingredient names; it returns proposals
with an exact causal formula.  Nothing is added automatically: an accepted proposal still needs a
pre-registration, the look-ahead test of ``mh/test_lanes.py`` and a review, like the 12-05 wave.
"""
from __future__ import annotations

import re

from lab.ai import cli, common

SRC = "/opt/v133_evo/src/mh/feats_lane1d.py"


def existing() -> list[str]:
    txt = open(SRC, encoding="utf-8").read()
    names = sorted(set(re.findall(r'\(\s*"([a-z][a-z0-9_]+)"\s*,', txt)))
    return names


PROMPT = """You propose new daily cross-sectional ingredients (features) for a crypto perpetual-futures
factor search (~475 coins, daily bars, long-short books, ~6.5 bps per side + funding costs).

Raw fields available per coin and day (all known at the bar close): open, high, low, close, volume,
turnover (quote volume), funding rate (8h, aggregated daily), premium index, open interest, taker buy/
sell volume, trade-size buckets, liquidations (long/short notional), listing age, BTC returns.

Existing ingredient names (do not duplicate them or trivial window variants):
{names}

Write in Korean 8 proposals. For each:
- 이름 (snake_case), 계열, 경제적 근거 (2 lines), 정확한 계산식 (trailing windows only, rows <= t;
  give the formula unambiguously, e.g. "sum_{{i=0..41}} liq_long_t-i / mean OI over the same 42 days"),
- 예상 부호, 기존 재료와 예상 상관, 미래 정보 누출 위험 점검, 결측·상장 직후 처리.
Then a short ranking: which 3 to pre-register first and why.
"""


def run(dry: bool = False) -> str:
    names = existing()
    txt = cli.ask(PROMPT.format(names=", ".join(names)), timeout=900)
    day = common.now_kst().strftime("%Y%m%d")
    p = common.write_doc(f"AI_ingredients_{day}",
                         f"# AI 새 재료 제안 {day} (제안만 — 적용 안 됨)\n\n작성: lab.ai.ingredients · 모델 {cli.MODEL} · "
                         f"기존 재료 {len(names)}개 기준. 채택 시 사전등록·미래누출 시험·리뷰 후 추가.\n\n{txt}\n")
    common.post("note", f"연구실 AI 새 재료 제안 8건(적용 안 됨, 검토용) — 문서 docs/{p.name}", dry)
    return str(p)
