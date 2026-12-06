"""(6) Weekly literature scout: web search for recent crypto cross-sectional factor research ->
testable hypotheses mapped to our ingredient families. Only generic search terms leave the server."""
from __future__ import annotations

from lab.ai import cli, common

PROMPT = """Search the web (arXiv, SSRN, journals) for research from 2023-2026 on cross-sectional return
predictability in cryptocurrencies and perpetual futures: factors from funding rates, open interest,
basis/premium, liquidations, order flow / taker imbalance, illiquidity, volatility, lottery/MAX,
momentum/reversal, on-chain-free market data. Find 8-12 relevant papers (prefer ones with out-of-sample
or transaction-cost evidence). Then write in Korean:

## 논문 목록
For each: title, year, link, 핵심 결과 (1-2 lines), 비용·표본 밖 증거 여부.

## 우리 재료로 시험할 가설
Our daily ingredient families: illiquidity (amihud, kyle, size, turnover), open interest (oi_turn,
oi_chg, delev), carry (funding, premium), flow (taker imbalance, VPIN, big trades, absorption),
volatility (vol, range, skew, max/min return), momentum/residual, beta.
List 6-10 hypotheses, each: 아이디어 · 근거 논문 · 수식 스케치 (in words) · 예상 방향 · 위험(왜 실패할 수 있나).

Be factual; if unsure whether a paper exists, leave it out. Do not invent links.
"""


def run(dry: bool = False) -> str:
    txt = cli.ask(PROMPT, tools=("WebSearch", "WebFetch"), timeout=1500)
    day = common.now_kst().strftime("%Y%m%d")
    p = common.write_doc(f"AI_literature_{day}",
                         f"# AI 논문 정찰 {day}\n\n작성: lab.ai.literature · 모델 {cli.MODEL} · 웹 검색. "
                         f"링크는 열어서 확인 후 인용할 것.\n\n{txt}\n")
    common.post("note", f"연구실 AI 논문 정찰: 가설 목록 갱신 — 문서 docs/{p.name}", dry)
    return str(p)
