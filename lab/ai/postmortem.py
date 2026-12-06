"""(5) Weekly forward-paper post-mortem of the old system's 1d books (read-only) + LLM analysis.

H2 RULE (advisor review P0-2, 2026-12-06): the forward paper period lies inside the old system's
sealed H2 region, so it must never become a search input.  The model therefore sees only the
lane-level totals (no per-island / layer / family / operator breakdown, no best/worst books) and
is asked to describe, not to propose search hypotheses.  The breakdown tables stay in the document
for the owner, stamped "H2 — not a search input".

Numbers are computed here (no model arithmetic): per-book cumulative net, the equal-weight book of
all promoted books, gross / funding / cost split, by island, by judging layer, by family signature
(amihud and oi_turn both in the formula), by age, and the portfolio's daily correlation and beta to
BTC.  The model only explains and proposes hypotheses.
"""
from __future__ import annotations

import collections
import json

import numpy as np
import pandas as pd

from lab.ai import cli, common

FAM = ("amihud", "oi_turn")
LAYER_T = (("E-1 이전", 0), ("E-1", 1796216640), ("E-2", 1796346608), ("E-3", 1796447400), ("E-4", 1796456128),
           ("E-6", 1796539214))


def _layer(ts):
    name = LAYER_T[0][0]
    for nm, t in LAYER_T:
        if ts is not None and ts >= t:
            name = nm
    return name


def _btc_daily() -> pd.Series:
    d = pd.read_parquet("/opt/v133_evo/data/hist/kline_60/BTCUSDT.parquet", columns=["ts", "close"])
    s = pd.Series(d["close"].to_numpy(float), index=pd.to_datetime(d["ts"], unit="ms", utc=True))
    s = s.resample("1D").last().dropna()
    return s.pct_change().dropna()


def compute(lane: str = "1d") -> dict:
    con = common.ro()
    try:
        meta = {k: (isl, st, gts, g, op) for k, isl, st, gts, g, op in con.execute(
            "SELECT key, island, status, gated_ts, genome, op FROM genomes WHERE lane=? AND paper=1", (lane,))}
        rows = con.execute("SELECT key, ts, net, gross, fund, cost FROM paper").fetchall()
    finally:
        con.close()
    by = collections.defaultdict(list)
    for k, ts, net, gr, fu, co in rows:
        if k in meta and meta[k][1] == "promoted":
            by[k].append((ts, net, gr, fu, co))
    if not by:
        return {"books": 0}
    books = []
    for k, v in by.items():
        v.sort()
        a = np.array([x[1:] for x in v], float)
        isl, _st, gts, g, op = meta[k]
        fam = all(f'"{f}"' in (g or "") for f in FAM)
        books.append({"key": k, "island": isl, "layer": _layer(gts), "fam": fam, "op": op, "days": len(v),
                      "cum": float(np.prod(1 + a[:, 0]) - 1), "gross": float(a[:, 1].sum()),
                      "fund": float(a[:, 2].sum()), "cost": float(a[:, 3].sum())})
    bt = collections.defaultdict(list)
    for k, v in by.items():
        for ts, net, *_ in v:
            bt[ts].append(net)
    ts = sorted(bt)
    port = pd.Series([float(np.mean(bt[t])) for t in ts],
                     index=pd.to_datetime(ts, unit="ms", utc=True).normalize())
    port = port.groupby(level=0).sum()
    eq = (1 + port).cumprod()
    btc = _btc_daily()
    j = pd.concat([port, btc], axis=1, join="inner").dropna()
    corr = float(j.iloc[:, 0].corr(j.iloc[:, 1])) if len(j) >= 5 else None
    beta = float(np.polyfit(j.iloc[:, 1], j.iloc[:, 0], 1)[0]) if len(j) >= 5 else None
    df = pd.DataFrame(books)

    def grp(col):
        g = df.groupby(col).agg(n=("cum", "size"), median_cum=("cum", "median"),
                                win=("cum", lambda x: float((x > 0).mean())),
                                gross=("gross", "mean"), fund=("fund", "mean"), cost=("cost", "mean"))
        return {str(i): {k: (round(float(v), 5) if isinstance(v, float) else int(v)) for k, v in r.items()}
                for i, r in g.iterrows()}

    df["age"] = pd.cut(df["days"], [0, 3, 7, 14, 10_000], labels=["1-3d", "4-7d", "8-14d", "15d+"])
    return {"books": len(books), "days": len(port), "first": str(port.index[0].date()),
            "last": str(port.index[-1].date()), "ew_cum": float(eq.iloc[-1] - 1),
            "ew_mdd": float((eq / eq.cummax() - 1).min()), "ew_last7": float((1 + port.iloc[-7:]).prod() - 1),
            "btc_corr": corr, "btc_beta": beta, "btc_days": len(j),
            "split_mean": {"gross": float(df["gross"].mean()), "fund": float(df["fund"].mean()),
                           "cost": float(df["cost"].mean())},
            "by_island": grp("island"), "by_layer": grp("layer"), "by_family": grp("fam"),
            "by_op": grp("op"), "by_age": grp("age"),
            "best": df.nlargest(5, "cum")[["key", "island", "layer", "days", "cum"]].to_dict("records"),
            "worst": df.nsmallest(5, "cum")[["key", "island", "layer", "days", "cum"]].to_dict("records")}


PROMPT = """You are a quantitative research analyst. Below are lane-level totals of the forward paper-trading
results (costs included, simulated) of daily cross-sectional long-short crypto books that an
evolutionary search promoted after a statistical gate. All numbers are exact; do not recompute them.
This record is the final out-of-sample test: it must NOT be used to steer the search, so do not
propose search changes, ingredients or rules. Write in Korean, concise, for the project owner:
1. 현황 설명 (3-5 bullets): is there evidence of edge or is it noise at this sample size? share of
   gross vs funding vs cost, market beta.
2. 표본의 한계: what can NOT be concluded yet (days, correlation between books, how many days until a
   meaningful read).
3. 하지 말아야 할 것: reactions that would amount to fitting this record.

DATA:
{data}
"""

LLM_KEYS = ("books", "days", "first", "last", "ew_cum", "ew_mdd", "ew_last7", "btc_corr", "btc_beta",
            "btc_days", "split_mean")


def run(dry: bool = False) -> str:
    data = compute()
    seen = {k: data.get(k) for k in LLM_KEYS}                 # totals only (H2 rule)
    txt = cli.ask(PROMPT.format(data=json.dumps(seen, ensure_ascii=False, default=str)), timeout=900)
    day = common.now_kst().strftime("%Y%m%d")
    body = (f"# AI 전진 기록 사후 분석 {day} (예비)\n\n작성: lab.ai.postmortem · 모델 {cli.MODEL} · "
            f"자료: 옛 시스템 1d 승격 북 페이퍼 원장(읽기 전용) — 수치는 코드가 계산, 해석만 LLM.\n\n"
            f"> **H2(봉인 구간) 기록 — 탐색 입력으로 쓰지 않는다.** 아래 분해 표는 사람이 보는 용도이며, "
            f"LLM 에는 레인 전체 합계만 보냈다. 이 문서를 근거로 재료·규칙·탐색을 바꾸지 않는다.\n\n"
            f"## 수치 요약\n\n```json\n{json.dumps(data, ensure_ascii=False, indent=1, default=str)[:6000]}\n```\n\n"
            f"## LLM 분석\n\n{txt}\n")
    p = common.write_doc(f"AI_postmortem_{day}", body)
    common.post("note", f"연구실 AI 사후 분석(예비): 1d 승격 북 {data.get('books')}개 · 동일비중 누적 "
                f"{data.get('ew_cum', 0) * 100:+.2f}% · BTC 상관 {data.get('btc_corr')} — 문서 docs/{p.name}", dry)
    return str(p)
