"""Weekly performance PDF of the old system's forward paper books (read-only). Run by lab.ai.report:
    tools/report/venv/bin/python make_pdf.py <font dir> <out.pdf>
All numbers are paper results after costs and preliminary."""
import sqlite3, collections, datetime as dt, json, sys, os, tempfile, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

FONT, OUT = sys.argv[1], sys.argv[2]
S = tempfile.mkdtemp(prefix="lab_pdf_")
os.makedirs(f"{S}/pdf", exist_ok=True)
FR, FB = f"{FONT}/NanumGothic-Regular.ttf", f"{FONT}/NanumGothic-Bold.ttf"
fm.fontManager.addfont(FR); fm.fontManager.addfont(FB)
plt.rcParams.update({"font.family": fm.FontProperties(fname=FR).get_name(), "axes.unicode_minus": False,
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
pdfmetrics.registerFont(TTFont("NG", FR)); pdfmetrics.registerFont(TTFont("NGB", FB))
KST = dt.timezone(dt.timedelta(hours=9))
now = dt.datetime.now(KST)

con = sqlite3.connect("file:/opt/v133_evo/db/mh_v2.sqlite?mode=ro", uri=True)
meta = {k: (l, s, i) for k, l, s, i in con.execute("select key,lane,status,island from genomes where paper=1")}
by = collections.defaultdict(list)
for k, ts, n in con.execute("select key,ts,net from paper"):
    if k in meta: by[k].append((ts, n))
for k in by: by[k].sort()

def lane_stats(L):
    act = [k for k in by if meta[k][0] == L and meta[k][1] == "promoted"]
    bt = collections.defaultdict(list)
    for k in act:
        for ts, n in by[k]: bt[ts].append(n)
    ts = sorted(bt); pr = np.array([np.mean(bt[t]) for t in ts]); nb = np.array([len(bt[t]) for t in ts])
    eq = np.cumprod(1 + pr); mdd = (eq / np.maximum.accumulate(eq) - 1).min()
    cum = np.array([np.prod(1 + np.array([n for _, n in by[k]])) - 1 for k in act])
    bars = np.array([len(by[k]) for k in act])
    t7 = np.array(ts) > ts[-1] - 7 * 86400000
    return dict(L=L, act=act, ts=ts, pr=pr, nb=nb, eq=eq, mdd=mdd, cum=cum, bars=bars,
                r7=np.prod(1 + pr[t7]) - 1, hit=np.mean(pr > 0))
LS = {L: lane_stats(L) for L in ("1d", "4h", "1h")}
d1 = LS["1d"]
kdate = lambda ms: dt.datetime.fromtimestamp(ms / 1000, KST)

# ---- charts
C = {"1d": "#2a6fdb", "4h": "#d9822b", "1h": "#3a9a5b"}
def save(fig, name):
    p = f"{S}/pdf/{name}.png"; fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); return p

fig, ax = plt.subplots(figsize=(7.2, 3.0))
for L, s in LS.items():
    ax.plot([kdate(t) for t in s["ts"]], (s["eq"] - 1) * 100, color=C[L], lw=1.8, label=f"{L} ({len(s['act'])}개 북)")
ax.axhline(0, color="#888", lw=0.8); ax.set_ylabel("누적 수익률 (%)"); ax.legend(frameon=False, loc="lower left")
ax.set_title("레인별 동일비중 포트폴리오 누적 (비용 차감, 페이퍼)", loc="left", fontsize=10)
fig.autofmt_xdate(); p_curve = save(fig, "curve")

fig, ax = plt.subplots(figsize=(7.2, 1.9))
ax.bar([kdate(t) for t in d1["ts"]], d1["nb"], width=0.7, color=C["1d"], alpha=0.75)
ax.set_ylabel("기록 있는 북 수"); ax.set_title("1d: 날짜별 실제로 기록이 있는 북 수 (대부분 최근 승격)", loc="left", fontsize=10)
fig.autofmt_xdate(); p_nb = save(fig, "nbooks")

fig, ax = plt.subplots(figsize=(7.2, 2.6))
ax.hist(d1["cum"] * 100, bins=40, color=C["1d"], alpha=0.85)
ax.axvline(0, color="#333", lw=0.9); ax.axvline(np.median(d1["cum"]) * 100, color="#c0392b", lw=1.2, ls="--", label=f"중앙값 {np.median(d1['cum'])*100:.2f}%")
ax.set_xlabel("북별 누적 수익률 (%)"); ax.set_ylabel("북 수"); ax.legend(frameon=False)
ax.set_title("1d: 승격 북 191개의 누적 수익률 분포", loc="left", fontsize=10); p_hist = save(fig, "hist")

buckets = [(1, 3), (4, 7), (8, 16)]
brow = []
for lo, hi in buckets:
    sel = (d1["bars"] >= lo) & (d1["bars"] <= hi); c = d1["cum"][sel]
    brow.append((f"{lo}~{hi}일", int(sel.sum()), np.median(c) * 100, np.mean(c > 0) * 100))
fig, ax = plt.subplots(figsize=(7.2, 2.3))
xs = [b[0] for b in brow]; ys = [b[2] for b in brow]
ax.bar(xs, ys, color=["#c0392b" if y < 0 else "#3a9a5b" for y in ys], width=0.5)
for x, y, b in zip(xs, ys, brow): ax.text(x, (y + 0.08) if y >= 0 else 0.08, f"{y:+.2f}%  (n={b[1]}, 수익 {b[3]:.0f}%)", ha="center", fontsize=8)
ax.axhline(0, color="#888", lw=0.8); ax.set_ylabel("누적 중앙값 (%)"); ax.set_ylim(min(ys) - 0.3, max(ys) + 0.6)
ax.set_title("1d: 추적 기간별 북 누적 수익률 중앙값", loc="left", fontsize=10); p_age = save(fig, "age")

E6_T0 = 1796539214
ops6 = {}
for op, st_, fid in con.execute("SELECT op, status, fidelity FROM genomes WHERE lane='1d' AND created_ts>=?", (E6_T0,)):
    o = ops6.setdefault(op or "?", [0, 0, 0])
    o[0] += 1; o[1] += fid == 2; o[2] += st_ in ("elite", "promoted")
isl = collections.defaultdict(list)
for k, c in zip(d1["act"], d1["cum"]): isl[meta[k][2] or "?"].append(c)
irow = sorted(((i, len(v), np.median(v) * 100, np.mean(np.array(v) > 0) * 100) for i, v in isl.items()), key=lambda r: -r[1])

# ---- lab search
lab = [("코인", "기본", "1,433만", "6.72", "5.10"), ("코인", "넓은 재료", "1,041만", "6.32", "5.31"),
       ("코인", "더 넓은 재료", "259만", "없음", "5.45"), ("코인", "새 재료", "916만", "없음", "5.25"),
       ("미국", "기본", "10.9만", "5.50", "3.91"), ("미국", "장기", "40.2만", "7.05", "3.74"),
       ("미국", "넓은 종목", "11.2만", "없음", "4.34")]

# ---- PDF
st = lambda n, **k: ParagraphStyle(n, fontName=k.pop("f", "NG"), leading=k.pop("ld", 15), **k)
H1, H2, P, SM = st("h1", f="NGB", fontSize=17, ld=22, spaceAfter=4), st("h2", f="NGB", fontSize=12.5, ld=17, spaceBefore=10, spaceAfter=5), st("p", fontSize=9.6), st("s", fontSize=8, ld=11, textColor=colors.HexColor("#555"))
def tbl(rows, widths, hl=None):
    t = Table(rows, colWidths=[w * mm for w in widths])
    sty = [("FONT", (0, 0), (-1, -1), "NG", 9), ("FONT", (0, 0), (-1, 0), "NGB", 9),
           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#99a")),
           ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#ccd")), ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if hl: sty += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fff6dc")) for r in hl]
    t.setStyle(TableStyle(sty)); return t
img = lambda p, w=170: Image(p, width=w * mm, height=w * mm * (lambda a: a[1] / a[0])(plt.imread(p).shape[1::-1]))
pct = lambda x: f"{x*100:+.2f}%"

E1 = []
E1 += [Paragraph("V133 성과 보고 (예비)", H1),
       Paragraph(f"작성 {now:%Y-%m-%d %H:%M} KST · 자동 주간 보고(lab.ai.report) · 기준: 옛 시스템 전진 페이퍼 원장(mh_v2) 읽기 전용 · 모든 수치는 비용 차감 후 가상 매매", SM), Spacer(1, 6)]
box = Table([[Paragraph("<b>한 줄 결론</b> — 아직 이기고 있는 엔진은 없고, 판단하기엔 기록이 너무 짧습니다. "
                        f"주 엔진 1d는 동일비중 누적 <b>{pct(d1['eq'][-1]-1)}</b>(거의 제자리), 4h는 <b>{pct(LS['4h']['eq'][-1]-1)}</b>, "
                        "연구실 대량 탐색은 통계 관문 통과 0개입니다. 첫 공식 판정은 12-25(전진 감시)입니다.", P)]],
            colWidths=[170 * mm])
box.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f6fb")), ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#9bb")),
                         ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
E1 += [box, Paragraph("1. 레인별 전진 페이퍼 요약", H2)]
rows = [["레인", "추적 북", "기간(KST)", "누적", "최대 낙폭", "최근 7일", "수익 북 비율", "북 중앙값"]]
for L in ("1d", "4h", "1h"):
    s = LS[L]
    rows.append([L + (" (주 엔진)" if L == "1d" else " (11-27 기록 멈춤)" if L == "1h" else ""), len(s["act"]),
                 f"{kdate(s['ts'][0]):%m-%d}~{kdate(s['ts'][-1]):%m-%d}", pct(s["eq"][-1] - 1), f"{s['mdd']*100:.2f}%",
                 pct(s["r7"]), f"{np.mean(s['cum']>0)*100:.0f}%", pct(np.median(s["cum"]))])
E1 += [tbl(rows, [34, 15, 25, 18, 18, 18, 22, 20], hl=[1]), Spacer(1, 3),
       Paragraph("누적·낙폭은 추적 중인 승격 북 전체를 같은 비중으로 들었다고 가정한 값입니다. 북은 승격 시점부터 기록이 시작되므로 날짜마다 포함되는 북 수가 다릅니다.", SM),
       Spacer(1, 4), img(p_curve)]
E1 += [Paragraph("2. 주 엔진 1d 상세", H2),
       Paragraph(f"승격 북 {len(d1['act'])}개 중 대부분이 12-05 재료 추가·다양화(Phase 1) 이후 승격되어 북별 기록 중앙값이 {int(np.median(d1['bars']))}일입니다. 아래 막대처럼 기록이 있는 북 수가 최근에야 크게 늘었습니다.", P),
       Spacer(1, 3), img(p_nb), img(p_hist), img(p_age)]
rows = [["추적 기간", "북 수", "누적 중앙값", "수익 북 비율"]] + [[b[0], b[1], f"{b[2]:+.2f}%", f"{b[3]:.0f}%"] for b in brow]
E1 += [tbl(rows, [40, 25, 35, 35], hl=[3]), Spacer(1, 3),
       Paragraph("가장 오래 추적한 65개는 소폭 플러스이지만, 1d에서 8~16일은 거래일 8~16번에 불과하고 북끼리 상관도 높아 운과 실력을 아직 구분할 수 없습니다.", P)]
rows = [["재료 계열(섬)", "북 수", "누적 중앙값", "수익 북 비율"]] + [[r[0], r[1], f"{r[2]:+.2f}%", f"{r[3]:.0f}%"] for r in irow]
E1 += [KeepTogether([Paragraph("재료 계열별", st("h3", f="NGB", fontSize=10.5, spaceBefore=6, spaceAfter=3)), tbl(rows, [40, 25, 35, 35])])]
OPKO = {"rand": "무작위", "mut": "변이", "cx": "교배", "mig": "이주", "seed": "씨앗", "cma": "CMA-ES", "gram": "문법 틀",
        "mcts": "MCTS", "llm": "LLM", "llmfix": "LLM 수리"}
if ops6:
    rows = [["연산자", "1단계 평가", "정밀 평가", "엘리트(현재)", "수율"]] + [
        [OPKO.get(k, k), f"{v[0]:,}", f"{v[1]:,}", v[2], f"{100.0 * v[2] / max(1, v[0]):.2f}%"]
        for k, v in sorted(ops6.items(), key=lambda kv: -kv[1][0])]
    E1 += [KeepTogether([Paragraph("2-1. E-6 이후 연산자별 엘리트 수율", H2), tbl(rows, [32, 30, 30, 32, 26]), Spacer(1, 3),
                         Paragraph("E-6(12-06 15:40~) 이후 만들어진 1d 후보. 엘리트는 지금 엘리트·승격인 수라 강등되면 빠진다.", SM)])]
E1 += [KeepTogether([Paragraph("3. 연구실 대량 탐색 (12-05 운영자 결정으로 정지, 정지 시점 수치)", H2),
       tbl([["시장", "탐색", "누적 평가", "기준 t", "최고 시험 t"]] + [list(r) for r in lab], [22, 38, 30, 25, 30]), Spacer(1, 3),
       Paragraph("정식 백테스트로 확인한 통과 0개. '없음'은 기준이 계산되지 않아 어떤 후보도 통과할 수 없는 상태입니다. 원장 시도 수: 코인 약 3,650만, 미국 약 220만. 원장 기록 번호 빠짐 0, 봉인 구간 읽기 0.", SM)])]
E1 += [Paragraph("4. 해석과 다음 일정", H2)]
for t in ["1d가 거의 제자리, 4h가 손실 — 과거 자료로 고른 전략이 실전에서 통한다는 증거는 아직 없습니다.",
          "1d 북은 대부분 며칠 되지 않아 이 숫자는 성과라기보다 출발점입니다. 중간 성과를 보고 손대면 그 자체가 과최적화이므로 정해 둔 날짜까지 그대로 둡니다.",
          "12-06부터 E-6(Phase 2~4: NSGA-II·ALPS·CMA-ES·문법·MCTS·LLM 변이)이 켜져 있다. 새 연산자의 기여는 2-1 표의 수율로 본다.",
          "판정은 정해 둔 날짜(코인 생존 후보 12-15, 전진 감시 첫 판정 12-25)와 사전등록 기준으로만 한다."]:
    E1 += [Paragraph("• " + t, P), Spacer(1, 2)]
E1 += [Spacer(1, 6), Paragraph("비용 모델: 무기한 선물 편도 6.5bps, 현물 11bps, 펀딩 반영(옛 시스템 비용 상수, 약화 없음). 모든 결과는 예비이며 실거래 주문은 없습니다.", SM)]

def foot(c, d):
    c.saveState(); c.setFont("NG", 7.5); c.setFillColor(colors.HexColor("#777"))
    c.drawString(20 * mm, 10 * mm, "V133 성과 보고 · 예비 · 페이퍼 전용"); c.drawRightString(190 * mm, 10 * mm, str(d.page)); c.restoreState()
SimpleDocTemplate(OUT, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                  title="V133 성과 보고 (예비)").build(E1, onFirstPage=foot, onLaterPages=foot)
import shutil as _sh
_sh.rmtree(S, ignore_errors=True)
print("ok", OUT, json.dumps({L: round(float(LS[L]["eq"][-1] - 1) * 100, 2) for L in LS}))
