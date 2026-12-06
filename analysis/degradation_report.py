"""v3ind 게이트 열화비(degradation) 보고 — 12-15 판정용, 읽기 전용.

무엇: 선택 단계에서 고른 책의 **선택 SR** 과 게이트가 본 **홀드아웃 SR(ho_sr)** 이 얼마나
벌어지는지를 분포로 남긴다. 12-15 의사결정(터미널·패널·게이트 유지)에 쓰는 입력이므로
입력 행을 그대로 저장해 sha256 을 남기고, 재계산은 같은 동결 입력으로만 한다.

고정 규칙 (2026-11-21 09:00 토론 §2, 사용자 승인 A · Opus 2차 지적 반영)
  * 모집단 ``db/mh_v3_ind.sqlite`` 의 ``gate_log`` 중 ``stage='cycle'`` 이고 ``ho_sr`` 이 있는 행,
    ``ts < --asof`` (기본 2026-12-14 23:59:59 KST).
  * 지표: ``ho_sr − sr``(차이), ``ho_sr / sr``(비율, ``sr > 0`` 만), ``ho_sr > 0`` 비율.
    ``sr`` 은 ``genomes.sr``(선택 단계 SR), ``ho_sr`` 은 ``gate_log.ho_sr``.
  * CI: **사본 군집** 단위 부트스트랩. 군집은 ``elite_returns`` 의 일별 수익 스트림 상관
    (공통 구간 |ρ| ≥ 0.90, 게이트 dedup 과 같은 컷)으로 single-linkage 묶음을 만든다 —
    ``gate_log.dup_of`` 는 탈락행에만 채워져 게이트 통과 북에서는 비어 있기 때문(Opus 2차 실측).
    ``dup_of`` 로 이어진 책도 같은 군집으로 합친다.
    통계량은 **재표집한 군집들의 모든 거래를 합친 중앙값** — 점추정(전체 중앙값)과 같은 통계량이다.
  * H2 미열람 확인: 모든 행의 ``detail.h2_bars`` 가 0 보다 커야 한다.

  python analysis/degradation_report.py                      # 12-14 컷, 보고서 작성
  python analysis/degradation_report.py --asof 2026-11-21T09:50:00+09:00 --no-write   # 배관 점검
"""
import argparse
import hashlib
import json
import os
import sqlite3
import zlib
from datetime import datetime, timedelta, timezone

import numpy as np

BASE = os.environ.get("V133_BASE", "/opt/v133_evo")
DB = "file:%s/db/mh_v3_ind.sqlite?mode=ro" % BASE
REPORTS = os.path.join(BASE, "reports")
KST = timezone(timedelta(hours=9))
ASOF_DEFAULT = "2026-12-14T23:59:59+09:00"
REPS = 10000
SEED = 20261121
ALPHA = 0.05
COPY_RHO = 0.90            # 게이트 dedup 과 같은 사본 컷
MIN_OVERLAP = 20           # 상관을 재려면 최소 이만큼의 겹치는 봉


def load(cut_s):
    con = sqlite3.connect(DB, uri=True)
    q = ("SELECT l.id, l.key, l.ts, l.verdict, l.ho_sr, l.dup_of, l.detail, g.sr, g.island, g.lane "
         "FROM gate_log l LEFT JOIN genomes g ON g.key = l.key "
         "WHERE l.stage = 'cycle' AND l.ho_sr IS NOT NULL AND l.ts < ? ORDER BY l.ts, l.id")
    rows = []
    for r in con.execute(q, (cut_s,)):
        detail = {}
        try:
            detail = json.loads(r[6] or "{}")
        except Exception:  # noqa: BLE001
            pass
        rows.append({"id": r[0], "key": r[1], "ts": r[2], "verdict": r[3], "ho_sr": float(r[4]),
                     "dup_of": r[5], "sr": (float(r[7]) if r[7] is not None else None),
                     "island": r[8], "lane": r[9],
                     "h2_bars": int(detail.get("h2_bars") or 0)})
    series = {}
    keys = [r["key"] for r in rows]
    if keys:
        for k, lo, _hi, blob in con.execute(
                "SELECT key, lo, hi, series FROM elite_returns WHERE key IN (%s)"
                % ",".join("?" * len(keys)), keys):
            try:
                series[k] = (int(lo), np.frombuffer(zlib.decompress(blob), np.float32).astype(np.float64))
            except Exception:  # noqa: BLE001
                pass
    con.close()
    return rows, series


def _corr(a, b):
    lo = max(a[0], b[0])
    hi = min(a[0] + len(a[1]), b[0] + len(b[1]))
    if hi - lo < MIN_OVERLAP:
        return None
    x = a[1][lo - a[0]:hi - a[0]]
    y = b[1][lo - b[0]:hi - b[0]]
    if x.std() <= 0 or y.std() <= 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def clusters(rows, series):
    """single-linkage: |ρ| >= COPY_RHO 또는 dup_of 연결이면 같은 군집."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    keys = [r["key"] for r in rows]
    for k in keys:
        find(k)
    for r in rows:
        if r["dup_of"]:
            union(r["dup_of"], r["key"])
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            if ka in series and kb in series:
                rho = _corr(series[ka], series[kb])
                if rho is not None and abs(rho) >= COPY_RHO:
                    union(ka, kb)
    groups = {}
    for r in rows:
        groups.setdefault(find(r["key"]), []).append(r)
    return list(groups.values())


def boot_median_clusters(groups, reps=REPS, seed=SEED, alpha=ALPHA):
    """군집을 복원추출하고, 뽑힌 군집들의 **모든 행**을 합친 중앙값의 분포."""
    rng = np.random.default_rng(seed)
    vals = np.array([r["ho_sr"] - r["sr"] for g in groups for r in g], dtype=float)
    if len(groups) < 3:
        return None
    stats = np.empty(reps, dtype=float)
    for i in range(reps):
        pick = rng.integers(0, len(groups), size=len(groups))
        sel = np.concatenate([[r["ho_sr"] - r["sr"] for r in groups[j]] for j in pick])
        stats[i] = np.median(sel)
    return {"point": float(np.median(vals)), "reps": reps, "seed": seed,
            "ci": [float(np.percentile(stats, 100 * alpha / 2)),
                   float(np.percentile(stats, 100 * (1 - alpha / 2)))],
            "alpha": alpha, "clusters": len(groups), "statistic": "median over resampled clusters' rows"}


def boot_ratio_clusters(groups, reps=REPS, seed=SEED, alpha=ALPHA):
    use = [g for g in groups if any(r["sr"] > 0 for r in g)]
    if len(use) < 3:
        return None
    rng = np.random.default_rng(seed)
    stats = np.empty(reps, dtype=float)
    for i in range(reps):
        pick = rng.integers(0, len(use), size=len(use))
        sel = np.concatenate([[r["ho_sr"] / r["sr"] for r in use[j] if r["sr"] > 0] for j in pick])
        stats[i] = np.median(sel)
    point = float(np.median([r["ho_sr"] / r["sr"] for g in use for r in g if r["sr"] > 0]))
    return {"point": point, "ci": [float(np.percentile(stats, 100 * alpha / 2)),
                                   float(np.percentile(stats, 100 * (1 - alpha / 2)))],
            "clusters": len(use), "dropped_clusters_no_positive_sr": len(groups) - len(use)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=ASOF_DEFAULT)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    cut_s = int(datetime.fromisoformat(a.asof).timestamp())
    rows, series = load(cut_s)
    usable = [r for r in rows if r["sr"] is not None]
    if not usable:
        print("no gated rows before", a.asof)
        return
    groups = clusters(usable, series)
    multi = sum(1 for g in groups if len(g) > 1)
    by_lane = {}
    for r in usable:
        by_lane.setdefault(r["lane"] or "?", []).append(r)
    report = {
        "kind": "degradation_report", "generated_at": datetime.now(KST).isoformat(),
        "asof": a.asof, "source_db": DB.replace("file:", "").replace("?mode=ro", ""),
        "n_gate_rows": len(rows), "n_usable": len(usable), "n_clusters": len(groups),
        "n_multi_clusters": multi,
        "cluster_rule": "single-linkage |rho|>=%.2f on elite_returns (common bars>=%d) or dup_of"
                        % (COPY_RHO, MIN_OVERLAP),
        "n_with_series": sum(1 for r in usable if r["key"] in series),
        "median_diff": round(float(np.median([r["ho_sr"] - r["sr"] for r in usable])), 3),
        "share_ho_pos": round(float(np.mean([r["ho_sr"] > 0 for r in usable])), 3),
        "diff_boot": boot_median_clusters(groups),
        "ratio_boot": boot_ratio_clusters(groups),
        "by_lane": {k: {"n": len(v), "median_diff": round(float(np.median([x["ho_sr"] - x["sr"] for x in v])), 3),
                        "share_ho_pos": round(float(np.mean([x["ho_sr"] > 0 for x in v])), 3)}
                    for k, v in sorted(by_lane.items())},
        "h2_check": {"min_h2_bars": min(r["h2_bars"] for r in usable),
                     "rows_without_h2_exclusion": [r["key"] for r in usable if r["h2_bars"] <= 0]},
        "rules": {"population": "gate_log stage='cycle' with ho_sr, ts < asof",
                  "sr": "genomes.sr (selection stage)", "ho_sr": "gate_log.ho_sr"},
        "cluster_note": ("all books are singletons: no |rho|>=%.2f pair and no dup_of link — "
                         "the CI is then a book-level bootstrap" % COPY_RHO) if multi == 0 else None,
    }
    cid = {r["key"]: i for i, g in enumerate(groups) for r in g}
    frozen = [{"key": r["key"], "ts": r["ts"], "verdict": r["verdict"], "sr": r["sr"],
               "ho_sr": r["ho_sr"], "dup_of": r["dup_of"], "lane": r["lane"],
               "h2_bars": r["h2_bars"], "cluster": cid.get(r["key"])} for r in rows]
    payload = json.dumps(frozen, ensure_ascii=False, sort_keys=True).encode()
    report["input_sha256"] = hashlib.sha256(payload).hexdigest()   # 동결 파일 바이트 그대로
    print(json.dumps({k: report[k] for k in ("asof", "n_usable", "n_clusters", "n_multi_clusters",
                                             "median_diff", "share_ho_pos", "input_sha256")},
                     ensure_ascii=False, indent=1))
    if report["diff_boot"]:
        print("diff CI", report["diff_boot"]["ci"])
    if a.no_write:
        print("no-write: report not saved")
        return
    tag = datetime.fromisoformat(a.asof).strftime("%Y%m%d")
    os.makedirs(REPORTS, exist_ok=True)
    inp = os.path.join(REPORTS, "degradation_%s_input.json" % tag)
    with open(inp, "wb") as f:          # 해시한 바이트와 같은 바이트를 쓴다
        f.write(payload)
    report["input_file"] = os.path.basename(inp)
    p = os.path.join(REPORTS, "degradation_%s.json" % tag)
    json.dump(report, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    md = p.replace(".json", ".md")
    db_ = report["diff_boot"]
    rb = report["ratio_boot"]
    L = ["# v3ind 게이트 열화비 — 입력 %s 컷" % a.asof, "",
         "%d행 · 군집 %d(다자 군집 %d) · ho_sr−sr 중앙 **%+.3f** %s · ho_sr>0 %.1f%%"
         % (report["n_usable"], report["n_clusters"], multi, report["median_diff"],
            ("(군집 부트스트랩 95%% CI [%+.2f, %+.2f])" % tuple(db_["ci"])) if db_ else "",
            100 * report["share_ho_pos"]),
         ("비율(ho_sr/sr) 중앙 %+.3f, 95%% CI [%+.2f, %+.2f]" % (rb["point"], rb["ci"][0], rb["ci"][1]))
         if rb else "비율: 표본 부족", "",
         "| 레인 | n | ho_sr−sr 중앙 | ho_sr>0 |", "|---|---|---|---|"]
    for k, v in report["by_lane"].items():
        L.append("| %s | %d | %+.3f | %.0f%% |" % (k, v["n"], v["median_diff"], 100 * v["share_ho_pos"]))
    L += ["", "군집 규칙: %s (수익 스트림 보유 %d/%d)."
          % (report["cluster_rule"], report["n_with_series"], report["n_usable"]),
          "H2 미열람: `detail.h2_bars` 최소 %d (0인 행 %d개). 입력 파일 `%s`, sha256 `%s`."
          % (report["h2_check"]["min_h2_bars"],
             len(report["h2_check"]["rows_without_h2_exclusion"]),
             report["input_file"], report["input_sha256"]), "",
          "이 값은 게이트가 이미 본 홀드아웃의 사후 통계다 — 새 선택 규칙을 여기서 고르지 않는다."]
    if report["cluster_note"]:
        L.append("주의: " + report["cluster_note"])
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("->", p, md, inp)


if __name__ == "__main__":
    main()
