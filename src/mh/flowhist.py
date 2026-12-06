"""Bybit 공식 체결 아카이브 → 1시간 체결흐름 집계 (TERMS_V2 7피처의 원자료).

`public.bybit.com/trading/<SYM>/<SYM>YYYY-MM-DD.csv.gz` 는 수년치 일별 체결 프린트이고
전송이 싸다(서버 실측: 8 병렬 ~400 MB/s).  이 모듈은 하루치를 받아 **1시간 집계만 남기고
원본을 즉시 버린다**(디스크 +종목당 수 MB).

남기는 컬럼 (ts = 봉 **종료** ms, UTC 정시):
    ntr      체결 건수
    notional 명목 합 (grossValue)
    net      (매수 − 매도) 명목 합
    bign     직전 30일 p99 초과 체결의 건수      (큰 손 참여)
    bignet   직전 30일 p99 초과 체결의 순매수 명목
    vpin     봉 안 5m 구간별 |매수−매도|/V 의 평균
    kyle     그 날 5m 수익률을 5m 부호흐름에 회귀한 기울기 (그 날 마지막 봉에만 기록)
    big_thr  그 날 프린트 명목의 p99 (다음 날 임계값 — PIT)

PIT 규칙: 큰 손 임계값은 **전날** p99, 5m 회귀는 그 날 안에서만, 값은 봉 종료 시점에만 쓴다.
재개 가능: `_manifest.json` 에 종목별 커버 날짜 목록.  이미 있으면 다시 받지 않는다.

  python -m mh.flowhist --top 60 --since 2023-01-01 --workers 6 --budget-gb 300
  python -m mh.flowhist --symbols BTCUSDT,ETHUSDT --since 2026-11-01 --workers 2
"""
import argparse
import concurrent.futures as cf
import gzip
import io
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mh import mhconfig as C  # noqa: E402

URL = "https://public.bybit.com/trading/{s}/{s}{d}.csv.gz"
H_MS = 3_600_000
M5_MS = 300_000
UA = {"User-Agent": "v133-evo-research/1.0 (paper research)"}
STOP = False


def _on_term(*_a):
    global STOP
    STOP = True


def latest_day():
    """어제(UTC) — 오늘 파일은 아직 완결되지 않았다. 서버 TZ(KST)와 무관하게 UTC 로 센다."""
    return datetime.now(timezone.utc).date() - timedelta(days=1)


def fetch(sym, d, timeout=90):
    """-> (bytes | None, error | None).  404 는 정상(상장 전/해당일 없음)."""
    url = URL.format(s=sym, d=d.isoformat())
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read(), None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, "404"
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:  # noqa: BLE001
            time.sleep(1.5 * (attempt + 1))
            last = str(e)
    return None, "error"


def aggregate(raw, sym, d, big_thr=None):
    """하루치 체결 프린트 -> (1시간 집계 DataFrame, 그 날 p99)."""
    cols = ["timestamp", "side", "size", "price", "grossValue"]
    try:
        df = pd.read_csv(io.BytesIO(raw), compression="gzip", usecols=cols,
                         dtype={"timestamp": "float64", "side": "str", "size": "float64",
                                "price": "float64", "grossValue": "float64"})
    except Exception:  # noqa: BLE001 — 컬럼 구성이 다른 날: 필요한 것만 다시 읽는다
        try:
            full = pd.read_csv(io.BytesIO(raw), compression="gzip")
            keep = [c for c in cols if c in full.columns]
            df = full[keep]
        except Exception:  # noqa: BLE001
            return None, None
    if not len(df):
        return None, None
    tsf = df.timestamp.values.astype(np.float64)
    ts = (tsf * 1000.0 if np.nanmax(tsf) < 10 ** 11 else tsf).astype(np.int64)   # 초/ms 판별
    notional = df.grossValue.values.astype(np.float64) if "grossValue" in df else df.price.values * df.size.values
    bad = ~np.isfinite(notional) | (notional <= 0)
    if bad.any():
        notional = np.where(bad, df.price.values.astype(np.float64) * df.size.values.astype(np.float64),
                            notional)
    sgn = np.where(df.side.astype(str).str.lower().values == "buy", 1.0, -1.0)
    sign_notional = sgn * notional

    hour = ts // H_MS
    # 큰 손 임계값은 **미래를 보지 않는다**: 하루를 6시간 4버킷으로 나눠 버킷 k 의 임계값은
    # 그 앞 버킷들에서만 계산한 p99 (expanding).  첫 버킷은 전날 p99 가 있으면 그것을,
    # 없으면 그 버킷 자체의 p99 를 쓴다(하루 워밍업, 문서화된 예외).
    day_start = hour.min()
    bk = np.clip((hour - day_start) // 6, 0, 3).astype(np.int64)
    p99 = float(np.percentile(notional, 99)) if len(notional) > 100 else None
    # 큰손 임계값 정의(사전 등록·재현 가능): **그 날 안에서만** expanding p99.
    # 버킷 0(첫 6시간)은 그 날 첫 30분의 p99, 버킷 k>=1 은 앞 버킷들의 p99.
    # 날짜 순서(오름/내림)와 무관하게 같은 값이 나오고, 미래 프린트를 쓰지 않는다.
    # 첫 30분 프린트가 없으면 큰손으로 세지 않는다(thr=inf, 누출 없음).
    warm = notional[ts < (day_start * H_MS + 30 * 60_000)]
    thr0 = float(np.percentile(warm, 99)) if len(warm) > 20 else np.inf
    thr_arr = np.full(4, thr0 if not big_thr else float(big_thr), np.float64)
    for k in (1, 2, 3):
        prev = notional[bk < k]
        if len(prev) > 200:
            thr_arr[k] = float(np.percentile(prev, 99))
    big = notional >= thr_arr[bk]
    hour = ts // H_MS
    uh, inv = np.unique(hour, return_inverse=True)
    ntr = np.bincount(inv, minlength=len(uh)).astype(np.float64)
    vol = np.bincount(inv, weights=notional, minlength=len(uh))
    net = np.bincount(inv, weights=sign_notional, minlength=len(uh))
    bign = np.bincount(inv, weights=big.astype(np.float64), minlength=len(uh))
    bignet = np.bincount(inv, weights=np.where(big, sign_notional, 0.0), minlength=len(uh))

    # VPIN: 봉 안 5m 버킷별 |순흐름|/V 의 평균
    m5 = ts // M5_MS
    um, im5 = np.unique(m5, return_inverse=True)
    v5 = np.bincount(im5, weights=notional, minlength=len(um))
    n5 = np.abs(np.bincount(im5, weights=sign_notional, minlength=len(um)))
    p5 = np.bincount(im5, weights=df.price.values.astype(np.float64), minlength=len(um))
    c5 = np.bincount(im5, minlength=len(um)).astype(np.float64)
    px5 = np.where(c5 > 0, p5 / np.maximum(c5, 1), np.nan)       # 버킷 VWAP
    with np.errstate(invalid="ignore", divide="ignore"):
        vpin5 = np.where(v5 > 0, n5 / np.where(v5 > 0, v5, np.nan), np.nan)
    m5_hour = (um * M5_MS) // H_MS
    # 각 1h 에 속한 5m 버킷들의 vpin 평균
    hv = np.full(len(uh), np.nan)
    for j, h in enumerate(uh):
        sel = (m5_hour == h) & np.isfinite(vpin5)
        if sel.any():
            hv[j] = float(np.mean(vpin5[sel]))
    # kyle: 그 날 5m 수익률 ~ 5m 부호흐름 회귀 기울기
    day_flow = np.where(v5 > 0, np.bincount(im5, weights=sign_notional, minlength=len(um))
                        / np.where(v5 > 0, v5, np.nan), np.nan)
    with np.errstate(invalid="ignore"):
        ret5 = np.log(px5 / np.roll(px5, 1))
    ret5[0] = np.nan
    okk = np.isfinite(ret5) & np.isfinite(day_flow)
    kyle = None
    if okk.sum() >= 12 and np.std(day_flow[okk]) > 0:
        x = day_flow[okk] - day_flow[okk].mean()
        y = ret5[okk] - ret5[okk].mean()
        kyle = float((x * y).sum() / (x * x).sum())

    out = pd.DataFrame({"ts": (uh + 1) * H_MS, "ntr": ntr, "notional": vol, "net": net,
                        "bign": bign, "bignet": bignet, "vpin": hv,
                        "kyle": np.nan, "big_thr": np.nan})
    if kyle is not None:
        out.loc[out.index[-1], "kyle"] = kyle
    if p99 is not None:
        out.loc[out.index[0], "big_thr"] = p99
    return out, p99


def job(sym, d, big_thr=None):
    """한 (종목, 날짜) 작업: 다운로드부터 집계까지 워커 스레드 안에서 끝낸다."""
    raw, err = fetch(sym, d)
    if raw is None:
        return {"sym": sym, "day": d, "agg": None, "err": err, "bytes": 0}
    try:
        agg, p99 = aggregate(raw, sym, d, big_thr=big_thr)
    except Exception as e:  # noqa: BLE001
        return {"sym": sym, "day": d, "agg": None, "err": str(e)[:160], "bytes": len(raw)}
    if agg is None:
        return {"sym": sym, "day": d, "agg": None, "err": "empty", "bytes": len(raw)}
    return {"sym": sym, "day": d, "agg": agg, "err": None, "bytes": len(raw), "p99": p99}


def _load_manifest(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def _save_manifest(path, man):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _flush(frames, covered, out_dir, manifest_path, man):
    for sym, lst in frames.items():
        if not lst:
            continue
        new = pd.concat(lst, ignore_index=True)
        pth = os.path.join(out_dir, f"{sym}.parquet")
        if os.path.exists(pth):
            old = pd.read_parquet(pth)
            new = pd.concat([old, new], ignore_index=True)
        new = new.drop_duplicates(subset=["ts"], keep="last").sort_values("ts")
        # 원자적 쓰기: 타이머가 도는 동안 패널 빌더(mh-rr/paper)가 같은 파일을 읽는다.
        # 제자리 덮어쓰기는 반쯤 쓰인 parquet 를 읽혀 그 종목의 flow 를 NaN 으로 만든다.
        tmp = pth + ".tmp"
        new.to_parquet(tmp, index=False)
        os.replace(tmp, pth)
        lst.clear()
        man.setdefault(sym, {})["days"] = sorted(set(man.get(sym, {}).get("days", []) + covered.get(sym, [])))
        man[sym]["rows"] = int(len(new))
    covered.clear()
    _save_manifest(manifest_path, man)


def top_symbols(n, pit_since_ms=None):
    """상위 n종 — panel_4h 의 **최근 60일** liq_rank<60 상주율 순.

    전 기간 상주율로 뽑으면 2023년 시점의 표본이 2026년 유동성 정보로 선택된 것이 되어
    생존·선택 편향이 생긴다.  최근 60일(현재 유니버스의 프록시)로 뽑고, 그 편향은
    패널의 survivorship caveat 와 같은 성격으로 문서화한다.

    ``pit_since_ms`` (2026-11-21 감사 F3/E6, ``--pit-union``): 그 시각 이후 **30일 구간마다의
    시점 기준 상위 n** 합집합.  오늘 죽은 종목도 그 시점에 상위였으면 들어간다(생존 편향
    제거, 대신 종목 수와 다운로드가 늘어난다).  동점은 이름순(열 순서와 무관)이다.
    패널 열 순서는 PANEL_VERSION 2 부터 이름순이므로 여기서는 열 순서에 의존하지 않는다.
    """
    try:
        z = np.load(os.path.join(C.HIST_DIR, "panel_4h.npz"), allow_pickle=False)
        rank = z["liq_rank"]
        syms = [str(s) for s in z["symbols"]]
        if pit_since_ms is not None:
            ts = z["ts"].astype(np.int64)
            keep, out = set(), []
            rows = np.nonzero(ts >= int(pit_since_ms))[0]
            for a in range(int(rows[0]) if len(rows) else len(ts), len(ts), 180):   # 30일 = 180봉
                r = rank[a:a + 180].astype(np.float64)
                best = np.where(r < 1e8, r, np.nan)
                with np.errstate(all="ignore"):
                    med = np.nanmedian(best, axis=0)
                order = sorted((float(m), syms[j]) for j, m in enumerate(med) if np.isfinite(m))
                for _m, s in order[:n]:
                    if s not in keep:
                        keep.add(s)
                        out.append(s)
            return out
        k = min(len(rank), 6 * 60)                      # 4h 봉 6개/일 × 60일
        share = (rank[-k:] < 60).mean(0)
        mrk = np.minimum(rank[-k:].astype(np.float64), 1e6).mean(0)   # tiebreak: recent mean rank
        order = sorted(range(len(syms)), key=lambda j: (-share[j], mrk[j], syms[j]))
        return [syms[i] for i in order[:n]]
    except Exception:  # noqa: BLE001
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--since", default="2023-01-01")
    ap.add_argument("--until", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget-gb", type=float, default=300.0)
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--pit-union", action="store_true",
                    help="symbols = union of the 30-day point-in-time top-N since --since (F3/E6)")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    os.makedirs(C.FLOW_DIR, exist_ok=True)
    man_path = os.path.join(C.FLOW_DIR, "_manifest.json")
    man = _load_manifest(man_path)
    pit_ms = (int(datetime.combine(date.fromisoformat(a.since), datetime.min.time(),
                                   tzinfo=timezone.utc).timestamp() * 1000) if a.pit_union else None)
    syms = [s.strip() for s in a.symbols.split(",") if s.strip()] or top_symbols(a.top, pit_ms)
    if not syms:
        raise SystemExit("no symbols: pass --symbols or make panel_4h.npz available")
    d0 = date.fromisoformat(a.since)
    d1 = date.fromisoformat(a.until) if a.until else latest_day()
    days = [d1 - timedelta(days=k) for k in range((d1 - d0).days + 1)]   # 최신 → 과거
    recent_cut = d1 - timedelta(days=3)      # 최근 3일의 404 는 '아직 공개 전'일 수 있다
    covered = {s: set(v.get("days", [])) for s, v in man.items()}
    todo = [(s, d) for d in days for s in syms if d.isoformat() not in covered.get(s, set())]
    print(f"symbols {len(syms)} | days {len(days)} ({d0}..{d1}) | jobs {len(todo)}", flush=True)
    status = os.path.join(C.STATE_DIR, "flowhist_status.json")
    os.makedirs(C.STATE_DIR, exist_ok=True)

    def status_write(**kv):
        st = {"state": "running", "symbols": len(syms), "jobs": len(todo), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        st.update(kv)
        tmp = status + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, status)

    frames, cov, done, byts, t0, errs = {}, {}, 0, 0, time.time(), {}
    thr_cache = {}          # sym -> {day: p99} (이미 저장된 parquet 에서 복원)
    for s in syms:
        pth = os.path.join(C.FLOW_DIR, f"{s}.parquet")
        if not os.path.exists(pth):
            continue
        try:
            z = pd.read_parquet(pth, columns=["ts", "big_thr"]).dropna()
            for t, v in zip(z.ts.values.astype(np.int64), z.big_thr.values.astype(float)):
                dd = datetime.fromtimestamp(t / 1000, timezone.utc).date().isoformat()
                thr_cache.setdefault(s, {})[dd] = float(v)
        except Exception:  # noqa: BLE001
            pass
    status_write(**{"done": 0, "bytes_gb": 0.0, "days": 0})
    try:
        for d in days:
            if STOP:
                break
            if a.max_seconds and time.time() - t0 > a.max_seconds:
                break
            batch = [(s, d) for s in syms if d.isoformat() not in covered.get(s, set())]
            if not batch:
                continue
            with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
                futs = [ex.submit(job, s, d) for s, _ in batch]
                for fu in cf.as_completed(futs):
                    r = fu.result()
                    s, day = r["sym"], r["day"]
                    byts += r["bytes"]
                    done += 1
                    if r["agg"] is None:
                        # 404 는 확정 결측(오래된 날짜만 커버로 기록), 그 외는 재시도 대상으로 남긴다
                        if r["err"] == "404" and day < recent_cut:
                            cov.setdefault(s, []).append(day.isoformat())
                        elif r["err"] != "404":
                            errs[s] = errs.get(s, 0) + 1
                        continue
                    frames.setdefault(s, []).append(r["agg"])
                    if r.get("p99"):
                        thr_cache.setdefault(s, {})[day.isoformat()] = r["p99"]
                    cov.setdefault(s, []).append(day.isoformat())
            if done and done % 200 < len(syms):
                _flush(frames, cov, C.FLOW_DIR, man_path, man)
                status_write(**{"done": done, "bytes_gb": round(byts / 1e9, 2), "days": days.index(d) + 1,
                                "errors": len(errs)})
                print(f"  {done}/{len(todo)} jobs, {byts/1e9:.1f} GB, {time.time()-t0:.0f}s", flush=True)
            if byts / 1e9 >= a.budget_gb:
                print(f"budget reached: {byts/1e9:.1f} GB >= {a.budget_gb} GB", flush=True)
                break
    finally:
        _flush(frames, cov, C.FLOW_DIR, man_path, man)
        status_write(**{"state": "stopped" if STOP else "done", "done": done,
                        "bytes_gb": round(byts / 1e9, 2), "seconds": round(time.time() - t0),
                        "errors": len(errs)})
    print(f"done: {done} jobs, {byts/1e9:.1f} GB, {time.time()-t0:.0f}s, errors {len(errs)}", flush=True)


if __name__ == "__main__":
    main()
