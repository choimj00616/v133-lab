# Added data sources (WP-L, 2026-11-22) - COLLECT-ONLY

**Statement: none of this data is read by the panel, any feature, gate, score, backtest or paper job.** It is stored raw so
that a *later, pre-registered research epoch* can decide whether it carries any edge. Until such an epoch is registered
and its null calibration exists (CLAUDE.md, new invariant 3), nothing may use these files for any score, ranking or
promotion. Nothing here touches an order endpoint or an API key; only public GET market-data paths are called.

## 1. What was added

| Item | File |
|---|---|
| Incremental fetcher | `src/mh/xfetch.py` (own status `state/xfetch_status.json`, own state `state/xfetch_state.json`, log `logs/xfetch.log`) |
| Tests (mocked HTTP) | `src/mh/test_xfetch.py` (`cd src && python -B -m mh.test_xfetch`) |
| systemd | `systemd/v133-evo-mh-xfetch.service`, `systemd/v133-evo-mh-xfetch.timer` (**timer shipped disabled**) |
| L2 recorder symbol count | `src/mh/l2rec.py`: env `L2_TOP_N` (default 20, max 150), test in `src/mh/test_l2rec.py` |

## 2. Exact endpoints (all GET, no key)

Bybit v5 (`https://api.bybit.com`, same universe filter as histfetch: USDT `LinearPerpetual`, Trading, crypto `symbolType`;
instrument listing reused from `mh.histfetch._inst_pages`):

| Kind | Endpoint | Params | Page |
|---|---|---|---|
| `lsr` | `/v5/market/account-ratio` | `category=linear symbol period=1h endTime [startTime] limit` | 500, newest first, walked backwards |
| `bymark` | `/v5/market/mark-price-kline` | `category=linear symbol interval=60 start end limit` | 1000-bar windows forward |
| `byindex` | `/v5/market/index-price-kline` | same | same |

Binance USDⓈ-M futures (`https://fapi.binance.com`, override `XF_BINANCE_BASE`):

| Kind | Endpoint | Params | Page / weight used in the limiter |
|---|---|---|---|
| (universe) | `/fapi/v1/exchangeInfo` | - | weight 10 assumed (conservative) |
| `bnkline` | `/fapi/v1/klines` | `symbol interval=1h startTime limit=1000` | weight 5 |
| `bnfund` | `/fapi/v1/fundingRate` | `symbol startTime limit=1000` | weight 1 + own spacing 0.8 s |
| `bnoi` | `/futures/data/openInterestHist` | `symbol period=1h startTime endTime limit=500` | weight 1 + own spacing 0.5 s |

## 3. Directory layout (`data/hist/`, one parquet per symbol, atomic tmp + `os.replace`, dedupe on `ts`)

| Directory | Key | Columns |
|---|---|---|
| `x_bybit_lsr_60/` | Bybit symbol | `ts buy_ratio sell_ratio fetched_ms` |
| `x_bybit_mark_60/` | Bybit symbol | `ts open high low close fetched_ms` |
| `x_bybit_index_60/` | Bybit symbol | `ts open high low close fetched_ms` |
| `x_binance_kline_60/` | **Binance** symbol | `ts open high low close volume close_time quote_volume trades taker_buy_base taker_buy_quote fetched_ms` |
| `x_binance_funding/` | **Binance** symbol | `ts rate mark_price fetched_ms` |
| `x_binance_oi_60/` | **Binance** symbol | `ts sum_oi sum_oi_value fetched_ms` |
| `x_symbol_map.parquet` | - | `bybit_symbol binance_symbol core bybit_mult binance_mult status reason` (rewritten each run) |

Point-in-time rules: raw rows only, no derived features; `ts` is the exchange-reported ms UTC time (kline: open time, with
`close_time` also stored; funding: `fundingTime`; OI: API `timestamp`); `fetched_ms` is the local receipt time. Binance klines
store **closed bars only** (`close_time < now`); Bybit klines only fully closed bars. Binance files are keyed by Binance symbol
on purpose (raw source naming); the join to Bybit symbols is the map file. **Open question for the later epoch:** whether the
Bybit `account-ratio` / Binance `openInterestHist` timestamp marks the start or the end of its 1 h period is not asserted here
(to be verified on the server by comparing against the receipt time); a consumer must apply at least a one-bar lag until
that is settled.

## 4. Symbol mapping (Binance <-> Bybit)

By base coin. `canon_base` splits a multiplier: prefix `1000/10000/100000/1000000/1M` (+ a letter) or suffix `1000/10000`,
so `1000PEPE`, `SHIB1000` and `1MBABYDOGE` get a core name and multiplier; `1INCH`, `0G` stay intact. A pair is **mapped
only if** exactly one Binance PERPETUAL/USDT/TRADING contract has the same core **and the same multiplier**. Skipped (and logged
with a reason, also stored in the map file): `no_binance`, `mult_mismatch` (e.g. Bybit `XYZ` vs Binance `1000XYZ` - never
rescaled, never guessed), `ambiguous_binance` (several candidates, none with the identical name), `ambiguous_bybit` (two
Bybit symbols claiming one Binance contract). Each run logs the mapped table lines whose name or multiplier differs and every
non-`no_binance` skip.

## 5. Rate limits used

* Bybit: own limiter `XF_BYBIT_PER_SEC` default 8 req/s (histfetch uses 18/s; this job runs at another time), retries as in
  histfetch (403/429/5xx and transient retCodes, 2^n s backoff capped 60 s, 6 tries).
* Binance: weight budget `XF_BN_WEIGHT_PER_MIN` default 800 (about one third of the documented 2400/min per IP), plus the
  per-endpoint spacing above for `fundingRate` / `openInterestHist` (their documented separate budgets, as remembered, were
  500 and 1000 requests per 5 minutes per IP; the spacing keeps at 60-75 % of that - **verify against the live docs**).
  `X-MBX-USED-WEIGHT-1M` above 1800 adds a 15 s pause. **429**: honour `Retry-After`, else 5 s * 2^n (max 120 s), 5 tries,
  the pause applies to all threads. **418 / 403 / 451**: all Binance requests of the run stop immediately (status
  `binance_stopped: true`, state `partial`); Bybit kinds are not affected. Workers default 4 (the limiter, not the worker
  count, sets the speed).
* A failure of one symbol or one kind is recorded in `state/xfetch_status.json` (`kinds.<k>.failed`, `failed_count`, `error`,
  `last_ts_max`, `rows_new`, `notes`) and does not abort the other kinds.

## 6. How to run / enable

```
cd /opt/v133_evo/src
/opt/v133_evo/venv/bin/python -m mh.xfetch                 # dry-run (default): prints the plan, writes nothing
/opt/v133_evo/venv/bin/python -m mh.xfetch --run --kinds lsr,bnfund --max-symbols 5   # small real test
/opt/v133_evo/venv/bin/python -m mh.xfetch --run --since-days 90                       # cap the first-run depth
# enable the daily job (03:25 KST, off by default; copy units into /etc/systemd/system first, as for the others)
sudo systemctl daemon-reload && sudo systemctl enable --now v133-evo-mh-xfetch.timer
# disable again
sudo systemctl disable --now v133-evo-mh-xfetch.timer
```
The dry-run still performs the public instrument-listing GETs (Bybit instruments-info, Binance exchangeInfo) to build the
plan, but writes no file. The service is `Nice=15`, `MemoryMax=2G`, `v133-batch.slice`, `TimeoutStartSec=14400`, hardening copied from
the histfetch unit. 03:25 avoids :07 :10 :12 :20 :40 :50 and 04:50; the rr jobs occupy the batch slice almost continuously, but
this job holds one symbol DataFrame at a time per worker (tens of MB), far below 2 G.

## 7. L2 recorder: `L2_TOP_N`

`L2_TOP_N` (env, e.g. in a systemd drop-in `Environment=L2_TOP_N=150`) sets the number of recorded top-turnover symbols:
unset/invalid/<1 -> 20 (behaviour unchanged), values above 150 are clamped to 150. 5 symbols per websocket connection
(`SYMS_PER_CONN`), so 150 symbols = 30 connections. The recorded schema is unchanged. If the existing drop-in
`l2rec.service.d/symbols.conf` passes an explicit `--symbols` list, `L2_TOP_N` has no effect for it (the explicit list wins);
`--top` on the command line still overrides the env default (also clamped to 150).

Resource estimate (**estimates, not measurements**):

* Buffers: one hour buffer is `3700 x 55 columns x 8 B` = about 1.6 MB per symbol; at an hour change the finished buffer is
  held until flushed, so worst case about 2 buffers per symbol: 20 symbols ~ 65 MB, 150 symbols ~ 0.5 GB. Order books
  (50 levels per side) add a few MB. The service has `MemoryMax=2G`, and the recorder flushes early above `RSS_SOFT_MB=1400`.
* Disk: CLAUDE.md gives about 0.23 GB/day for 20 symbols; linear scaling gives about 1.7 GB/day for 150 (about 630 GB per year,
  i.e. more than the 600 GB disk - retention or a pruning decision is needed before leaving 150 on). Less liquid symbols
  trade less, so the true figure could be lower; the order-book half of the volume scales with the symbol count regardless.
* CPU / network: all connections run in one asyncio loop; message volume scales roughly linearly (7.5x). To be verified on the
  server (`state/l2rec_status.json`: `msgs_per_s`, `rss_mb`, `book_not_ok`, `reconnects`) before relying on it; try 50 first.

## 8. To be verified on the server (cannot be tested offline)

1. History depth actually served by `account-ratio` (the first run sends no `startTime` and keeps whatever comes back; it
   stops on the first empty page). Read the oldest `ts` per symbol after the first run. Depth limits are **not** assumed here.
2. Whether `mark-price-kline` / `index-price-kline` return the same depth as the ordinary kline, and the exact semantics of
   the 1 h period timestamps (see section 3).
3. Binance reachability from the old host's Singapore IP (451/403 would be geo/WAF blocks and stop the Binance part by design),
   the real weight accounting (`X-MBX-USED-WEIGHT-1M`), and the OI history depth (the code assumes about 30 days, `XF_BN_OI_DAYS`
   default 29; older history is not fetchable and an interruption longer than that leaves a permanent hole - the later
   epoch must treat a data gap as missing, never fill it).
4. Mapping coverage: count of `mapped` vs `skip` and the skip reasons in `x_symbol_map.parquet` / the log; review every
   `mult_mismatch` / `ambiguous_*` line manually.
5. First-run duration (Binance 1 h klines: about 44 requests of weight 5 per symbol for 5 years of history; at 800 weight/min a full first run may take hours - the unit timeout is 4 h and the next run resumes from the stored `ts`) and the real disk growth per day after the first backfill (`du -sh data/hist/x_*`).
6. Memory peak of the unit (`systemctl show -p MemoryPeak --value v133-evo-mh-xfetch.service`).

## 9. Use of this data

Not used in any score, feature, gate or promotion. Adding it to a panel requires a new pre-registered epoch, a new panel
version marker, and a fresh null calibration (CLAUDE.md invariants 2 and 3).
