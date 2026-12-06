# Lab chart API (served by lab/ops/dashboard.py, HTTP basic auth, same origin as the page)

Times: UTC epoch milliseconds of the bar OPEN. Draw with time = floor(ms/1000) + 32400 (KST shift). Only closed bars.
Coins are Bybit USDT perpetuals; BASE = symbol without "USDT" (e.g. BTC, ETH, 1000PEPE). Regexes enforced by the server:
BASE ^[A-Z0-9]{1,20}$, strategy id ^[A-Za-z0-9_\-#.]{1,60}$, tf one of 60|240|D.

GET /api/strategies
{"updated":"2026-11-28T22:40:00+09:00","current":"CR_C2-01",
 "strategies":[{"id":"CR_C2-01","label":"CR_C2-01 · 코인 상위 100","kind":"frozen"|"search_top",
   "key":"max(...)|rb42|q0.1|ls","universe":"crypto_top100","rb_rows":42,"tf":"240","q":0.1,"mode":"ls",
   "status":"고정 후보 · 2026-12-16부터 1년 전진 판정 · 참고 확인 t 2.44",
   "is_current_top":false,"computed_at":"...","last_decision_ms":1795737600000,"n_decisions":250,
   "current":{"decision_ms":1795737600000,"longs":["AKE","BNB"],"shorts":["ARB","BEAM"],"n_universe":100,"k":8}}]}
 kind "search_top": the current or a past #1 of a crypto search run (is_current_top tells which is current).

GET /api/coins
{"updated":"...","coins":[{"base":"BTC","symbol":"BTCUSDT","last":59543.9,"chg24h":-0.012,"turnover24h":1.2e9,
   "turnover30d":3.4e10,"rank30d":1,"listed_ms":1609459200000,"delisted_seen":false}]}  (sorted by turnover30d desc)

GET /api/chart/<BASE>?tf=240&n=1500[&until=<ms>]
{"base":"ETH","tf":"240","candles":[[ms,o,h,l,c,v,turnover],...],"next_close_ms":..., "no_more":false}
 until = last bar open allowed (inclusive); candles ascending; at most n.

GET /api/signals/<strategy_id>/<BASE>
{"strategy":"CR_C2-01","base":"ETH","rb_rows":42,"tf":"240",
 "decisions":[{"t":ms,"exec_t":ms,"side":1|-1|0,"rank":0.93|null,"in_universe":true,"n":100,"k":8},...]}
 t = decision bar open (signal uses data up to that bar's close); exec_t = next bar open (lab executes at its close).
 Every decision row of the strategy is listed (also side 0), ascending.

GET /api/signals/<strategy_id>
{"strategy":"CR_C2-01","decision_ms":...,"longs":[{"base":"AKE","rank":0.99}],"shorts":[{"base":"ARB","rank":0.01}],"n_universe":100,"k":8}
