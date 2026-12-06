'use strict';
/* V133 연구실 코인 차트 (lightweight-charts 5.x). 외부 통신 없음. ?mock=1 이면 /static/mock/*.json 사용. */
(function () {
  const LW = window.LightweightCharts;
  const $ = (id) => document.getElementById(id);
  const Q = new URLSearchParams(location.search);
  const MOCK = Q.get('mock') === '1';
  const SHIFT = 32400;
  const TFMS = { '60': 3600000, '240': 14400000, 'D': 86400000 };
  const TFNAME = { '60': '1시간', '240': '4시간', 'D': '1일' };
  const MOCKBASE = (() => {
    try { const s = document.currentScript && document.currentScript.src; return new URL('mock/', s || location.href).href; }
    catch (e) { return '/static/mock/'; }
  })();

  // ---------- 저장 ----------
  const LS = {
    get(k) { try { return localStorage.getItem('lab.chart.' + k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem('lab.chart.' + k, v); } catch (e) {} },
  };

  // ---------- 상태 ----------
  const st = {
    strategies: [], currentId: null, coins: [], coinMap: {},
    sid: null, base: null, tf: '240',
    log: LS.get('scale') !== 'normal', vol: LS.get('vol') !== '0',
    gen: 0,
    bars: [], noMore: false, loadingOlder: false, olderFail: 0, nextClose: null,
    decisions: [], sigList: null, q: '',
  };
  {
    const t = Q.get('tf') || LS.get('tf'); if (TFMS[t]) st.tf = t;
    st.sid = Q.get('s') || LS.get('strategy'); st.explicitBase = !!Q.get('b'); st.base = (Q.get('b') || LS.get('coin') || '').toUpperCase();
  }

  // ---------- 유틸 ----------
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const T = (ms) => Math.floor(ms / 1000) + SHIFT;
  const pad = (n) => String(n).padStart(2, '0');
  function kst(ms, withTime = true) {
    const d = new Date(ms + SHIFT * 1000);
    const s = `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
    return withTime ? `${s} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}` : s;
  }
  function fmtNum(v, d = 2) { return v == null || !isFinite(v) ? '–' : Number(v).toLocaleString('ko-KR', { maximumFractionDigits: d }); }
  function fmtBig(v) {
    if (v == null || !isFinite(v)) return '–';
    const a = Math.abs(v);
    if (a >= 1e12) return (v / 1e12).toFixed(2) + '조';
    if (a >= 1e8) return (v / 1e8).toFixed(1) + '억';
    if (a >= 1e4) return (v / 1e4).toFixed(0) + '만';
    return v.toFixed(0);
  }
  function fmtPx(v) {
    if (v == null) return '–';
    const a = Math.abs(v);
    const dec = a >= 1000 ? 2 : a >= 1 ? 4 : a >= 0.01 ? 5 : 8;
    return Number(v).toLocaleString('en-US', { maximumFractionDigits: dec });
  }
  function fmtPct(v) { return v == null ? '–' : (v >= 0 ? '+' : '') + (v * 100).toFixed(2) + '%'; }
  function decimalsOf(x) {
    if (!isFinite(x)) return 0;
    const s = String(x); if (s.indexOf('e-') >= 0) return parseInt(s.split('e-')[1], 10);
    const i = s.indexOf('.'); return i < 0 ? 0 : s.length - i - 1;
  }

  // ---------- 오류 표시 ----------
  const errs = {};
  function setErr(key, text) {
    if (text) errs[key] = text; else delete errs[key];
    $('errs').innerHTML = Object.values(errs).map((t) => `<div class="err">${esc(t)}</div>`).join('');
  }

  // ---------- 가져오기 ----------
  function mockName(path) {
    const u = new URL(path, location.origin); const p = u.pathname; const q = u.searchParams;
    const san = (s) => decodeURIComponent(s).replace(/[^A-Za-z0-9_.\-]/g, '_');
    let m;
    if (p === '/api/strategies') return 'strategies.json';
    if (p === '/api/coins') return 'coins.json';
    if ((m = p.match(/^\/api\/chart\/([^/]+)$/))) return `chart_${m[1]}_${q.get('tf') || '240'}.json`;
    if ((m = p.match(/^\/api\/signals\/([^/]+)\/([^/]+)$/))) return `signals_${san(m[1])}_${m[2]}.json`;
    if ((m = p.match(/^\/api\/signals\/([^/]+)$/))) return `signals_${san(m[1])}.json`;
    return null;
  }
  async function getJson(path, tries = 1) {
    let url = path, post = null;
    if (MOCK) {
      let name = mockName(path); if (!name) throw new Error('mock 없음');
      url = MOCKBASE + name;
      post = (j) => mockPost(path, j);
    }
    const ctl = new AbortController(); const to = setTimeout(() => ctl.abort(), 25000);
    try {
      let r = await fetch(url, { credentials: 'same-origin', signal: ctl.signal, cache: 'no-store' });
      if (MOCK && r.status === 404) {  // 없는 코인은 ETH 자료로 대체
        const alt = url.replace(/_([A-Z0-9]+?)(_240|_60|_D)?\.json$/, (a, b, c) => '_ETH' + (c || '') + '.json');
        if (alt !== url) r = await fetch(alt, { credentials: 'same-origin', signal: ctl.signal, cache: 'no-store' });
      }
      if (!r.ok) throw new Error('HTTP ' + r.status);
      let j = await r.json();
      if (post) j = post(j);
      return j;
    } finally { clearTimeout(to); }
  }
  function mockPost(path, j) {
    const u = new URL(path, location.origin); const m = u.pathname.match(/^\/api\/chart\/([^/]+)$/);
    if (m) {
      const until = u.searchParams.get('until'), n = +(u.searchParams.get('n') || 1500);
      let c = j.candles; if (until) c = c.filter((x) => x[0] <= +until);
      const total = c.length; c = c.slice(-n);
      return Object.assign({}, j, { base: m[1], candles: c, no_more: c.length === total && c[0][0] === j.candles[0][0] });
    }
    const s = u.pathname.match(/^\/api\/signals\/[^/]+\/([^/]+)$/);
    if (s) j.base = s[1];
    return j;
  }

  // ---------- 차트 ----------
  const C = { up: '#26A69A', dn: '#EF5350', text: '#9598A1', grid: 'rgba(255,255,255,0.045)', border: 'rgba(255,255,255,0.085)' };
  let chart, candle, volS, markersApi, posS, rankS, times = [], idx = new Map(), posMap = new Map();
  const POSC = { 1: 'rgba(38,166,154,0.85)', '-1': 'rgba(239,83,80,0.85)' };

  function fmtAxis(time, type) {
    const d = new Date(time * 1000);
    const Y = d.getUTCFullYear(), M = pad(d.getUTCMonth() + 1), D = pad(d.getUTCDate());
    if (type === 0) return String(Y);
    if (type === 1) return `${Y}-${M}`;
    if (type === 2) return `${M}-${D}`;
    return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
  }
  function crossFmt(time) {
    const d = new Date(time * 1000);
    const day = `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}`;
    return st.tf === 'D' ? day : `${day} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
  }

  function createChart() {
    const box = $('chart');
    chart = LW.createChart(box, {
      autoSize: true,
      layout: { background: { type: 'solid', color: '#131722' }, textColor: C.text, panes: { separatorColor: 'rgba(255,255,255,0.12)' } },
      grid: { vertLines: { color: C.grid }, horzLines: { color: C.grid } },
      crosshair: { mode: LW.CrosshairMode.Normal, vertLine: { style: LW.LineStyle.Dashed, labelBackgroundColor: '#2A2E39' }, horzLine: { style: LW.LineStyle.Dashed, labelBackgroundColor: '#2A2E39' } },
      rightPriceScale: { borderColor: C.border, minimumWidth: 64, scaleMargins: { top: 0.08, bottom: 0.1 }, mode: st.log ? LW.PriceScaleMode.Logarithmic : LW.PriceScaleMode.Normal },
      timeScale: { borderColor: C.border, timeVisible: true, secondsVisible: false, rightOffset: 10, barSpacing: 6, minBarSpacing: 0.5, tickMarkFormatter: fmtAxis },
      localization: { locale: 'ko-KR', timeFormatter: crossFmt },
    });
    candle = chart.addSeries(LW.CandlestickSeries, {
      upColor: C.up, downColor: C.dn, borderUpColor: C.up, borderDownColor: C.dn, wickUpColor: C.up, wickDownColor: C.dn,
      lastValueVisible: true, priceLineVisible: true, priceLineStyle: LW.LineStyle.Dotted,
    }, 0);
    volS = chart.addSeries(LW.HistogramSeries, { priceScaleId: 'vol', priceFormat: { type: 'volume' }, lastValueVisible: false, priceLineVisible: false, visible: st.vol }, 0);
    volS.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 }, visible: false });
    markersApi = LW.createSeriesMarkers(candle, []);
    posS = chart.addSeries(LW.HistogramSeries, {
      priceLineVisible: false, lastValueVisible: false, base: 0,
      priceFormat: { type: 'custom', formatter: (v) => (v > 0.5 ? '매수' : v < -0.5 ? '매도' : '0'), minMove: 1 },
      autoscaleInfoProvider: () => ({ priceRange: { minValue: -1.4, maxValue: 1.4 } }),
    }, 1);
    rankS = chart.addSeries(LW.LineSeries, {
      priceScaleId: 'rank', color: '#e0b84f', lineWidth: 2, lineType: LW.LineType.WithSteps,
      lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false,
      priceFormat: { type: 'custom', formatter: (v) => v.toFixed(2), minMove: 0.01 },
      autoscaleInfoProvider: () => ({ priceRange: { minValue: -0.05, maxValue: 1.05 } }),
    }, 1);
    rankS.priceScale().applyOptions({ visible: false, scaleMargins: { top: 0.1, bottom: 0.1 } });
    try { chart.panes()[1].setHeight(120); } catch (e) {}
    chart.timeScale().subscribeVisibleLogicalRangeChange(onRange);
    chart.subscribeCrosshairMove(onCross);
    applyVolMargins();
  }

  function applyVolMargins() {
    candle.priceScale().applyOptions({ scaleMargins: { top: 0.08, bottom: st.vol ? 0.22 : 0.1 } });
  }

  // ---------- 봉 → 시리즈 ----------
  function barSig(side) { return side; }
  function buildMarkers() {
    const S = TFMS[st.tf]; const out = []; let prev = 0;
    for (const d of st.decisions) {
      const s = d.side; if (s === prev) continue;
      const bt = d.t - (((d.t % S) + S) % S);
      const tt = T(bt);
      if (idx.has(tt)) {
        if (s === 1) out.push({ time: tt, position: 'belowBar', color: '#26A69A', shape: 'arrowUp', text: '매수' });
        else if (s === -1) out.push({ time: tt, position: 'aboveBar', color: '#EF5350', shape: 'arrowDown', text: '매도' });
        else out.push({ time: tt, position: 'aboveBar', color: '#9aa0aa', shape: 'circle', text: '청산' });
      }
      prev = s;
    }
    out.sort((a, b) => a.time - b.time);
    return out;
  }
  function buildPos() {
    posMap = new Map(); const pd = [], rd = [];
    const ds = st.decisions; if (!ds.length) return { pd, rd };
    const S4 = 14400000; let p = -1; let curSide = null, curRank = null;
    for (let i = 0; i < st.bars.length; i++) {
      const open = st.bars[i][0];
      while (p + 1 < ds.length && (ds[p + 1].exec_t || ds[p + 1].t + S4) + S4 <= open) p++;
      const tt = T(open);
      if (p < 0) { pd.push({ time: tt }); rd.push({ time: tt }); continue; }
      curSide = ds[p].side; curRank = ds[p].rank;
      pd.push(curSide === 0 ? { time: tt, value: 0 } : { time: tt, value: curSide, color: POSC[curSide] });
      if (curRank == null) rd.push({ time: tt }); else rd.push({ time: tt, value: curRank });
      posMap.set(tt, { side: curSide, rank: curRank });
    }
    return { pd, rd };
  }
  function applyBars() {
    const b = st.bars;
    times = b.map((x) => T(x[0])); idx = new Map(times.map((t, i) => [t, i]));
    const tail = b.slice(-300); let dec = 0;
    for (const x of tail) dec = Math.max(dec, decimalsOf(x[4]), decimalsOf(x[3]));
    dec = Math.min(dec, 10);
    candle.applyOptions({ priceFormat: { type: 'price', precision: dec, minMove: Math.pow(10, -dec) } });
    candle.setData(b.map((x) => ({ time: T(x[0]), open: x[1], high: x[2], low: x[3], close: x[4] })));
    volS.setData(b.map((x) => ({ time: T(x[0]), value: x[5], color: x[4] >= x[1] ? 'rgba(38,166,154,0.5)' : 'rgba(239,83,80,0.5)' })));
    applySignals();
    updateCountdown();
  }
  function applySignals() {
    markersApi.setMarkers(buildMarkers());
    const { pd, rd } = buildPos();
    posS.setData(pd); rankS.setData(rd);
    renderHead();
  }

  // ---------- 범위/스크롤 ----------
  function onRange(r) {
    if (r && r.from <= 30) loadOlder();
  }
  async function loadOlder() {
    if (st.loadingOlder || st.noMore || !st.bars.length) return;
    if (Date.now() - st.olderFail < 6000) return;
    const base = st.base, tf = st.tf, gen = st.gen;
    st.loadingOlder = true;
    try {
      const j = await getJson(`/api/chart/${base}?tf=${tf}&n=1500&until=${st.bars[0][0] - 1}`);
      if (base !== st.base || tf !== st.tf || gen !== st.gen) return;
      const c = j.candles || [];
      const first = st.bars[0][0];
      const add = c.filter((x) => x[0] < first);
      if (add.length) {
        const rg = chart.timeScale().getVisibleLogicalRange();
        st.bars = add.concat(st.bars);
        applyBars();
        if (rg) chart.timeScale().setVisibleLogicalRange({ from: rg.from + add.length, to: rg.to + add.length });
      }
      if (j.no_more || c.length < 1500) st.noMore = true;
      setErr('older', '');
    } catch (e) {
      if (base === st.base && tf === st.tf && gen === st.gen) { st.olderFail = Date.now(); setErr('older', '과거 봉을 불러오지 못했습니다. 잠시 후 다시 시도합니다.'); }
    } finally { st.loadingOlder = false; }
  }

  // ---------- 범례/카운트다운 ----------
  function onCross(p) {
    const lg = $('legend');
    let b = null;
    if (p && p.time != null && idx.has(p.time)) b = st.bars[idx.get(p.time)];
    else if (st.bars.length) b = st.bars[st.bars.length - 1];
    if (!b) { lg.textContent = ''; return; }
    const ch = b[1] ? (b[4] / b[1] - 1) : 0;
    const col = b[4] >= b[1] ? C.up : C.dn;
    const ps = posMap.get(T(b[0]));
    const pl = ps ? ` · 포지션 <b style="color:${ps.side > 0 ? C.up : ps.side < 0 ? C.dn : '#9aa0aa'}">${ps.side > 0 ? '매수' : ps.side < 0 ? '매도' : '없음'}</b>${ps.rank != null ? ' · 순위 ' + ps.rank.toFixed(2) : ''}` : '';
    lg.innerHTML = `${esc(st.base)} · ${TFNAME[st.tf]} · ${kst(b[0], st.tf !== 'D')} KST<br>` +
      `<span style="color:${col}">시 ${fmtPx(b[1])} 고 ${fmtPx(b[2])} 저 ${fmtPx(b[3])} 종 ${fmtPx(b[4])} (${fmtPct(ch)})</span> · 거래량 ${fmtBig(b[5])}${pl}`;
  }
  function updateCountdown() {
    const el = $('cd'); if (!st.bars.length) { el.textContent = ''; return; }
    const S = TFMS[st.tf], last = st.bars[st.bars.length - 1][0];
    const nc = st.nextClose || last + 2 * S;
    const left = nc - Date.now();
    if (left <= 0) { el.textContent = '다음 봉 갱신 대기'; return; }
    const s = Math.floor(left / 1000), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), ss = s % 60;
    el.textContent = `다음 봉까지 ${h ? h + ':' : ''}${pad(m)}:${pad(ss)}`;
  }

  // ---------- 데이터 로드 ----------
  function msgBox(t) { $('msg').textContent = t || ''; }

  async function loadCoin(opts = {}) {
    // opts.reset: 코인/간격이 바뀜 -> 전부 교체. 아니면 새로고침 병합.
    const base = st.base, tf = st.tf, sid = st.sid;
    if (opts.reset) { st.gen++; st.bars = []; st.noMore = false; st.loadingOlder = false; st.decisions = []; st.olderFail = 0; msgBox('불러오는 중…'); candle.setData([]); volS.setData([]); posS.setData([]); rankS.setData([]); markersApi.setMarkers([]); times = []; idx = new Map(); }
    const gen = st.gen;
    const n = opts.reset ? 1500 : 200;
    const pc = getJson(`/api/chart/${base}?tf=${tf}&n=${n}`).catch((e) => ({ __err: e }));
    const ps = sid ? getJson(`/api/signals/${encodeURIComponent(sid)}/${base}`).catch((e) => ({ __err: e })) : Promise.resolve({ decisions: [] });
    const [c, s] = await Promise.all([pc, ps]);
    if (base !== st.base || tf !== st.tf || gen !== st.gen || sid !== st.sid) return;  // 늦게 온 응답 버림
    let changed = false;
    if (c.__err) {
      setErr('chart', `차트를 불러오지 못했습니다 (${c.__err.message || c.__err}). 곧 다시 시도합니다.`);
      if (!st.bars.length) { msgBox('차트 자료를 불러오지 못했습니다'); setTimeout(() => { if (gen === st.gen && !st.bars.length) loadCoin({}); }, 5000); }
    } else {
      setErr('chart', '');
      const nc = c.candles || [];
      if (nc.length) {
        const rg = chart.timeScale().getVisibleLogicalRange(); const oldLen = st.bars.length;
        const f = nc[0][0];
        st.bars = st.bars.filter((x) => x[0] < f).concat(nc);  // 멱등 병합
        if (opts.reset && (c.no_more || nc.length < n)) st.noMore = true;
        st.nextClose = c.next_close_ms || null;
        changed = true;
        msgBox('');
        applyBars();
        if (opts.reset) {
          const L = st.bars.length, vis = { '60': 160, '240': 140, 'D': 120 }[tf];
          chart.timeScale().setVisibleLogicalRange({ from: L - vis, to: L + 8 });
        } else if (rg && oldLen) {
          const d = st.bars.length - oldLen;
          if (rg.to >= oldLen - 1) chart.timeScale().setVisibleLogicalRange({ from: rg.from + d, to: rg.to + d });
          else chart.timeScale().setVisibleLogicalRange(rg);
        }
      } else if (!st.bars.length) msgBox('이 코인의 봉 자료가 없습니다');
    }
    if (s.__err) setErr('sig', `전략 신호를 불러오지 못했습니다 (${s.__err.message || s.__err}).`);
    else { setErr('sig', ''); st.decisions = s.decisions || []; if (st.bars.length) applySignals(); }
    const nb = $('notice');
    if (nb) {
      const inU = st.decisions.some((x) => x.in_universe);
      const sname = (st.strategies.find((x) => x.id === st.sid) || {}).label || st.sid || '';
      nb.innerHTML = (!s.__err && st.decisions.length && !inU)
        ? `<b>${esc(st.base)}</b>은(는) ‘${esc(sname)}’의 비교 대상(코인 순위 안)이 아니어서 신호가 없습니다.${st.base === 'BTC' ? ' BTC는 모든 코인 전략의 기준(헤지) 종목이라 항상 빠집니다.' : ''} 위의 현재 매수·매도 코인을 눌러 보세요.`
        : '';
      nb.style.display = nb.innerHTML ? 'block' : 'none';
    }
    if (!changed) renderHead();
    onCross(null);
  }

  async function loadMeta() {
    const [a, b] = await Promise.all([getJson('/api/strategies').catch((e) => ({ __err: e })), getJson('/api/coins').catch((e) => ({ __err: e }))]);
    if (a.__err) setErr('strat', `전략 목록을 불러오지 못했습니다 (${a.__err.message || a.__err}).`);
    else { setErr('strat', ''); st.strategies = a.strategies || []; st.currentId = a.current; st.updated = a.updated; }
    if (b.__err) setErr('coins', `코인 목록을 불러오지 못했습니다 (${b.__err.message || b.__err}).`);
    else { setErr('coins', ''); st.coins = b.coins || []; st.coinMap = {}; st.coins.forEach((c) => { st.coinMap[c.base] = c; }); }
    $('upd').textContent = '갱신 ' + (st.updated ? st.updated.replace('T', ' ').slice(0, 16) : '–') + (MOCK ? ' · 모의 자료' : '');
    if (!st.sid || !st.strategies.some((s) => s.id === st.sid)) st.sid = st.currentId || (st.strategies[0] && st.strategies[0].id) || null;
    renderStrats(); renderCoins(); renderHead();
  }
  async function loadSignalsList() {
    const sid = st.sid; if (!sid) { st.sigList = null; renderSigList(); return; }
    try {
      const j = await getJson(`/api/signals/${encodeURIComponent(sid)}`);
      if (sid !== st.sid) return;
      st.sigList = j; setErr('siglist', '');
    } catch (e) { if (sid === st.sid) setErr('siglist', '현재 신호 목록을 불러오지 못했습니다.'); }
    renderSigList();
  }

  // ---------- 화면 ----------
  function kindBadge(s) {
    if (s.kind === 'frozen') return '<span class="badge ok">고정 후보</span>';
    if (s.kind === 'search_rank') return s.current_rank ? `<span class="badge acc">탐색 전체 ${s.current_rank}위</span>` : '<span class="badge mute">이전 상위 3</span>';
    if (s.is_current_top) return '<span class="badge acc">탐색 1위(자동 갱신)</span>';
    return '<span class="badge mute">이전 1위</span>';
  }
  function renderStrats() {
    const box = $('strats');
    if (!st.strategies.length) { box.textContent = '전략이 없습니다'; return; }
    box.innerHTML = st.strategies.map((s) =>
      `<div class="strat${s.id === st.sid ? ' sel' : ''}" data-id="${esc(s.id)}" role="button" tabindex="0">
        <div class="top"><span class="lab">${esc(s.label || s.id)}</span>${kindBadge(s)}</div>
        <div class="st">${esc(s.status || '')}</div>
        <span class="key" title="눌러서 펼치기">${esc(s.key || '')}</span>
      </div>`).join('');
  }
  function renderSigList() {
    const j = st.sigList;
    const mk = (arr, cls) => (arr && arr.length ? arr.map((x) => { const b = typeof x === 'string' ? x : x.base; return `<button class="chip ${cls}${b === st.base ? ' cur' : ''}" data-b="${esc(b)}" type="button">${esc(b)}</button>`; }).join('') : '<span class="tiny mute">없음</span>');
    $('longs').innerHTML = mk(j && j.longs, '');
    $('shorts').innerHTML = mk(j && j.shorts, 's');
    const q = $('quick');
    if (q) q.innerHTML = j ? `<span class="tiny mute">현재 매수</span>${mk(j.longs, '')}<span class="tiny mute" style="margin-left:6px">매도</span>${mk(j.shorts, 's')}` : '';
    $('sigAt').textContent = j && j.decision_ms ? '· 결정 ' + kst(j.decision_ms) + ' KST' : '';
  }
  function renderCoins() {
    const q = st.q.trim().toUpperCase();
    let list = st.coins;
    if (q) {
      const pre = list.filter((c) => c.base.startsWith(q));
      const inc = list.filter((c) => !c.base.startsWith(q) && c.base.includes(q));
      list = pre.concat(inc);  // 각각 30일 거래대금 순(서버 정렬 유지)
    }
    list = list.slice(0, q ? 60 : 40);
    $('listTitle').textContent = q ? `검색 결과 ${list.length}개` : '유니버스 · 30일 거래대금 순';
    $('coinList').innerHTML = list.length ? list.map((c) =>
      `<button class="crow${c.base === st.base ? ' cur' : ''}" data-b="${esc(c.base)}" type="button"><span>${esc(c.base)}</span><span class="n">${fmtPx(c.last)}</span><span class="n ${c.chg24h >= 0 ? 'pos' : 'neg'}">${fmtPct(c.chg24h)}</span></button>`).join('')
      : '<div class="tiny mute">일치하는 코인이 없습니다</div>';
  }
  function renderHead() {
    const c = st.coinMap[st.base] || {};
    const lastBar = st.bars[st.bars.length - 1];
    const last = c.last != null ? c.last : (lastBar ? lastBar[4] : null);
    let side = '없음', cls = 'mute';
    if (st.decisions.length) { const s = st.decisions[st.decisions.length - 1].side; if (s > 0) { side = '매수'; cls = 'pos'; } else if (s < 0) { side = '매도'; cls = 'neg'; } }
    const sname = (st.strategies.find((s) => s.id === st.sid) || {}).label || st.sid || '–';
    $('head').innerHTML =
      `<span class="nm">${esc(st.base)} <span class="mute small">· USDT 무기한</span></span>` +
      `<span class="px">${fmtPx(last)}</span>` +
      `<span class="stat"><b class="${c.chg24h >= 0 ? 'pos' : 'neg'}">${fmtPct(c.chg24h)}</b><span>24시간 변동</span></span>` +
      `<span class="stat"><b>${fmtBig(c.turnover24h)}</b><span>24시간 거래대금(USDT)</span></span>` +
      `<span class="stat"><b class="${cls}">${side}</b><span>${esc(sname)} 최근 결정${st.decisions.length ? ' · ' + kst(st.decisions[st.decisions.length - 1].t) : ''}</span></span>`;
    document.title = `${st.base} 차트 · V133 연구실`;
  }
  function renderTf() {
    document.querySelectorAll('[data-tf]').forEach((b) => b.classList.toggle('on', b.dataset.tf === st.tf));
    $('btnScale').textContent = st.log ? '로그' : '일반';
    $('btnScale').classList.toggle('on', st.log);
    $('btnVol').classList.toggle('on', st.vol);
  }

  function syncUrl() {
    try {
      const p = new URLSearchParams(location.search);
      if (st.sid) p.set('s', st.sid); p.set('b', st.base); p.set('tf', st.tf);
      history.replaceState(null, '', location.pathname + '?' + p.toString());
    } catch (e) {}
    if (st.sid) LS.set('strategy', st.sid); LS.set('coin', st.base); LS.set('tf', st.tf);
  }

  // ---------- 동작 ----------
  function openCoin(base) { if (!base) return; st.base = base; syncUrl(); renderCoins(); renderSigList(); renderHead(); loadCoin({ reset: true }); }
  function setTf(tf) { if (tf === st.tf) return; st.tf = tf; syncUrl(); renderTf(); loadCoin({ reset: true }); }
  function setStrategy(id) { if (id === st.sid) return; st.sid = id; syncUrl(); renderStrats(); st.sigList = null; renderSigList(); loadSignalsList(); loadCoin({ reset: true }); }

  function bind() {
    $('strats').addEventListener('click', (e) => {
      const k = e.target.closest('.key'); if (k) { k.classList.toggle('open'); e.stopPropagation(); return; }
      const c = e.target.closest('.strat'); if (c) setStrategy(c.dataset.id);
    });
    $('strats').addEventListener('keydown', (e) => { if (e.key === 'Enter') { const c = e.target.closest('.strat'); if (c) setStrategy(c.dataset.id); } });
    const pick = (e) => { const b = e.target.closest('[data-b]'); if (b) { openCoin(b.dataset.b); if (matchMedia('(max-width:900px)').matches) document.body.classList.remove('panel-open'); } };
    $('longs').addEventListener('click', pick); $('shorts').addEventListener('click', pick); $('coinList').addEventListener('click', pick);
    if ($('quick')) $('quick').addEventListener('click', pick);
    $('q').addEventListener('input', (e) => { st.q = e.target.value; renderCoins(); });
    $('q').addEventListener('keydown', (e) => { if (e.key === 'Enter') { const q = st.q.trim().toUpperCase(); if (/^[A-Z0-9]{1,20}$/.test(q)) { const f = st.coins.find((c) => c.base === q) || st.coins.find((c) => c.base.startsWith(q)); openCoin(f ? f.base : q); } } });
    document.querySelectorAll('[data-tf]').forEach((b) => b.addEventListener('click', () => setTf(b.dataset.tf)));
    $('btnScale').addEventListener('click', () => {
      st.log = !st.log; LS.set('scale', st.log ? 'log' : 'normal'); renderTf();
      chart.priceScale('right', 0).applyOptions({ mode: st.log ? LW.PriceScaleMode.Logarithmic : LW.PriceScaleMode.Normal });
    });
    $('btnVol').addEventListener('click', () => { st.vol = !st.vol; LS.set('vol', st.vol ? '1' : '0'); renderTf(); volS.applyOptions({ visible: st.vol }); applyVolMargins(); });
    $('panelBtn').addEventListener('click', () => document.body.classList.toggle('panel-open'));
  }

  // ---------- 새로고침 ----------
  async function refresh() {
    if (document.hidden) return;
    await loadMeta();
    loadSignalsList();
    loadCoin({});
  }

  // ---------- 시작 ----------
  async function start() {
    renderTf(); bind();
    if (!LW || !LW.createChart) { setErr('lib', '차트 라이브러리를 불러오지 못했습니다. 페이지를 새로 고쳐 주세요.'); msgBox('차트를 표시할 수 없습니다'); loadMeta().then(loadSignalsList); return; }
    try { createChart(); } catch (e) { setErr('lib', '차트를 만들지 못했습니다: ' + e.message); return; }
    await loadMeta();
    if (!st.explicitBase && (!st.base || st.base === 'BTC')) {        // default: the strategy's first current long
      await loadSignalsList();
      const l = st.sigList && st.sigList.longs && st.sigList.longs[0];
      st.base = l ? (l.base || l) : 'ETH';
    }
    if (!/^[A-Z0-9]{1,20}$/.test(st.base)) st.base = 'ETH';
    syncUrl(); renderCoins(); renderTf();
    loadSignalsList();
    await loadCoin({ reset: true });
    setInterval(refresh, 60000);
    setInterval(updateCountdown, 1000);
    document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
  }
  start().catch((e) => { setErr('fatal', '시작 중 오류: ' + (e && e.message)); });
})();
