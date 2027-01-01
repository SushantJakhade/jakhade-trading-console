/* Custom dashboard workspace.
   Renders the user's widget layout (validated and stored server-side via
   /api/workspace/layout), lets them add, configure, resize and reorder
   widgets, and keeps each widget refreshed from the existing APIs.
   Relies on the helpers base.html defines: fetchJSON, fetchStatus, poll, fmt, fmtMoney,
   fmtPrice, pnlClass, chartLocalTime, localDay, initSymbolAutocomplete, TA (ta.js),
   and on briefLines (dashboard.html). */
(function () {
  'use strict';

  const COLS = {s: 3, m: 4, l: 6, xl: 8, full: 12};
  const HEIGHTS = {short: 190, medium: 320, tall: 470};
  const FACTOR_ORDER = ['quality', 'value', 'growth', 'health', 'momentum', 'risk'];
  const SIZE_LABEL = {s: 'S', m: 'M', l: 'L', xl: 'XL', full: 'Full'};
  const esc = s => { const n = document.createElement('span'); n.textContent = s == null ? '' : String(s); return n.innerHTML; };
  const pctTxt = v => v == null || !Number.isFinite(v) ? '--' : (v >= 0 ? '+' : '') + v.toFixed(2) + '%';
  const scoreColor = s => s == null ? 'var(--text-dim)' : s >= 65 ? 'var(--green-light)' : s >= 45 ? 'var(--amber)' : 'var(--red)';

  // ── Shared data hub: one request per URL however many widgets use it ──
  const hub = {
    cache: new Map(), inflight: new Map(),
    get(url, ttlMs) {
      const hit = this.cache.get(url);
      if (hit && Date.now() - hit.t < ttlMs) return Promise.resolve(hit.v);
      if (this.inflight.has(url)) return this.inflight.get(url);
      const p = fetchJSON(url).then(v => {
        this.inflight.delete(url);
        if (v && !v._httpError && !v.error) this.cache.set(url, {v, t: Date.now()});
        return v;
      });
      this.inflight.set(url, p);
      return p;
    },
  };
  const status = () => fetchStatus();

  function empty(msg) { return `<div class="ws-empty">${esc(msg)}</div>`; }
  function list(rows) { return `<div class="ws-list">${rows.join('')}</div>`; }

  const lwChart = (el, timeScale) => newChart(el, {
    layout: {background: {color: 'transparent'}, fontSize: 9}, handleScroll: false, handleScale: false, timeScale,
  });

  const KPI = {
    capital: {label: 'Capital', value: s => '₹' + fmt(s.current_capital, 0), sub: s => 'initial ₹' + fmt(s.initial_capital, 0), cls: () => 'c-cream'},
    pnl: {label: 'Total P&L', value: s => fmtMoney(s.total_pnl, 0), sub: s => pctTxt(s.total_return_pct) + ' return', cls: s => pnlClass(s.total_pnl)},
    win_rate: {label: 'Win rate', value: s => (s.wins || 0) + (s.losses || 0) ? (s.win_rate_pct || 0).toFixed(1) + '%' : '--', sub: s => (s.wins || 0) + (s.losses || 0) ? `${s.wins || 0}W / ${s.losses || 0}L` : 'no closed trades yet', cls: s => !((s.wins || 0) + (s.losses || 0)) ? '' : s.win_rate_pct >= 50 ? 'c-green' : 'c-red'},
    profit_factor: {label: 'Profit factor', value: s => fmtPF(s.profit_factor, (s.wins || 0) + (s.losses || 0)), sub: s => s.profit_factor == null && s.wins ? 'no losing trades' : 'gross win / gross loss', cls: s => !((s.wins || 0) + (s.losses || 0)) ? '' : (s.profit_factor == null && s.wins) || s.profit_factor >= 1.5 ? 'c-green' : s.profit_factor >= 1 ? 'c-amber' : 'c-red'},
    drawdown: {label: 'Max drawdown', value: s => (s.max_drawdown_pct || 0).toFixed(1) + '%', sub: s => 'current ' + (s.current_drawdown_pct || 0).toFixed(1) + '%', cls: s => s.max_drawdown_pct > 0 ? 'c-red' : ''},
    open_positions: {label: 'Open positions', value: s => String((s.positions || []).length), sub: s => (s.total_trades || 0) + ' closed trade' + (s.total_trades === 1 ? '' : 's'), cls: () => 'c-amber'},
  };
  const kpiBox = (key, s) => `<div class="ws-kpi"><span class="kpi-label">${KPI[key].label}</span>
    <span class="kpi-value ${KPI[key].cls(s)}">${KPI[key].value(s)}</span><span class="kpi-sub">${KPI[key].sub(s)}</span></div>`;

  // ── Widget registry ──
  // mount(body, cfg, card) -> {refresh(), destroy?()}; `every` = refresh seconds
  const W = {
    portfolio_summary: {
      title: () => 'Portfolio', category: 'Portfolio', desc: 'Capital, P&L, win rate, profit factor, drawdown and open positions.',
      defaults: {w: 'full', h: 'short'}, every: 10,
      mount(body) {
        return {async refresh() {
          const s = await status();
          body.innerHTML = s && !s.error ? `<div class="ws-kpis">${Object.keys(KPI).map(k => kpiBox(k, s)).join('')}</div>` : empty('Engine not running');
        }};
      },
    },
    kpi: {
      name: 'Single KPI', title: c => KPI[c.metric || 'pnl'].label, category: 'Portfolio', desc: 'One portfolio number, large. Pick capital, P&L, win rate, profit factor, drawdown or positions.',
      defaults: {w: 's', h: 'short', config: {metric: 'pnl'}}, every: 10,
      fields: [{key: 'metric', label: 'Metric', type: 'select', options: Object.keys(KPI).map(k => [k, KPI[k].label])}],
      mount(body, cfg) {
        return {async refresh() {
          const s = await status();
          body.innerHTML = s && !s.error ? `<div class="ws-kpi-big">${kpiBox(cfg.metric || 'pnl', s)}</div>` : empty('Engine not running');
        }};
      },
    },
    equity: {
      title: () => 'Equity curve', category: 'Portfolio', desc: 'Capital after every closed trade since the account began.',
      defaults: {w: 'xl', h: 'medium'}, every: 30,
      mount(body, cfg, card) {
        body.innerHTML = '<div class="ws-fill"></div>';
        const chart = lwChart(body.firstChild, {timeVisible: true});
        const series = chart.addAreaSeries({topColor: 'rgba(46,125,80,.3)', bottomColor: 'rgba(46,125,80,.02)', lineColor: '#2E7D50', lineWidth: 2, priceFormat: RUPEE_AXIS});
        return {
          async refresh() {
            const eq = await hub.get('/api/equity', 10000);
            if (!Array.isArray(eq)) return;
            const byTime = new Map();
            eq.forEach(p => { if (Number.isFinite(p.time) && Number.isFinite(p.capital)) byTime.set(chartLocalTime(p.time), p.capital); });
            const data = [...byTime].sort((a, b) => a[0] - b[0]).map(([time, value]) => ({time, value}));
            series.setData(data);
            chart.timeScale().fitContent();
            if (data.length) card.badge('₹' + fmt(data[data.length - 1].value, 0));
          },
          destroy() { chart.remove(); },
        };
      },
    },
    positions: {
      title: () => 'Open positions', category: 'Portfolio', desc: 'Live paper positions with entry, stop, target and unrealized P&L.',
      defaults: {w: 'l', h: 'medium'}, every: 10,
      mount(body, cfg, card) {
        return {async refresh() {
          const s = await status();
          const pos = s && Array.isArray(s.positions) ? s.positions : [];
          card.badge(String(pos.length));
          body.innerHTML = pos.length ? list(pos.map(p => `<div class="ws-row">
            <span class="ws-sym"><a href="/chart?symbol=${encodeURIComponent(p.symbol)}">${esc(p.symbol)}</a> <span class="trade-side ${(p.side || '').toLowerCase()}">${esc(p.side)}</span></span>
            <span class="ws-dim">E ${fmtPrice(p.entry_price)} · SL ${fmtPrice(p.stop_loss)} · T1 ${fmtPrice(p.target_1)}</span>
            <span class="${pnlClass(p.unrealized_pnl || 0)}">${p.unrealized_pnl == null ? 'OPEN' : fmtMoney(p.unrealized_pnl)}</span></div>`)) : empty('No open positions');
        }};
      },
    },
    trades: {
      title: () => 'Recent trades', category: 'Portfolio', desc: 'Latest closed paper trades.',
      defaults: {w: 'l', h: 'medium'}, every: 15,
      mount(body, cfg, card) {
        return {async refresh() {
          const t = await hub.get('/api/trades', 8000);
          const rows = Array.isArray(t) ? t.slice(-40).reverse() : [];
          card.badge(String(Array.isArray(t) ? t.length : 0));
          body.innerHTML = rows.length ? list(rows.map(x => `<div class="ws-row">
            <span class="ws-sym">${esc(x.symbol)} <span class="trade-side ${(x.side || '').toLowerCase()}">${esc(x.side)}</span></span>
            <span class="ws-dim">${fmtPrice(x.entry)} → ${fmtPrice(x.exit)} · ${esc(x.reason || '')}</span>
            <span class="${pnlClass(x.pnl || 0)}">${fmtMoney(x.pnl || 0)}</span></div>`)) : empty('No closed trades yet');
        }};
      },
    },
    sj_brief: {
      title: () => 'SJ brief', category: 'Portfolio', desc: "SJ paper book: orders for the next open, what it holds, the market and this week's events.",
      defaults: {w: 'l', h: 'medium'}, every: 120,
      mount(body, cfg, card) {
        return {async refresh() {
          const b = await hub.get('/api/sj/brief', 60000);
          if (!b || b.error) { body.innerHTML = empty(b && b.error || 'Unavailable'); return; }
          card.badge(b.summary.open_positions + ' held');
          body.innerHTML = `<div class="ws-pad"><div class="ws-verdict" style="font-size:15px;margin-bottom:8px;">${esc(b.title)}</div>${briefLines(b.lines)}<a class="ws-link" href="/sj">SJ page →</a></div>`;
        }};
      },
    },
    signals: {
      title: () => 'Signal feed', category: 'Portfolio', desc: 'Most recent strategy signals from the engine.',
      defaults: {w: 'l', h: 'medium'}, every: 15,
      mount(body, cfg, card) {
        return {async refresh() {
          const s = await hub.get('/api/signals', 8000);
          const rows = Array.isArray(s) ? s.slice(0, 40) : [];
          card.badge(String(rows.length));
          body.innerHTML = rows.length ? list(rows.map(x => `<div class="ws-row ws-wrap">${esc(typeof x === 'string' ? x : (x.message || x.reason || JSON.stringify(x)))}</div>`)) : empty('No signals yet');
        }};
      },
    },
    strategies: {
      title: () => 'Strategies', category: 'Portfolio', desc: 'Enable or pause strategies (administrators).',
      defaults: {w: 'm', h: 'medium'}, every: 30,
      mount(body, cfg, card) {
        const inst = {async refresh() {
          const s = await hub.get('/api/strategies', 5000);
          if (!Array.isArray(s)) { body.innerHTML = empty('Unavailable'); return; }
          card.badge(s.filter(x => x.enabled).length + '/' + s.length);
          body.innerHTML = list(s.map(x => `<label class="ws-row" style="cursor:pointer;">
            <span class="ws-sym">${esc(x.name)}<br><span class="ws-dim">${esc(x.id)} · ${esc(x.category || '')}</span></span><span></span>
            <span class="toggle"><input type="checkbox" data-strat="${esc(x.id)}" ${x.enabled ? 'checked' : ''}><span class="toggle-track"></span><span class="toggle-thumb"></span></span></label>`));
        }};
        body.addEventListener('change', async e => {
          const id = e.target.dataset.strat;
          if (!id) return;
          const r = await fetchJSON('/api/strategy/toggle', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({strategy: id, enabled: e.target.checked})});
          if (!r || r._httpError) { e.target.checked = !e.target.checked; card.flash(r && r.error || 'Toggle failed'); }
          hub.cache.delete('/api/strategies');
          inst.refresh();
        });
        return inst;
      },
    },
    market_overview: {
      title: () => 'Market overview', category: 'Markets', desc: 'Indices, crypto, gold, crude, VIX and USD/INR.',
      defaults: {w: 'full', h: 'short'}, every: 30,
      mount(body, cfg, card) {
        const inst = {async refresh() {
          const d = await hub.get('/api/market/overview', 15000);
          if (!d || !Array.isArray(d.indices)) return;
          if (!d.indices.length) {
            body.innerHTML = empty(d.refreshing ? 'Loading quotes…' : 'No quotes');
            if (d.refreshing) { hub.cache.delete('/api/market/overview'); setTimeout(() => inst.refresh(), 3000); }
            return;
          }
          card.badge(d.stale ? 'delayed' : 'live');
          body.innerHTML = `<div class="ws-tiles">${d.indices.map(i => `<div class="ws-tile"><span class="kpi-label">${esc(i.name)}</span>
            <span class="ws-tile-px">${i.price >= 1000 ? fmt(i.price, 0) : fmt(i.price, 2)}</span>
            <span class="${i.change_pct >= 0 ? 'c-green' : 'c-red'}">${i.change_pct >= 0 ? '▲' : '▼'} ${Math.abs(i.change_pct).toFixed(2)}%</span></div>`).join('')}</div>`;
        }};
        return inst;
      },
    },
    movers: {
      title: () => 'Top movers', category: 'Markets', desc: 'Biggest gainers and losers in the watchlist.',
      defaults: {w: 'm', h: 'medium'}, every: 60,
      mount(body) {
        return {async refresh() {
          const d = await hub.get('/api/market/movers', 30000);
          const rows = d && d.all ? d.all.slice().sort((a, b) => Math.abs(b.change_pct) - Math.abs(a.change_pct)) : [];
          body.innerHTML = rows.length ? list(rows.map(m => `<div class="ws-row">
            <span class="ws-sym"><a href="/chart?symbol=${encodeURIComponent(m.symbol)}">${esc(m.symbol)}</a></span>
            <span class="ws-dim">${fmtPrice(m.price)} · ${esc(m.market)}</span>
            <span class="${m.change_pct >= 0 ? 'c-green' : 'c-red'}">${pctTxt(m.change_pct)}</span></div>`)) : empty('No movers');
        }};
      },
    },
    sectors: {
      title: () => 'Sector performance', category: 'Markets', desc: 'NSE sector indices, day change.',
      defaults: {w: 'm', h: 'medium'}, every: 120,
      mount(body) {
        return {async refresh() {
          const d = await hub.get('/api/market/sectors', 60000);
          if (!Array.isArray(d) || !d.length) { body.innerHTML = empty('No sector data'); return; }
          const max = Math.max(...d.map(s => Math.abs(s.change_pct)), 0.1);
          body.innerHTML = list(d.map(s => `<div class="ws-row ws-bar-row"><span class="ws-dim">${esc(s.sector.replace('NIFTY ', ''))}</span>
            <span class="ws-bar"><span style="width:${Math.abs(s.change_pct) / max * 100}%;background:${s.change_pct >= 0 ? 'var(--green)' : 'var(--red)'}"></span></span>
            <span class="${s.change_pct >= 0 ? 'c-green' : 'c-red'}">${pctTxt(s.change_pct)}</span></div>`));
        }};
      },
    },
    heatmap: {
      name: 'Heatmap', title: c => 'Heatmap · ' + ({nse_stocks: 'NSE', us_stocks: 'US', crypto: 'Crypto', sectors: 'Sectors'}[c.group || 'nse_stocks']),
      category: 'Markets', desc: 'The 40 biggest moves of the day in a market group, as a colour grid.',
      defaults: {w: 'l', h: 'medium', config: {group: 'nse_stocks'}}, every: 60,
      fields: [{key: 'group', label: 'Market', type: 'select', options: [['nse_stocks', 'NSE stocks'], ['us_stocks', 'US stocks'], ['crypto', 'Crypto'], ['sectors', 'NSE sectors']]}],
      mount(body, cfg) {
        return {async refresh() {
          const d = await hub.get(`/api/heatmap?group=${cfg.group || 'nse_stocks'}&period=1d`, 45000);
          if (!Array.isArray(d) || !d.length) { body.innerHTML = empty('No data'); return; }
          const color = p => { const t = Math.max(-1, Math.min(1, p / 4)); return t >= 0 ? `rgba(46,125,80,${0.25 + t * 0.6})` : `rgba(220,53,69,${0.25 - t * 0.6})`; };
          body.innerHTML = `<div class="ws-heat">${d.sort((a, b) => Math.abs(b.change_pct) - Math.abs(a.change_pct)).slice(0, 40).map(x => `<a class="ws-heat-cell" style="background:${color(x.change_pct)}" href="/chart?symbol=${encodeURIComponent(x.ticker)}"><b>${esc(x.symbol)}</b><span>${pctTxt(x.change_pct)}</span></a>`).join('')}</div>`;
        }};
      },
    },
    watchlist: {
      title: () => 'Watchlist', category: 'Markets', desc: 'Your symbols with last price and day change. Click to chart.',
      defaults: {w: 'm', h: 'tall', config: {symbols: ['^NSEI', 'RELIANCE', 'HDFCBANK', 'INFY', 'BTC-USD']}}, every: 30,
      fields: [{key: 'symbols', label: 'Symbols (comma separated, max 12)', type: 'symbols'}],
      mount(body, cfg) {
        const syms = (cfg.symbols || []).slice(0, 12);
        return {async refresh() {
          if (!syms.length) { body.innerHTML = empty('Add symbols in settings ⚙'); return; }
          const d = await hub.get('/api/quotes?symbols=' + encodeURIComponent(syms.join(',')), 20000);
          if (!Array.isArray(d)) return;
          body.innerHTML = list(d.map(q => `<a class="ws-row" href="/chart?symbol=${encodeURIComponent(q.symbol)}">
            <span class="ws-sym">${esc(q.symbol)}</span><span>${q.price != null ? fmtPrice(q.price) : '--'}</span>
            <span class="${(q.change_pct || 0) >= 0 ? 'c-green' : 'c-red'}">${q.error ? 'n/a' : pctTxt(q.change_pct)}</span></a>`));
        }};
      },
    },
    mini_chart: {
      name: 'Mini chart', title: c => (c.symbol || 'RELIANCE') + ' · ' + ({'15m': '15m', '1h': '1H', '1d': '1D', '1wk': '1W'}[c.interval || '1d']),
      category: 'Research', desc: 'Candlestick chart with EMA 20/50 for any symbol.',
      defaults: {w: 'l', h: 'medium', config: {symbol: 'RELIANCE', interval: '1d'}}, every: 60,
      fields: [{key: 'symbol', label: 'Symbol', type: 'symbol'},
               {key: 'interval', label: 'Interval', type: 'select', options: [['15m', '15 minutes'], ['1h', '1 hour'], ['1d', 'Daily'], ['1wk', 'Weekly']]}],
      mount(body, cfg, card) {
        const sym = cfg.symbol || 'RELIANCE', iv = cfg.interval || '1d';
        body.innerHTML = '<a class="ws-open" title="Open in Pro Chart">⤢</a><div class="ws-fill"></div>';
        body.firstChild.href = `/chart?symbol=${encodeURIComponent(sym)}&interval=${iv}`;
        const chart = lwChart(body.lastChild, {timeVisible: iv === '15m' || iv === '1h'});
        const candles = chart.addCandlestickSeries({upColor: '#2E7D50', downColor: '#DC3545', borderUpColor: '#3DA06A', borderDownColor: '#DC3545', wickUpColor: '#3DA06A', wickDownColor: '#DC3545'});
        const e20 = chart.addLineSeries({color: '#E8A317', lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false});
        const e50 = chart.addLineSeries({color: '#4A90D9', lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false});
        let fitted = false;
        return {
          async refresh() {
            const d = await hub.get(`/api/chart/${encodeURIComponent(sym)}?interval=${iv}`, 30000);
            if (!d || d.error || !d.bars || !d.bars.length) { card.badge('no data'); return; }
            const bars = d.bars.slice(-180);
            candles.setData(bars.map(b => ({time: b.time, open: b.open, high: b.high, low: b.low, close: b.close})));
            const c = bars.map(b => b.close);
            const ln = v => bars.map((b, i) => v[i] == null ? {time: b.time} : {time: b.time, value: v[i]});
            e20.setData(ln(TA.ema(c, 20)));
            e50.setData(ln(TA.ema(c, 50)));
            if (!fitted) { chart.timeScale().fitContent(); fitted = true; }
            const last = c[c.length - 1], prev = c.length > 1 ? c[c.length - 2] : last;
            card.badge(`${fmtPrice(last)} ${pctTxt((last / prev - 1) * 100)}`, last >= prev ? 'c-green' : 'c-red');
          },
          destroy() { chart.remove(); },
        };
      },
    },
    stock_snapshot: {
      name: 'Stock snapshot', title: c => 'Snapshot · ' + (c.symbol || 'RELIANCE'), category: 'Research',
      desc: 'Valuation, quality and the model factor scores for one company.',
      defaults: {w: 'l', h: 'tall', config: {symbol: 'RELIANCE'}}, every: 900,
      fields: [{key: 'symbol', label: 'Symbol', type: 'symbol'}],
      mount(body, cfg, card) {
        const sym = cfg.symbol || 'RELIANCE';
        return {async refresh() {
          const d = await hub.get('/api/research/' + encodeURIComponent(sym), 600000);
          if (!d || d.error) { body.innerHTML = empty(d && d.error || 'Research unavailable'); return; }
          const m = d.metrics, s = d.scores, px = d.price;
          card.badge(s.view, s.composite >= 65 ? 'c-green' : s.composite >= 45 ? 'c-amber' : 'c-red');
          const facts = [['P/E', m.pe, 'x'], ['Fwd P/E', m.forward_pe, 'x'], ['EV/EBITDA', m.ev_ebitda, 'x'], ['ROE', m.roe, '%'],
            ['Op. margin', m.operating_margin, '%'], ['Rev. CAGR', m.revenue_cagr, '%'], ['D/E', m.debt_to_equity, 'x'], ['Div. yield', m.dividend_yield, '%']];
          body.innerHTML = `<div class="ws-snap">
            <div class="ws-snap-head"><div><div class="ws-snap-name">${esc(d.profile.name)}</div><div class="ws-dim">${esc(d.profile.sector || d.market)}${d.profile.industry ? ' › ' + esc(d.profile.industry) : ''}</div></div>
              <div style="text-align:right"><div class="ws-snap-px">${fmtPrice(px.last)}</div><div class="${(px.change_pct || 0) >= 0 ? 'c-green' : 'c-red'}">${pctTxt(px.change_pct)}</div></div></div>
            <div class="ws-facts">${facts.map(([k, v, u]) => `<div><span class="kpi-label">${k}</span><b>${v == null ? '--' : v.toFixed(u === '%' ? 1 : 2) + (u === '%' ? '%' : '×')}</b></div>`).join('')}</div>
            ${FACTOR_ORDER.filter(k => s.factors[k]).map(k => [k, s.factors[k]]).map(([k, f]) => `<div class="ws-bar-row ws-row"><span class="ws-dim" style="text-transform:capitalize">${k}</span>
              <span class="ws-bar"><span style="width:${f.score || 0}%;background:${scoreColor(f.score)}"></span></span><span style="color:${scoreColor(f.score)}">${f.score == null ? 'n/a' : Math.round(f.score)}</span></div>`).join('')}
            <a class="ws-link" href="/research?symbol=${encodeURIComponent(sym)}">Full tear sheet →</a></div>`;
        }};
      },
    },
    analyst_view: {
      name: 'Street view', title: c => 'Street view · ' + (c.symbol || 'RELIANCE'), category: 'Research',
      desc: 'Analyst consensus, price targets and the next results date.',
      defaults: {w: 'm', h: 'medium', config: {symbol: 'RELIANCE'}}, every: 900,
      fields: [{key: 'symbol', label: 'Symbol', type: 'symbol'}],
      mount(body, cfg) {
        const sym = cfg.symbol || 'RELIANCE';
        return {async refresh() {
          const d = await hub.get('/api/research/' + encodeURIComponent(sym), 600000);
          if (!d || d.error) { body.innerHTML = empty(d && d.error || 'Unavailable'); return; }
          const c = d.consensus, b = c.breakdown || {}, total = Object.values(b).reduce((a, v) => a + v, 0);
          const colors = {strongBuy: '#2E7D50', buy: '#3DA06A', hold: '#E8A317', sell: '#c0392b', strongSell: '#DC3545'};
          body.innerHTML = c.analysts ? `<div class="ws-pad">
            <div class="ws-verdict" style="text-transform:capitalize">${esc(c.recommendation || '--')}</div>
            <div class="ws-dim">${c.analysts} analysts · mean ${c.recommendation_mean ?? '--'} (1 strong buy … 5 sell)</div>
            ${total ? `<div class="ws-dist">${Object.entries(colors).map(([k, col]) => b[k] ? `<span style="width:${b[k] / total * 100}%;background:${col}" title="${k}: ${b[k]}"></span>` : '').join('')}</div>` : ''}
            <div class="ws-facts" style="grid-template-columns:repeat(3,1fr)"><div><span class="kpi-label">Low</span><b>${fmtPrice(c.target_low)}</b></div>
              <div><span class="kpi-label">Mean</span><b>${fmtPrice(c.target_mean)}</b></div><div><span class="kpi-label">High</span><b>${fmtPrice(c.target_high)}</b></div></div>
            <div class="ws-dim" style="margin-top:8px">Implied to mean target: <b class="${pnlClass(c.upside_pct || 0)}">${pctTxt(c.upside_pct)}</b>${d.events && d.events.next_earnings ? ` · results ${esc(d.events.next_earnings)}` : ''}</div></div>`
            : empty('No analyst coverage');
        }};
      },
    },
    risk_summary: {
      title: () => 'Risk', category: 'Risk', desc: 'Risk score, VaR / CVaR, Kelly sizing and drawdown for the paper book.',
      defaults: {w: 'm', h: 'medium'}, every: 60,
      mount(body, cfg, card) {
        return {async refresh() {
          const r = await hub.get('/api/risk/summary', 30000);
          if (!r || r.error) { body.innerHTML = empty('Unavailable'); return; }
          const sc = (r.risk_score || {}).score || 0, rating = (r.risk_score || {}).rating || '--';
          const col = sc < 25 ? 'var(--green-light)' : sc < 50 ? 'var(--amber)' : 'var(--red)';
          card.badge(rating);
          body.innerHTML = `<div class="ws-pad"><div class="ws-risk"><div class="ws-risk-score" style="color:${col}">${sc}<small>/100</small></div>
            <div class="ws-facts" style="grid-template-columns:1fr 1fr;flex:1">
              <div><span class="kpi-label">VaR 95%</span><b class="c-red">${rupees((r.var || {})['95']?.var_amount || 0)}</b></div>
              <div><span class="kpi-label">CVaR 95%</span><b class="c-red">${rupees((r.cvar || {})['95'] || 0)}</b></div>
              <div><span class="kpi-label">Half Kelly</span><b>${(((r.kelly || {}).half_kelly || 0) * 100).toFixed(1)}%</b></div>
              <div><span class="kpi-label">Max DD</span><b class="c-red">${((r.drawdown || {}).max_drawdown || 0).toFixed(1)}%</b></div></div></div>
            <div class="ws-dim" style="margin-top:8px">${r.total_trades} trades · current drawdown ${((r.drawdown || {}).current_drawdown || 0).toFixed(1)}%</div>
            <a class="ws-link" href="/risk">Risk manager →</a></div>`;
        }};
      },
    },
    news: {
      title: () => 'News sentinel', category: 'Risk', desc: 'Headline-risk regime and the stories driving it.',
      defaults: {w: 'l', h: 'medium'}, every: 60,
      mount(body, cfg, card) {
        return {async refresh() {
          const n = await hub.get('/api/risk/news-panic', 30000);
          if (!n || n.error) { body.innerHTML = empty('Unavailable'); return; }
          const lvl = n.level || 'UNKNOWN';
          card.badge(lvl, lvl === 'PANIC' || lvl === 'CAUTION' ? 'c-red' : lvl === 'WATCH' ? 'c-amber' : 'c-green');
          const action = lvl === 'PANIC' ? 'New paper entries are paused.' : lvl === 'CAUTION' ? 'New paper entries are limited to 50% size.'
            : 'No paper-trading restriction is active.';
          const arts = n.articles || [];
          const safeUrl = u => /^https?:\/\//i.test(u || '') ? u : null;
          body.innerHTML = `<div class="ws-pad ws-dim" style="padding-bottom:6px">${esc(action)} Score ${n.score ?? 0} from ${n.source_count ?? 0} source(s).</div>` + (arts.length ? list(arts.slice(0, 12).map(a =>
            `<div class="ws-row ws-wrap"><span>${safeUrl(a.url) ? `<a href="${esc(a.url)}" target="_blank" rel="noopener noreferrer">${esc(a.title)}</a>` : esc(a.title)}</span><span class="ws-dim">${esc(a.source || '')}</span></div>`)) : empty('No risk headlines'));
        }};
      },
    },
    calendar: {
      title: () => 'Upcoming events', category: 'Risk', desc: 'Central bank, macro data, expiries and earnings in the next 14 days.',
      defaults: {w: 'l', h: 'medium'}, every: 1800,
      mount(body) {
        function draw(...lists) {
          const now = new Date(), today = localDay(now), horizon = localDay(new Date(now.getTime() + 14 * 86400000));
          const byId = new Map(lists.flat().filter(e => e && e.date >= today && e.date <= horizon).map(e => [e.id, e]));
          const ev = [...byId.values()].sort((x, y) => x.date.localeCompare(y.date));
          body.innerHTML = ev.length ? list(ev.map(e => `<div class="ws-row"><span class="ws-sym" style="min-width:70px">${esc(dayLabel(e.date))}</span>
            <span>${esc(e.title)}</span><span class="tag ${e.importance === 'high' ? 'tag-red' : ''}" style="font-size:8px">${esc(e.category || '')}</span></div>`)) : empty('No events in the next 14 days');
        }
        return {async refresh() {
          const now = new Date(), next = new Date(now.getFullYear(), now.getMonth() + 1, 1);
          const months = await Promise.all([now, next].map(d =>
            hub.get(`/api/calendar?year=${d.getFullYear()}&month=${d.getMonth() + 1}`, 600000)));
          draw(...months);
          draw(...months, await hub.get('/api/calendar/earnings', 3600000));   // Yahoo answers later than the rest
        }};
      },
    },
  };

  // ── Workspace ──
  const state = {layout: JSON.parse(JSON.stringify(window.JTC_WORKSPACE.layout)), presets: window.JTC_WORKSPACE.presets || {},
                 instances: new Map(), editing: false, undo: null};
  const grid = () => document.getElementById('customView');
  let saveTimer = null;

  function setSaved(text, cls) {
    const el = document.getElementById('wsSaved');
    el.textContent = text; el.className = 'ws-saved ' + (cls || '');
  }

  function save() {
    clearTimeout(saveTimer);
    setSaved('Saving…');
    saveTimer = setTimeout(async () => {
      const r = await fetchJSON('/api/workspace/layout', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(state.layout)});
      if (r && r.ok) { setSaved('Saved ✓', 'c-green'); }
      else { setSaved((r && r.error) || 'Save failed', 'c-red'); }
    }, 500);
  }

  function newId() { return 'w-' + Math.random().toString(36).slice(2, 10); }

  function mountWidget(w) {
    const def = W[w.type];
    const el = document.createElement('section');
    el.className = 'ws-card card';
    el.dataset.id = w.id;
    el.innerHTML = `<div class="ws-head">
        <span class="ws-drag" title="Drag to move (Edit layout)">⠿</span>
        <span class="card-title ws-title"></span><span class="ws-badge"></span>
        <span class="ws-tools">
          ${def.fields ? '<button data-act="config" title="Settings">⚙</button>' : ''}
          <button data-act="size" title="Width">${SIZE_LABEL[w.w]}</button>
          <button data-act="height" title="Height">↕</button>
          <button data-act="left" title="Move earlier">◀</button><button data-act="right" title="Move later">▶</button>
          <button data-act="remove" title="Remove widget">✕</button>
        </span></div>
      <div class="ws-config" hidden></div>
      <div class="ws-body"></div>`;
    applySize(el, w);
    el.querySelector('.ws-title').textContent = def.title(w.config || {});
    const card = {
      badge(text, cls) { const b = el.querySelector('.ws-badge'); b.textContent = text || ''; b.className = 'ws-badge ' + (cls || ''); },
      flash(msg) { card.badge(msg, 'c-red'); },
    };
    el._card = card;
    startInstance(el, w);
    return el;
  }

  function startInstance(el, w) {
    stopInstance(w.id);
    const def = W[w.type];
    const body = el.querySelector('.ws-body');
    body.innerHTML = '<div class="ws-empty"><span class="spinner"></span></div>';
    let inst;
    try { inst = def.mount(body, w.config || {}, el._card) || {}; }
    catch (e) { body.innerHTML = empty('Widget failed: ' + e.message); return; }
    const run = () => Promise.resolve(inst.refresh && inst.refresh()).catch(e => { body.innerHTML = empty('Error: ' + e.message); });
    run();
    inst._stop = poll(run, def.every || 60);
    state.instances.set(w.id, inst);
  }

  function stopInstance(id) {
    const inst = state.instances.get(id);
    if (!inst) return;
    inst._stop();
    try { inst.destroy && inst.destroy(); } catch (_) {}
    state.instances.delete(id);
  }

  function applySize(el, w) {
    el.style.gridColumn = `span ${COLS[w.w] || 4}`;
    el.style.height = (HEIGHTS[w.h] || 320) + 'px';
    const sizeBtn = el.querySelector('[data-act=size]');
    if (sizeBtn) sizeBtn.textContent = SIZE_LABEL[w.w];
  }

  function render() {
    [...state.instances.keys()].forEach(stopInstance);
    const g = grid();
    g.innerHTML = '';
    if (!state.layout.widgets.length) {
      g.innerHTML = `<div class="ws-blank card"><p>Your workspace is empty.</p><p class="ws-dim">Add widgets or start from a desk layout.</p>
        <button class="btn btn-primary btn-sm" data-open-gallery>+ Add widget</button></div>`;
      return;
    }
    state.layout.widgets.forEach(w => g.appendChild(mountWidget(w)));
    setEditing(state.editing);
  }

  function widgetById(id) { return state.layout.widgets.find(w => w.id === id); }

  function moveWidget(id, toIndex) {
    const ws = state.layout.widgets, from = ws.findIndex(w => w.id === id);
    if (from < 0) return;
    const [w] = ws.splice(from, 1);
    ws.splice(Math.max(0, Math.min(ws.length, toIndex)), 0, w);
    reorderDom();
    save();
  }

  // Re-append existing nodes in layout order; moving (not rebuilding) keeps live charts.
  function reorderDom() {
    const g = grid();
    state.layout.widgets.forEach(w => { const el = g.querySelector(`[data-id="${w.id}"]`); if (el) g.appendChild(el); });
  }

  function cycle(arr, value) { return arr[(arr.indexOf(value) + 1) % arr.length]; }

  function onAction(el, act) {
    const w = widgetById(el.dataset.id);
    if (!w) return;
    const i = state.layout.widgets.indexOf(w);
    if (act === 'remove') { stopInstance(w.id); state.layout.widgets.splice(i, 1); el.remove(); if (!state.layout.widgets.length) render(); save(); }
    else if (act === 'size') { w.w = cycle(Object.keys(COLS), w.w); applySize(el, w); save(); }
    else if (act === 'height') { w.h = cycle(Object.keys(HEIGHTS), w.h); applySize(el, w); save(); }
    else if (act === 'left' && i > 0) { moveWidget(w.id, i - 1); }
    else if (act === 'right' && i < state.layout.widgets.length - 1) { moveWidget(w.id, i + 1); }
    else if (act === 'config') { toggleConfig(el, w); }
  }

  function toggleConfig(el, w) {
    const box = el.querySelector('.ws-config');
    if (!box.hidden) { box.hidden = true; return; }
    const def = W[w.type], cfg = w.config || {};
    const uid = 'cfg-' + w.id;
    box.innerHTML = def.fields.map((f, n) => {
      const id = `${uid}-${n}`;
      if (f.type === 'select') return `<label>${f.label}<select class="input" data-key="${f.key}">${f.options.map(([v, l]) => `<option value="${v}" ${cfg[f.key] === v ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select></label>`;
      if (f.type === 'symbols') return `<label>${f.label}<input class="input" data-key="${f.key}" data-kind="symbols" value="${esc((cfg[f.key] || []).join(', '))}"></label>`;
      return `<label>${f.label}<span class="sym-autocomplete"><input class="input" id="${id}" data-key="${f.key}" value="${esc(cfg[f.key] || '')}" autocomplete="off"><div class="sym-dropdown" id="${id}-dd"></div></span></label>`;
    }).join('') + '<div class="ws-config-actions"><button class="btn btn-sm btn-primary" data-cfg="apply">Apply</button><button class="btn btn-sm" data-cfg="cancel">Cancel</button></div>';
    box.hidden = false;
    def.fields.forEach((f, n) => {
      if (f.type === 'symbol') initSymbolAutocomplete(`${uid}-${n}`, `${uid}-${n}-dd`, sym => { setTimeout(() => { document.getElementById(`${uid}-${n}`).value = sym; }, 0); });
    });
    box.onclick = e => {
      const b = e.target.closest('[data-cfg]');
      if (!b) return;
      if (b.dataset.cfg === 'apply') {
        const next = Object.assign({}, cfg);
        box.querySelectorAll('[data-key]').forEach(inp => {
          const v = inp.value.trim();
          if (inp.dataset.kind === 'symbols') next[inp.dataset.key] = v.split(',').map(s => s.trim().toUpperCase()).filter(Boolean).slice(0, 12);
          else if (inp.tagName === 'SELECT') next[inp.dataset.key] = v;
          else if (v) next[inp.dataset.key] = v.toUpperCase();
        });
        w.config = next;
        el.querySelector('.ws-title').textContent = W[w.type].title(next);
        startInstance(el, w);
        save();
      }
      box.hidden = true;
    };
  }

  // Drag and drop (active in edit mode)
  let dragId = null;
  function setEditing(on) {
    state.editing = on;
    const g = grid();
    g.classList.toggle('editing', on);
    g.querySelectorAll('.ws-card').forEach(c => { c.draggable = on; });
    const btn = document.getElementById('wsEdit');
    btn.classList.toggle('btn-primary', on);
    btn.textContent = on ? 'Done' : 'Edit layout';
  }

  function bindGrid() {
    const g = grid();
    g.addEventListener('click', e => {
      if (e.target.closest('[data-open-gallery]')) { openGallery(); return; }
      const b = e.target.closest('[data-act]');
      if (b) onAction(b.closest('.ws-card'), b.dataset.act);
    });
    g.addEventListener('dragstart', e => {
      const c = e.target.closest('.ws-card');
      if (!c || !state.editing) return;
      dragId = c.dataset.id; c.classList.add('dragging');
      e.dataTransfer.effectAllowed = 'move';
      try { e.dataTransfer.setData('text/plain', dragId); } catch (_) {}
    });
    g.addEventListener('dragend', e => { const c = e.target.closest('.ws-card'); if (c) c.classList.remove('dragging'); g.querySelectorAll('.drop-before,.drop-after').forEach(x => x.classList.remove('drop-before', 'drop-after')); dragId = null; });
    g.addEventListener('dragover', e => {
      if (!dragId) return;
      const c = e.target.closest('.ws-card');
      if (!c || c.dataset.id === dragId) return;
      e.preventDefault();
      const r = c.getBoundingClientRect(), after = e.clientX > r.left + r.width / 2;
      g.querySelectorAll('.drop-before,.drop-after').forEach(x => x.classList.remove('drop-before', 'drop-after'));
      c.classList.add(after ? 'drop-after' : 'drop-before');
    });
    g.addEventListener('drop', e => {
      if (!dragId) return;
      const c = e.target.closest('.ws-card');
      if (!c || c.dataset.id === dragId) return;
      e.preventDefault();
      const after = c.classList.contains('drop-after');
      const ws = state.layout.widgets, from = ws.findIndex(w => w.id === dragId);
      const [moved] = ws.splice(from, 1);
      let to = ws.findIndex(w => w.id === c.dataset.id) + (after ? 1 : 0);
      ws.splice(to, 0, moved);
      reorderDom();
      save();
    });
  }

  // Gallery
  function openGallery() {
    const drawer = document.getElementById('wsDrawer');
    const cats = {};
    Object.entries(W).forEach(([type, def]) => { (cats[def.category] = cats[def.category] || []).push([type, def]); });
    drawer.querySelector('.ws-drawer-body').innerHTML = Object.entries(cats).map(([cat, items]) => `<div class="ws-cat">${cat}</div>` +
      items.map(([type, def]) => `<div class="ws-gal"><div><b>${esc(def.name || def.title((def.defaults || {}).config || {}))}</b><p>${esc(def.desc)}</p></div>
        <button class="btn btn-sm" data-add="${type}">Add</button></div>`).join('')).join('');
    drawer.classList.add('open');
  }
  function closeGallery() { document.getElementById('wsDrawer').classList.remove('open'); }

  function addWidget(type) {
    const def = W[type], d = def.defaults || {};
    const w = {id: newId(), type, w: d.w || 'm', h: d.h || 'medium', config: JSON.parse(JSON.stringify(d.config || {}))};
    const wasEmpty = !state.layout.widgets.length;
    state.layout.widgets.push(w);
    if (wasEmpty) render(); else { const el = mountWidget(w); grid().appendChild(el); el.draggable = state.editing; }
    save();
    const el = grid().querySelector(`[data-id="${w.id}"]`);
    if (el) { el.scrollIntoView({behavior: 'smooth', block: 'center'}); el.classList.add('ws-new'); setTimeout(() => el.classList.remove('ws-new'), 1500); }
  }

  function applyPreset(name) {
    const p = state.presets[name];
    if (!p) return;
    state.undo = JSON.parse(JSON.stringify(state.layout.widgets));
    state.layout.widgets = JSON.parse(JSON.stringify(p.widgets));
    render(); save();
    const el = document.getElementById('wsSaved');
    setTimeout(() => {
      el.innerHTML = `Applied ${esc(p.label)} · <a href="#" id="wsUndo">Undo</a>`;
      el.className = 'ws-saved';
      document.getElementById('wsUndo').onclick = ev => { ev.preventDefault(); if (state.undo) { state.layout.widgets = state.undo; state.undo = null; render(); save(); } };
    }, 900);
  }

  function renderPresetMenu() {
    document.getElementById('wsPresetPop').innerHTML = Object.entries(state.presets).map(([k, p]) =>
      `<button class="ws-preset" data-preset="${k}"><b>${esc(p.label)}</b><span>${esc(p.description)}</span></button>`).join('');
  }

  // Mode switching (classic <-> custom)
  function setMode(mode, persist) {
    state.layout.mode = mode;
    document.querySelectorAll('[data-mode]').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
    document.getElementById('classicView').hidden = mode !== 'classic';
    document.getElementById('customView').hidden = mode !== 'custom';
    document.getElementById('wsActions').hidden = mode !== 'custom';
    if (mode === 'custom') render();
    else { [...state.instances.keys()].forEach(stopInstance); closeGallery(); }
    if (typeof window.onDashboardMode === 'function') window.onDashboardMode(mode);
    if (persist) save();
  }

  function init() {
    bindGrid();
    renderPresetMenu();
    document.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => { if (state.layout.mode !== b.dataset.mode) setMode(b.dataset.mode, true); }));
    document.getElementById('wsAdd').addEventListener('click', openGallery);
    document.getElementById('wsEdit').addEventListener('click', () => setEditing(!state.editing));
    document.getElementById('wsDrawerClose').addEventListener('click', closeGallery);
    document.getElementById('wsDrawer').addEventListener('click', e => { const b = e.target.closest('[data-add]'); if (b) addWidget(b.dataset.add); });
    const pop = document.getElementById('wsPresetPop');
    document.getElementById('wsPresetBtn').addEventListener('click', e => { e.stopPropagation(); pop.classList.toggle('show'); });
    pop.addEventListener('click', e => { const b = e.target.closest('[data-preset]'); if (b) { pop.classList.remove('show'); applyPreset(b.dataset.preset); } });
    document.addEventListener('click', e => { if (!e.target.closest('.ws-menu')) pop.classList.remove('show'); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') closeGallery(); });
    setMode(state.layout.mode === 'custom' ? 'custom' : 'classic', false);
  }

  window.JTCWorkspace = {init, widgets: W};
})();
