(() => {
  const track = document.getElementById('tickerInner');
  const state = document.getElementById('tickerState');
  let timer;
  let pending = false;
  let signature = '';
  let groups = [];
  let latest = [];
  let speed = 25;
  let resizeQueued = false;
  try { speed = Math.min(60, Math.max(10, Number(localStorage.getItem('jtc_ticker_speed')) || 25)); } catch (_) {}
  window.setTickerSpeed = value => {
    speed = Math.min(60, Math.max(10, Number(value) || 25));
    // Keep pixels per second stable when instruments are added or removed.
    const firstGroup = groups[0];
    const width = firstGroup ? firstGroup.offsetWidth : track.scrollWidth / 2;
    track.style.setProperty('--ticker-distance', `${Math.max(0, width)}px`);
    track.style.animationDuration = `${Math.max(12, width / (1300 / speed))}s`;
  };

  function render(rows) {
    if (!track || !state || !rows.length) return;
    const tape = document.getElementById('tickerTape');
    const repeats = Math.max(2, Math.ceil((tape.clientWidth * 1.4) / (rows.length * 240)));
    const next = rows.map(row => row.ticker).join('|') + ':' + repeats;
    if (next !== signature) {
      signature = next;
      groups = [document.createElement('div'), document.createElement('div')];
      groups.forEach((group, index) => {
        group.className = 'ticker-group';
        if (index) group.setAttribute('aria-hidden', 'true');
        for (let repeat = 0; repeat < repeats; repeat++) rows.forEach(row => {
          const item = document.createElement('span'); item.className = 't-item';
          ['t-sym', 't-px', 't-chg'].forEach(className => {
            const span = document.createElement('span'); span.className = className; item.append(span);
          });
          group.append(item);
        });
      });
      track.replaceChildren(...groups);
    }
    groups.forEach(group => [...group.children].forEach((item, index) => {
      const row = rows[index % rows.length];
      const values = [row.name, Number(row.price).toLocaleString('en-IN', {maximumFractionDigits:2}), `${row.change_pct >= 0 ? '+' : '-'}${Math.abs(row.change_pct).toFixed(2)}%`];
      [...item.children].forEach((span, field) => { if (span.textContent !== values[field]) span.textContent = values[field]; });
      item.lastChild.className = `t-chg ${row.change_pct >= 0 ? 'up' : 'dn'}`;
    }));
    requestAnimationFrame(() => window.setTickerSpeed(speed));
  }

  async function refresh() {
    clearTimeout(timer);
    if (pending || document.hidden) return;
    pending = true;
    let delay = 30000;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 8000);
    try {
      const response = await fetch('/api/market/overview', {signal:controller.signal});
      if (!response.ok) throw new Error('Quotes unavailable');
      const data = await response.json();
      const rows = (data.indices || []).filter(row => Number.isFinite(row.price) && Number.isFinite(row.change_pct));
      if (rows.length) { latest = rows; render(rows); }
      state.textContent = rows.length ? (data.stale ? 'Stale quotes' : data.partial ? 'Partial · delayed' : 'Delayed quotes') : (data.refreshing ? 'Loading quotes' : 'Quotes unavailable');
      state.title = `Yahoo Finance · daily snapshots${data.timestamp ? ' · refreshed ' + new Date(data.timestamp).toLocaleTimeString() : ''}`;
      if (data.refreshing) delay = 2000;
    } catch (_) {
      state.textContent = latest.length ? 'Stale quotes' : 'Quotes unavailable';
      delay = 10000;
    } finally {
      clearTimeout(timeout);
      pending = false;
      if (!document.hidden) timer = setTimeout(refresh, delay);
    }
  }
  document.addEventListener('visibilitychange', () => {
    clearTimeout(timer);
    track.style.animationPlayState = document.hidden ? 'paused' : '';
    if (!document.hidden) refresh();
  });
  new ResizeObserver(() => {
    if (!latest.length || resizeQueued) return;
    resizeQueued = true;
    requestAnimationFrame(() => {
      resizeQueued = false;
      render(latest);
    });
  }).observe(document.getElementById('tickerTape'));
  refresh();
})();
