/* Technical indicators for the browser charts.
   Every function returns arrays aligned with its input; warm-up slots are
   null. Conventions follow TradingView (population stdev for Bollinger,
   Wilder smoothing for RSI/ATR) so levels match what traders compare with. */
(function (root) {
  'use strict';

  function sma(values, n) {
    const out = new Array(values.length).fill(null);
    let sum = 0;
    for (let i = 0; i < values.length; i++) {
      sum += values[i];
      if (i >= n) sum -= values[i - n];
      if (i >= n - 1) out[i] = sum / n;
    }
    return out;
  }

  function ema(values, n) {
    const out = new Array(values.length).fill(null);
    if (values.length < n) return out;
    const k = 2 / (n + 1);
    let prev = 0;
    for (let i = 0; i < n; i++) prev += values[i];
    prev /= n;
    out[n - 1] = prev;
    for (let i = n; i < values.length; i++) {
      prev = values[i] * k + prev * (1 - k);
      out[i] = prev;
    }
    return out;
  }

  // Wilder's moving average (RMA), seeded with a simple mean.
  function rma(values, n) {
    const out = new Array(values.length).fill(null);
    if (values.length < n) return out;
    let prev = 0;
    for (let i = 0; i < n; i++) prev += values[i];
    prev /= n;
    out[n - 1] = prev;
    for (let i = n; i < values.length; i++) {
      prev = (prev * (n - 1) + values[i]) / n;
      out[i] = prev;
    }
    return out;
  }

  function bollinger(values, n = 20, mult = 2) {
    const mid = sma(values, n);
    const upper = new Array(values.length).fill(null);
    const lower = new Array(values.length).fill(null);
    for (let i = n - 1; i < values.length; i++) {
      let sq = 0;
      for (let j = i - n + 1; j <= i; j++) sq += (values[j] - mid[i]) ** 2;
      const sd = Math.sqrt(sq / n);
      upper[i] = mid[i] + mult * sd;
      lower[i] = mid[i] - mult * sd;
    }
    return {upper, middle: mid, lower};
  }

  function rsi(values, n = 14) {
    const out = new Array(values.length).fill(null);
    if (values.length <= n) return out;
    let gain = 0, loss = 0;
    for (let i = 1; i <= n; i++) {
      const d = values[i] - values[i - 1];
      if (d > 0) gain += d; else loss -= d;
    }
    gain /= n; loss /= n;
    out[n] = loss === 0 ? 100 : 100 - 100 / (1 + gain / loss);
    for (let i = n + 1; i < values.length; i++) {
      const d = values[i] - values[i - 1];
      gain = (gain * (n - 1) + Math.max(d, 0)) / n;
      loss = (loss * (n - 1) + Math.max(-d, 0)) / n;
      out[i] = loss === 0 ? 100 : 100 - 100 / (1 + gain / loss);
    }
    return out;
  }

  function macd(values, fast = 12, slow = 26, signal = 9) {
    const f = ema(values, fast), s = ema(values, slow);
    const line = values.map((_, i) => (f[i] === null || s[i] === null) ? null : f[i] - s[i]);
    const start = line.findIndex(v => v !== null);
    const sig = new Array(values.length).fill(null);
    if (start >= 0) {
      const tail = ema(line.slice(start), signal);
      tail.forEach((v, i) => { sig[start + i] = v; });
    }
    const hist = line.map((v, i) => (v === null || sig[i] === null) ? null : v - sig[i]);
    return {macd: line, signal: sig, hist};
  }

  function trueRange(bars) {
    return bars.map((b, i) => i === 0 ? b.high - b.low : Math.max(
      b.high - b.low, Math.abs(b.high - bars[i - 1].close), Math.abs(b.low - bars[i - 1].close)));
  }

  function atr(bars, n = 14) {
    return rma(trueRange(bars), n);
  }

  // Bar times are exchange-local seconds, so the UTC calendar date of the
  // timestamp is the trading session's date.
  function vwap(bars) {
    const out = new Array(bars.length).fill(null);
    let day = null, pv = 0, vol = 0;
    bars.forEach((b, i) => {
      const d = Math.floor(b.time / 86400);
      if (d !== day) { day = d; pv = 0; vol = 0; }
      const tp = (b.high + b.low + b.close) / 3;
      pv += tp * (b.volume || 0);
      vol += b.volume || 0;
      out[i] = vol > 0 ? pv / vol : tp;
    });
    return out;
  }

  function supertrend(bars, n = 10, mult = 3) {
    const a = atr(bars, n);
    const value = new Array(bars.length).fill(null);
    const dir = new Array(bars.length).fill(null);
    let up = null, dn = null, trend = 1;
    for (let i = 0; i < bars.length; i++) {
      if (a[i] === null) continue;
      const hl2 = (bars[i].high + bars[i].low) / 2;
      const basicUp = hl2 - mult * a[i];
      const basicDn = hl2 + mult * a[i];
      const prevClose = i > 0 ? bars[i - 1].close : bars[i].close;
      const prevUp = up, prevDn = dn;
      up = prevUp !== null && prevClose > prevUp ? Math.max(basicUp, prevUp) : basicUp;
      dn = prevDn !== null && prevClose < prevDn ? Math.min(basicDn, prevDn) : basicDn;
      if (trend === -1 && prevDn !== null && bars[i].close > prevDn) trend = 1;
      else if (trend === 1 && prevUp !== null && bars[i].close < prevUp) trend = -1;
      dir[i] = trend;
      value[i] = trend === 1 ? up : dn;
    }
    return {value, dir};
  }

  function heikinAshi(bars) {
    const out = [];
    bars.forEach((b, i) => {
      const close = (b.open + b.high + b.low + b.close) / 4;
      const open = i === 0 ? (b.open + b.close) / 2 : (out[i - 1].open + out[i - 1].close) / 2;
      out.push({time: b.time, open, close, high: Math.max(b.high, open, close),
                low: Math.min(b.low, open, close), volume: b.volume});
    });
    return out;
  }

  root.TA = {sma, ema, rma, bollinger, rsi, macd, atr, vwap, supertrend, heikinAshi};
})(window);
