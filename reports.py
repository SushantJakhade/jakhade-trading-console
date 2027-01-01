"""Trade performance reports — HTML (browser print→PDF) + CSV."""
from datetime import datetime
from io import StringIO
import csv
from html import escape

from indicators import round_price
from risk_analytics import profit_factor


def _agg(trades):
    if not trades:
        return {}
    def p(t): return t.get("pnl") or 0
    wins = [t for t in trades if p(t) > 0]
    losses = [t for t in trades if p(t) <= 0]
    gp = sum(p(t) for t in wins)
    gl = abs(sum(p(t) for t in losses))
    total = gp - gl
    return {
        "count": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(trades) * 100, 2) if trades else 0,
        "gross_profit": round(gp, 2),
        "gross_loss": round(gl, 2),
        "net_pnl": round(total, 2),
        "profit_factor": profit_factor(gp, gl),
        "avg_win": round(gp / len(wins), 2) if wins else 0,
        "avg_loss": round(gl / len(losses), 2) if losses else 0,
        "best": round(max((p(t) for t in trades), default=0), 2),
        "worst": round(min((p(t) for t in trades), default=0), 2),
    }


def _pf_text(stats):
    value = stats.get("profit_factor", 0)
    return "∞" if value is None else value


def _strategy_breakdown(trades):
    out = {}
    for t in trades:
        s = t.get("strategy", "UNKNOWN")
        out.setdefault(s, []).append(t)
    return {s: _agg(tx) for s, tx in out.items()}


def _price(trade, name):
    """Trades say "entry" and "exit"; rows from the database say "entry_price" and "exit_price"."""
    value = trade.get(name, trade.get(f"{name}_price"))
    return "" if value is None else round_price(value)


def _money(amount):
    return f"{'-' if amount < 0 else '+'}₹{abs(amount):,.2f}"


def html_report(trades, title="Jakhade Trading Console — Performance Report"):
    stats = _agg(trades)
    breakdown = _strategy_breakdown(trades)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    pnl_color = "#2E7D50" if stats.get("net_pnl", 0) >= 0 else "#c0392b"

    rows = ""
    for t in trades[:-101:-1]:                    # newest first
        pnl = t.get("pnl", 0) or 0
        c = "#2E7D50" if pnl >= 0 else "#c0392b"
        rows += (
            f"<tr><td>{escape(str(t.get('symbol', '')))}</td>"
            f"<td>{escape(str(t.get('strategy', '')))}</td>"
            f"<td>{escape(str(t.get('side', '')))}</td>"
            f"<td>{_price(t, 'entry')}</td><td>{_price(t, 'exit')}</td>"
            f"<td style='color:{c};font-weight:600'>{_money(pnl)}</td>"
            f"<td>{escape(str(t.get('exit_time') or '')[:16].replace('T', ' '))}</td></tr>"
        )

    strat_rows = ""
    for s, st in breakdown.items():
        c = "#2E7D50" if st["net_pnl"] >= 0 else "#c0392b"
        strat_rows += (
            f"<tr><td>{escape(str(s))}</td><td>{st['count']}</td><td>{st['win_rate']}%</td>"
            f"<td style='color:{c}'>{_money(st['net_pnl'])}</td>"
            f"<td>{_pf_text(st)}</td></tr>"
        )

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title>
<style>
  body {{ font-family: Georgia, serif; color: #1a1a1a; background: #F5F0E8;
         margin: 40px; max-width: 1100px; }}
  h1 {{ color: #2E7D50; border-bottom: 3px double #2E7D50; padding-bottom: 8px; }}
  h2 {{ color: #2E7D50; margin-top: 30px; }}
  .meta {{ color: #666; font-size: 13px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px;
               margin: 20px 0; }}
  .kpi {{ background: white; padding: 15px; border-left: 4px solid #2E7D50;
          box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  .kpi .label {{ font-size: 11px; color: #666; text-transform: uppercase; }}
  .kpi .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px;
           background: white; font-size: 13px; }}
  th {{ background: #2E7D50; color: white; padding: 8px; text-align: left; }}
  td {{ padding: 6px 8px; border-bottom: 1px solid #eee; }}
  tr:nth-child(even) td {{ background: #fafafa; }}
  .report-actions {{ position: sticky; top: 12px; z-index: 10; display: flex; gap: 8px;
                     width: max-content; padding: 6px; margin: 0 0 24px -6px;
                     background: rgba(245,240,232,.96); border: 1px solid #d8d0c3;
                     border-radius: 6px; box-shadow: 0 2px 10px rgba(0,0,0,.08); }}
  .report-action {{ display: inline-flex; align-items: center; min-height: 38px; padding: 8px 14px;
                    border: 1px solid #2E7D50; border-radius: 4px; cursor: pointer;
                    font: 600 14px Georgia, serif; text-decoration: none; }}
  .back-link {{ background: white; color: #245f3f; }}
  .print-btn {{ background: #2E7D50; color: white; }}
  .report-action:focus-visible {{ outline: 3px solid rgba(46,125,80,.3); outline-offset: 2px; }}
  @media (max-width: 600px) {{
    body {{ margin: 20px 14px; }}
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .report-actions {{ top: 6px; }}
  }}
  @media print {{
    body {{ background: white; margin: 20px; }}
    .report-actions {{ display: none; }}
  }}
</style></head>
<body>
<nav class="report-actions" aria-label="Report actions">
  <a class="report-action back-link" href="/" aria-label="Back to dashboard">&#8592; Back to dashboard</a>
  <button class="report-action print-btn" type="button" onclick="window.print()">Print / Save as PDF</button>
</nav>
<h1>{escape(title)}</h1>
<div class="meta">Generated: {now} &middot; Total trades: {stats.get('count',0)}</div>

<h2>Summary</h2>
<div class="kpi-grid">
  <div class="kpi"><div class="label">Net P&amp;L</div><div class="value" style="color:{pnl_color}">{_money(stats.get('net_pnl', 0))}</div></div>
  <div class="kpi"><div class="label">Win Rate</div><div class="value">{stats.get('win_rate',0)}%</div></div>
  <div class="kpi"><div class="label">Profit Factor</div><div class="value">{_pf_text(stats)}</div></div>
  <div class="kpi"><div class="label">Total Trades</div><div class="value">{stats.get('count',0)}</div></div>
  <div class="kpi"><div class="label">Gross Profit</div><div class="value" style="color:#2E7D50">₹{stats.get('gross_profit',0):,.2f}</div></div>
  <div class="kpi"><div class="label">Gross Loss</div><div class="value" style="color:#c0392b">₹{stats.get('gross_loss',0):,.2f}</div></div>
  <div class="kpi"><div class="label">Avg Win</div><div class="value">₹{stats.get('avg_win',0):,.2f}</div></div>
  <div class="kpi"><div class="label">Avg Loss</div><div class="value">₹{stats.get('avg_loss',0):,.2f}</div></div>
</div>

<h2>Strategy Breakdown</h2>
<table><thead><tr><th>Strategy</th><th>Trades</th><th>Win Rate</th><th>Net P&amp;L</th><th>Profit Factor</th></tr></thead>
<tbody>{strat_rows}</tbody></table>

<h2>Recent Trades (last 100)</h2>
<table><thead><tr><th>Symbol</th><th>Strategy</th><th>Side</th><th>Entry</th><th>Exit</th><th>P&amp;L</th><th>Exit Time</th></tr></thead>
<tbody>{rows}</tbody></table>

<p class="meta" style="margin-top:40px">&copy; Jakhade Trading Console</p>
</body></html>"""


def csv_report(trades):
    buf = StringIO()
    w = csv.writer(buf)
    w.writerow(["symbol", "strategy", "side", "entry_price", "exit_price",
                "pnl", "entry_time", "exit_time"])
    for t in trades:
        w.writerow([t.get("symbol", ""), t.get("strategy", ""), t.get("side", ""), _price(t, "entry"), _price(t, "exit"),
                    t.get("pnl", ""), t.get("entry_time", ""), t.get("exit_time", "")])
    return buf.getvalue()
