"""
Paper Trading Launcher
======================
Single entry point to start the paper trading engine and dashboard.

Usage:
    python run_paper.py                  # Default settings
    python run_paper.py --capital 50000  # Custom capital
    python run_paper.py --tf 1h         # Use 1-hour timeframe
    python run_paper.py --demo          # Quick demo with simulated data
"""

import argparse
import sys
import signal
import os

from dashboard import app, start_price_alerts
from logger import setup_logging, get_logger
import config as cfg
import engine_host
from paths import is_production

# Load .env if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

setup_logging()
log = get_logger("launcher")


def main():
    parser = argparse.ArgumentParser(description="Paper Trading Engine + Dashboard")
    parser.add_argument("--capital", type=float, default=cfg.PAPER_TRADING_CAPITAL,
                        help=f"Starting capital (default: {cfg.PAPER_TRADING_CAPITAL})")
    parser.add_argument("--tf", type=str, default=cfg.PAPER_TIMEFRAME,
                        choices=["5m", "15m", "30m", "1h"],
                        help=f"Timeframe (default: {cfg.PAPER_TIMEFRAME})")
    parser.add_argument("--symbols", type=str, nargs="+", default=cfg.SYMBOLS,
                        help="Symbols to trade")
    parser.add_argument("--poll", type=int, default=cfg.PAPER_POLL_INTERVAL,
                        help=f"Poll interval seconds (default: {cfg.PAPER_POLL_INTERVAL})")
    parser.add_argument("--port", type=int, default=cfg.WEBHOOK_PORT,
                        help=f"Dashboard port (default: {cfg.WEBHOOK_PORT})")
    parser.add_argument("--demo", action="store_true",
                        help="Run in demo mode (simulate data for testing)")
    args = parser.parse_args()

    port = int(os.environ.get("PORT", args.port))
    default_admin = os.environ.get("DEFAULT_ADMIN_USERNAME", "admin")
    login_hint = "Login:       user-created account"
    if not is_production():
        login_hint = f"Login:       {default_admin} / dev password from DEFAULT_ADMIN_PASSWORD (see the startup log)"

    print(f"""
╔══════════════════════════════════════════════════════════╗
║         JAKHADE TRADING CONSOLE  v2.0                    ║
║         Production-Ready Paper Trading Engine             ║
╠══════════════════════════════════════════════════════════╣
║  Capital:     INR {args.capital:>12,.0f}                        ║
║  Timeframe:   {args.tf:<10s}                                ║
║  Symbols:     {', '.join(args.symbols[:5]):<40s} ║
║  Poll:        Every {args.poll}s                              ║
║  Dashboard:   http://localhost:{port}                     ║
║  {login_hint:<54s}║
╠══════════════════════════════════════════════════════════╣
║  Health:      http://localhost:{port}/api/health          ║
║  Logs:        trading_console.log                        ║
║  Database:    trading_console.db                         ║
╚══════════════════════════════════════════════════════════╝
""")

    # Engine, scheduler and price alerts, connected to the dashboard
    try:
        engine = engine_host.start(capital=args.capital, symbols=args.symbols,
                                   timeframe=args.tf, poll_interval=args.poll)
    except engine_host.EngineAlreadyRunning as e:
        sys.exit(f"  {e}")
    start_price_alerts()

    # Graceful shutdown
    def shutdown(signum, frame):
        print("\n  Shutting down...")
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    log.info("Paper trading engine started")
    log.info(f"Dashboard at http://localhost:{port}")
    print("  ✓ Paper trading engine started")
    print(f"  ✓ Dashboard at http://localhost:{port}")
    print("  ✓ Press Ctrl+C to stop\n")

    # Start Flask dashboard (blocking)
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=port,
        debug=os.environ.get("DEBUG", "false").lower() == "true",
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
