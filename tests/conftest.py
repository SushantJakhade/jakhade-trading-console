"""Fixtures for the QA suites under tests/: no internet, synthetic market data, fake Yahoo."""

import socket
import zlib

import numpy as np
import pandas as pd
import pytest

from marketdata import ohlcv, swing_history

_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "0.0.0.0"}


class NetworkBlocked(RuntimeError):
    """A test under tests/ tried to reach the internet without the `network` marker."""


@pytest.fixture(autouse=True)
def block_network(request, monkeypatch):
    if request.node.get_closest_marker("network") or request.node.get_closest_marker("e2e"):
        yield
        return
    real_connect = socket.socket.connect

    def _connect(self, address):
        host = address[0] if isinstance(address, tuple) else address
        if self.family == getattr(socket, "AF_UNIX", None) or host in _LOCAL_HOSTS:
            return real_connect(self, address)
        raise NetworkBlocked(f"network access to {address!r} in a test")

    def _getaddrinfo(host, *args, **kwargs):
        if host in _LOCAL_HOSTS or host is None:
            return real_getaddrinfo(host, *args, **kwargs)
        raise NetworkBlocked(f"DNS lookup of {host!r} in a test")

    real_getaddrinfo = socket.getaddrinfo
    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket, "getaddrinfo", _getaddrinfo)
    yield


@pytest.fixture
def make_ohlcv():
    return ohlcv


@pytest.fixture
def make_swing_history():
    return swing_history


@pytest.fixture
def fake_yf(monkeypatch):
    """Replace yfinance.download/Ticker with synthetic data.

    Returns a controller: set `.mode` to "ok", "empty", "nan" or "error"
    to simulate a healthy feed, an empty frame, NaN rows or an outage.
    """
    import yfinance as yf

    class Controller:
        mode = "ok"
        calls = 0

        def frame(self, ticker):
            self.calls += 1
            if self.mode == "error":
                raise ConnectionError("simulated Yahoo outage")
            if self.mode == "empty":
                return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
            f = ohlcv(300, seed=zlib.crc32(str(ticker).encode()) % 1000)
            if self.mode == "nan":
                f.iloc[-3:] = np.nan
            return f

    ctl = Controller()

    def download(tickers, *args, **kwargs):
        names = [tickers] if isinstance(tickers, str) else list(tickers)
        if len(names) == 1 and isinstance(tickers, str):
            return ctl.frame(names[0])
        frames = {t: ctl.frame(t) for t in names}
        return pd.concat(frames, axis=1)

    class Ticker:
        def __init__(self, ticker, *args, **kwargs):
            self.ticker = ticker

        def history(self, *args, **kwargs):
            return ctl.frame(self.ticker)

        @property
        def fast_info(self):
            f = ctl.frame(self.ticker)
            last = float(f["Close"].iloc[-1]) if len(f) else float("nan")
            return {"last_price": last, "previous_close": last}

        @property
        def info(self):
            return {}

    monkeypatch.setattr(yf, "download", download)
    monkeypatch.setattr(yf, "Ticker", Ticker)
    return ctl
