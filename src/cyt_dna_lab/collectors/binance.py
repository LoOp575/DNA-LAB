"""Binance USD-M Futures public market-data client."""

from __future__ import annotations

import os
import time
from typing import Any

import pandas as pd
import requests

from cyt_dna_lab.config import settings

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trade_count", "taker_buy_base_volume",
    "taker_buy_quote_volume", "ignore",
]


class BinanceFuturesClient:
    def __init__(self, base_url: str | None = None, timeout: int = 15):
        self.base_url = (base_url or settings.binance_base_url).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        api_key = settings.binance_api_key
        if api_key:
            self.session.headers["X-MBX-APIKEY"] = api_key

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        response = self.session.get(
            f"{self.base_url}{path}", params=params, timeout=self.timeout
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and "code" in payload and payload["code"] not in (0, "0"):
            raise RuntimeError(f"Binance API error {payload['code']}: {payload.get('msg')}")
        return payload

    def exchange_info(self) -> dict[str, Any]:
        return self._get("/fapi/v1/exchangeInfo")

    def usdt_perpetual_symbols(self) -> list[str]:
        payload = self.exchange_info()
        return sorted(
            item["symbol"]
            for item in payload.get("symbols", [])
            if item.get("status") == "TRADING"
            and item.get("contractType") == "PERPETUAL"
            and item.get("quoteAsset") == "USDT"
        )

    def klines(self, symbol: str, interval: str = "1d", limit: int = 500) -> pd.DataFrame:
        if not 1 <= limit <= 1500:
            raise ValueError("Binance kline limit must be between 1 and 1500")
        payload = self._get(
            "/fapi/v1/klines",
            {"symbol": symbol.upper(), "interval": interval, "limit": limit},
        )
        frame = pd.DataFrame(payload, columns=KLINE_COLUMNS)
        if frame.empty:
            return frame
        numeric = [
            "open", "high", "low", "close", "volume", "quote_volume",
            "taker_buy_base_volume", "taker_buy_quote_volume",
        ]
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["trade_count"] = pd.to_numeric(frame["trade_count"], errors="coerce")
        frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
        frame["close_time"] = pd.to_datetime(frame["close_time"], unit="ms", utc=True)
        return frame

    def all_usdt_perpetual_klines(
        self, interval: str = "1d", limit: int = 500, pause_seconds: float = 0.08
    ) -> dict[str, pd.DataFrame]:
        """Sequential collector; use cautiously and respect Binance request weights."""
        result: dict[str, pd.DataFrame] = {}
        for symbol in self.usdt_perpetual_symbols():
            try:
                result[symbol] = self.klines(symbol, interval, limit)
            except requests.RequestException:
                # One unavailable market must not abort the entire universe scan.
                continue
            time.sleep(max(0.0, pause_seconds))
        return result
