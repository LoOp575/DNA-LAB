"""Binance USD-M Futures public market-data client.

Public market-data endpoints do not require an API key. The key is accepted
only for optional authenticated endpoints; this package never places orders.
"""

from __future__ import annotations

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
    def __init__(self, base_url: str | None = None, timeout: int = 20, max_retries: int = 5):
        self.base_url = (base_url or settings.binance_base_url).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json", "User-Agent": "CYT-DNA-LAB/0.1"})
        if settings.binance_api_key:
            self.session.headers["X-MBX-APIKEY"] = settings.binance_api_key

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.session.get(
                    f"{self.base_url}{path}", params=params, timeout=self.timeout
                )
                if response.status_code in (418, 429):
                    wait = min(60.0, float(response.headers.get("Retry-After", 2 ** attempt)))
                    time.sleep(wait)
                    response.raise_for_status()
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict) and "code" in payload and payload["code"] not in (0, "0"):
                    raise RuntimeError(
                        f"Binance API error {payload['code']}: {payload.get('msg', 'unknown')}"
                    )
                return payload
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                time.sleep(min(20.0, 0.5 * (2 ** attempt)))
        raise RuntimeError(f"Binance request failed after {self.max_retries} attempts: {last_error}")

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

    def klines(
        self,
        symbol: str,
        interval: str = "1d",
        limit: int = 500,
        start_time: int | None = None,
        end_time: int | None = None,
        closed_only: bool = True,
    ) -> pd.DataFrame:
        if not 1 <= limit <= 1500:
            raise ValueError("Binance kline limit must be between 1 and 1500")
        params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
        if start_time is not None:
            params["startTime"] = int(start_time)
        if end_time is not None:
            params["endTime"] = int(end_time)
        payload = self._get("/fapi/v1/klines", params)
        frame = pd.DataFrame(payload, columns=KLINE_COLUMNS)
        if frame.empty:
            return frame
        numeric = [
            "open", "high", "low", "close", "volume", "quote_volume",
            "taker_buy_base_volume", "taker_buy_quote_volume", "trade_count",
        ]
        for column in numeric:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
        frame["close_time"] = pd.to_datetime(frame["close_time"], unit="ms", utc=True)
        if closed_only:
            now = pd.Timestamp.now(tz="UTC")
            frame = frame.loc[frame["close_time"] < now].copy()
        return frame.reset_index(drop=True)

    def current_premium_index(self) -> pd.DataFrame:
        """Current mark/index price and current funding snapshot for all symbols."""
        payload = self._get("/fapi/v1/premiumIndex")
        frame = pd.DataFrame(payload if isinstance(payload, list) else [payload])
        if not frame.empty:
            for column in ("markPrice", "indexPrice", "lastFundingRate", "interestRate"):
                if column in frame:
                    frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if "time" in frame:
                frame["time"] = pd.to_datetime(frame["time"], unit="ms", utc=True)
        return frame

    def current_open_interest(self, symbol: str) -> dict[str, Any]:
        return self._get("/fapi/v1/openInterest", {"symbol": symbol.upper()})

    def open_interest_history(
        self, symbol: str, period: str = "1d", limit: int = 30
    ) -> pd.DataFrame:
        """Binance OI statistics are limited to recent history (currently up to one month)."""
        if not 1 <= limit <= 500:
            raise ValueError("Open-interest history limit must be between 1 and 500")
        payload = self._get(
            "/futures/data/openInterestHist",
            {"symbol": symbol.upper(), "period": period, "limit": limit},
        )
        frame = pd.DataFrame(payload or [])
        if not frame.empty and "timestamp" in frame:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
        return frame

    def all_usdt_perpetual_klines(
        self,
        interval: str = "1d",
        limit: int = 500,
        pause_seconds: float = 0.12,
        symbols: list[str] | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        """Fetch the entire active USDT perpetual universe sequentially.

        Returns successful frames and a symbol->error map. Sequential requests
        deliberately favor predictable rate-limit behavior over raw speed.
        """
        universe = symbols if symbols is not None else self.usdt_perpetual_symbols()
        result: dict[str, pd.DataFrame] = {}
        errors: dict[str, str] = {}
        for symbol in universe:
            try:
                result[symbol] = self.klines(symbol, interval, limit, closed_only=True)
            except Exception as exc:  # preserve other symbols when one market fails
                errors[symbol] = str(exc)
            time.sleep(max(0.0, pause_seconds))
        return result, errors
