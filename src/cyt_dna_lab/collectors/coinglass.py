"""CoinGlass API v4 client for optional real derivatives data.

CoinGlass availability, interval granularity and historical depth depend on the
user's API subscription. This client never fabricates missing values.
"""
from __future__ import annotations
from typing import Any
import pandas as pd
import requests
from cyt_dna_lab.config import settings

class CoinGlassAPIError(RuntimeError):
    """Raised for HTTP or CoinGlass business-level API errors."""

class CoinGlassClient:
    HISTORY_ENDPOINTS = {
        "open_interest": "/api/futures/open-interest/aggregated-history",
        "funding_rate": "/api/futures/funding-rate/history",
        "global_long_short": "/api/futures/global-long-short-account-ratio/history",
        "top_trader_account_ratio": "/api/futures/top-long-short-account-ratio/history",
        "top_trader_position_ratio": "/api/futures/top-long-short-position-ratio/history",
        "liquidation": "/api/futures/liquidation/history",
    }

    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: int = 20):
        self.api_key = api_key or settings.coinglass_api_key
        if not self.api_key:
            raise ValueError("COINGLASS_API_KEY is required for CoinGlass requests")
        self.base_url = (base_url or settings.coinglass_base_url).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "accept": "application/json",
            "CG-API-KEY": self.api_key,
            "User-Agent": "CYT-DNA-LAB/0.1",
        })

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        response = self.session.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise CoinGlassAPIError(
                f"CoinGlass HTTP {response.status_code}: {response.text[:500]}"
            ) from exc
        payload = response.json()
        if not isinstance(payload, dict) or str(payload.get("code")) != "0":
            code = payload.get("code") if isinstance(payload, dict) else "invalid_response"
            message = payload.get("msg") if isinstance(payload, dict) else str(payload)[:300]
            raise CoinGlassAPIError(f"CoinGlass business error {code}: {message}")
        return payload.get("data")

    def supported_coins(self) -> list[str]:
        data = self._get("/api/futures/supported-coins")
        if not isinstance(data, list):
            raise CoinGlassAPIError("Unexpected supported-coins response shape")
        return [
            str(item.get("symbol") or item.get("coin") or item) if isinstance(item, dict) else str(item)
            for item in data
        ]

    def history(
        self, metric: str, symbol: str, interval: str = "1d",
        exchange: str | None = None, limit: int = 100,
        extra_params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Fetch a documented history endpoint and preserve its returned schema.

        Endpoint-specific required parameters and plan permissions must be checked
        against the current CoinGlass docs. No absent values are filled or invented.
        """
        if metric not in self.HISTORY_ENDPOINTS:
            raise ValueError(f"Unsupported CoinGlass metric: {metric}")
        if not 1 <= limit <= 1000:
            raise ValueError("CoinGlass limit must be between 1 and 1000")
        params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
        if exchange:
            params["exchange"] = exchange
        if extra_params:
            overlap = set(params).intersection(extra_params)
            if overlap:
                raise ValueError(f"extra_params cannot override: {sorted(overlap)}")
            params.update(extra_params)
        data = self._get(self.HISTORY_ENDPOINTS[metric], params)
        if data is None:
            return pd.DataFrame()
        if isinstance(data, dict):
            list_values = [value for value in data.values() if isinstance(value, list)]
            data = list_values[0] if len(list_values) == 1 else [data]
        frame = pd.DataFrame(data)
        for time_column in ("time", "timestamp", "t"):
            if time_column in frame:
                numeric_time = pd.to_numeric(frame[time_column], errors="coerce")
                unit = "ms" if numeric_time.dropna().median() > 10**11 else "s"
                frame[time_column] = pd.to_datetime(numeric_time, unit=unit, utc=True)
                break
        return frame

    def aggregated_open_interest_history(
        self, symbol: str, interval: str = "1d", limit: int = 100
    ) -> pd.DataFrame:
        return self.history("open_interest", symbol, interval, limit=limit)
