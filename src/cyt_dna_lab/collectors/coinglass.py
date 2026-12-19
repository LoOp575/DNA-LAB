"""CoinGlass API v4 client for optional derivatives context."""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

from cyt_dna_lab.config import settings


class CoinGlassAPIError(RuntimeError):
    """Raised for CoinGlass business-level API errors."""


class CoinGlassClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: int = 15):
        self.api_key = api_key or settings.coinglass_api_key
        if not self.api_key:
            raise ValueError("COINGLASS_API_KEY is required for CoinGlass requests")
        self.base_url = (base_url or settings.coinglass_base_url).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "accept": "application/json",
            "CG-API-KEY": self.api_key,
        })

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        response = self.session.get(
            f"{self.base_url}{path}", params=params, timeout=self.timeout
        )
        response.raise_for_status()
        payload = response.json()
        # CoinGlass may return HTTP 200 for authentication/permission failures.
        if str(payload.get("code")) != "0":
            raise CoinGlassAPIError(
                f"CoinGlass business error {payload.get('code')}: {payload.get('msg')}"
            )
        return payload.get("data")

    def supported_coins(self) -> list[str]:
        data = self._get("/api/futures/supported-coins")
        return [str(item) for item in (data or [])]

    def aggregated_open_interest_history(
        self, symbol: str, interval: str = "1d", limit: int = 100
    ) -> pd.DataFrame:
        """Fetch aggregated OI OHLC history; symbol is a coin ticker such as BTC."""
        if not 1 <= limit <= 1000:
            raise ValueError("CoinGlass limit must be between 1 and 1000")
        data = self._get(
            "/api/futures/open-interest/aggregated-history",
            {"symbol": symbol.upper(), "interval": interval, "limit": limit},
        )
        frame = pd.DataFrame(data or [])
        if not frame.empty and "time" in frame:
            frame["time"] = pd.to_datetime(frame["time"], unit="ms", utc=True)
            for column in ("open", "high", "low", "close"):
                if column in frame:
                    frame[column] = pd.to_numeric(frame[column], errors="coerce")
        return frame
