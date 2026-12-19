"""Environment-backed configuration."""

from dataclasses import dataclass
import os

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    binance_base_url: str = os.getenv("BINANCE_BASE_URL", "https://fapi.binance.com")
    binance_api_key: str | None = os.getenv("BINANCE_API_KEY") or None
    coinglass_base_url: str = os.getenv(
        "COINGLASS_BASE_URL", "https://open-api-v4.coinglass.com"
    )
    coinglass_api_key: str | None = os.getenv("COINGLASS_API_KEY") or None
    default_symbol: str = os.getenv("DEFAULT_SYMBOL", "BTCUSDT")
    default_interval: str = os.getenv("DEFAULT_INTERVAL", "1d")
    default_limit: int = int(os.getenv("DEFAULT_LIMIT", "500"))


settings = Settings()
