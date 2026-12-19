"""Real-data universe scanner. No synthetic market observations are generated."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from cyt_dna_lab.collectors.binance import BinanceFuturesClient
from cyt_dna_lab.dna import clean_sequence, encode_frame, ngram_distribution

LOG = logging.getLogger("cyt_dna_lab.live_scan")


def _entropy(distribution: dict[str, float]) -> float:
    import math
    return -sum(p * math.log(p) for p in distribution.values() if p > 0)


def analyze_symbol(symbol: str, candles: pd.DataFrame, ngram_n: int = 2) -> dict[str, object]:
    if candles.empty:
        raise ValueError("No closed candles returned")
    encoded = encode_frame(candles)
    latest = encoded.iloc[-1]
    record: dict[str, object] = {
        "symbol": symbol,
        "last_closed_candle": str(latest["close_time"]) if "close_time" in encoded else None,
        "close": float(latest["close"]),
        "return": float(latest["return"]) if pd.notna(latest["return"]) else None,
        "volume": float(latest["volume"]),
        "taker_buy_share": (
            float(latest["taker_buy_base_volume"] / latest["volume"])
            if latest["volume"] > 0 else None
        ),
        "price_dna_latest": latest["price_dna"] or None,
        "volume_dna_latest": latest["volume_dna"] or None,
        "pressure_dna_latest": latest["pressure_dna"] or None,
        "closed_candles": int(len(encoded)),
        "data_status": "ready" if latest["price_dna"] and latest["volume_dna"] and latest["pressure_dna"] else "warming_up",
    }
    for channel in ("price_dna", "volume_dna", "pressure_dna"):
        seq = clean_sequence(encoded[channel].tolist())
        dist = ngram_distribution(seq, n=ngram_n)
        record[f"{channel}_sequence"] = seq
        record[f"{channel}_entropy"] = _entropy(dist)
        record[f"{channel}_distribution"] = json.dumps(dist, separators=(",", ":"))
        record[f"{channel}_observations"] = len(seq)
    return record


def run_scan(
    interval: str = "1d",
    limit: int = 120,
    output_dir: str = "datasets/live",
    pause_seconds: float = 0.12,
    symbols: list[str] | None = None,
) -> tuple[Path, Path]:
    client = BinanceFuturesClient()
    universe = symbols if symbols else client.usdt_perpetual_symbols()
    LOG.info("Fetching %d active USDT perpetual symbols from Binance", len(universe))
    frames, errors = client.all_usdt_perpetual_klines(
        interval=interval, limit=limit, pause_seconds=pause_seconds, symbols=universe
    )

    records: list[dict[str, object]] = []
    for symbol, frame in frames.items():
        try:
            records.append(analyze_symbol(symbol, frame))
        except Exception as exc:
            errors[symbol] = f"analysis: {exc}"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    data_path = directory / f"cyt_dna_scan_{interval}_{stamp}.csv"
    error_path = directory / f"cyt_dna_scan_errors_{interval}_{stamp}.json"
    result = pd.DataFrame(records)
    if not result.empty:
        result = result.sort_values(["data_status", "symbol"], ascending=[True, True])
    result.to_csv(data_path, index=False)
    error_path.write_text(
        json.dumps(
            {"scan_time_utc": stamp, "interval": interval, "requested": len(universe),
             "received": len(frames), "analyzed": len(records), "errors": errors},
            indent=2,
        ),
        encoding="utf-8",
    )
    LOG.info("Saved %d symbol analyses to %s; %d errors", len(records), data_path, len(errors))
    return data_path, error_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan real Binance USD-M USDT perpetual market data")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--output-dir", default="datasets/live")
    parser.add_argument("--pause", type=float, default=0.12)
    parser.add_argument("--symbols", nargs="*", help="Optional symbols; omit to scan the full active universe")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    data, errors = run_scan(args.interval, args.limit, args.output_dir, args.pause, args.symbols)
    print(f"SCAN_DATA={data}")
    print(f"SCAN_ERRORS={errors}")


if __name__ == "__main__":
    main()
