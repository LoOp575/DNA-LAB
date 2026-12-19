"""Real-data Binance scanner with per-symbol, per-timeframe JSC analysis."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from cyt_dna_lab.collectors.binance import BinanceFuturesClient
from cyt_dna_lab.divergence import jensen_shannon_centroid, jensen_shannon_divergence
from cyt_dna_lab.dna import ALPHABET, clean_sequence, encode_frame, ngram_distribution

LOG = logging.getLogger("cyt_dna_lab.live_scan")
DEFAULT_DISTRIBUTION_WINDOW = 20
MIN_HISTORY_WINDOWS = 2


def _entropy(distribution: dict[str, float]) -> float:
    import math
    return -sum(p * math.log(p) for p in distribution.values() if p > 0)


def _distribution_from_window(sequence: str) -> dict[str, float]:
    """Four-category A/C/G/T unigram distribution in a fixed category order."""
    raw = ngram_distribution(sequence, n=1)
    return {symbol: float(raw[symbol]) for symbol in ALPHABET}


def analyze_channel_centroid(
    sequence: str,
    window_size: int = DEFAULT_DISTRIBUTION_WINDOW,
    min_history_windows: int = MIN_HISTORY_WINDOWS,
) -> dict[str, object]:
    """Build a per-channel historical JSC and compare the latest window to it.

    The latest window is deliberately excluded from centroid construction.
    Historical distributions use equal, non-overlapping windows so each input
    to JSC has the same observation count and the same A/C/G/T categories.
    """
    if window_size < 4:
        raise ValueError("window_size must be at least 4")
    if min_history_windows < 1:
        raise ValueError("min_history_windows must be positive")

    seq = clean_sequence(sequence)
    required = (min_history_windows + 1) * window_size
    if len(seq) < required:
        return {
            "status": "insufficient_history",
            "observations": len(seq),
            "window_size": window_size,
            "history_windows": 0,
            "centroid": None,
            "latest_distribution": None,
            "jsd_to_centroid_nats": None,
            "converged": False,
            "iterations": 0,
            "objective_jsd_nats": None,
        }

    latest_sequence = seq[-window_size:]
    historical_sequence = seq[:-window_size]
    complete_history = len(historical_sequence) // window_size
    historical_windows = [
        historical_sequence[i * window_size : (i + 1) * window_size]
        for i in range(complete_history)
    ]
    if len(historical_windows) < min_history_windows:
        return {
            "status": "insufficient_history",
            "observations": len(seq),
            "window_size": window_size,
            "history_windows": len(historical_windows),
            "centroid": None,
            "latest_distribution": None,
            "jsd_to_centroid_nats": None,
            "converged": False,
            "iterations": 0,
            "objective_jsd_nats": None,
        }

    historical_distributions = [
        _distribution_from_window(window) for window in historical_windows
    ]
    latest_distribution = _distribution_from_window(latest_sequence)
    categories = list(ALPHABET)
    centroid, info = jensen_shannon_centroid(
        [[dist[key] for key in categories] for dist in historical_distributions],
        return_info=True,
    )
    centroid_distribution = {
        key: float(value) for key, value in zip(categories, centroid, strict=True)
    }
    latest_vector = [latest_distribution[key] for key in categories]
    jsd = jensen_shannon_divergence(latest_vector, centroid)

    return {
        "status": "ready" if info["converged"] else "not_converged",
        "observations": len(seq),
        "window_size": window_size,
        "history_windows": len(historical_distributions),
        "centroid": centroid_distribution,
        "latest_distribution": latest_distribution,
        "jsd_to_centroid_nats": float(jsd),
        **info,
    }


def analyze_symbol(
    symbol: str,
    candles: pd.DataFrame,
    ngram_n: int = 2,
    distribution_window: int = DEFAULT_DISTRIBUTION_WINDOW,
) -> dict[str, object]:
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
    }

    channel_statuses = []
    for channel in ("price_dna", "volume_dna", "pressure_dna"):
        seq = clean_sequence(encoded[channel].tolist())
        dist = ngram_distribution(seq, n=ngram_n)
        record[f"{channel}_sequence"] = seq
        record[f"{channel}_entropy"] = _entropy(dist)
        record[f"{channel}_distribution"] = dist
        record[f"{channel}_observations"] = len(seq)

        # JSC uses four unigram probabilities; bigram output remains a separate
        # descriptive statistic and is not silently mixed into the JSC simplex.
        analysis = analyze_channel_centroid(seq, window_size=distribution_window)
        record[f"{channel}_jsc"] = analysis
        channel_statuses.append(analysis["status"])

    record["jsc_status"] = (
        "ready" if all(status == "ready" for status in channel_statuses)
        else "warming_up" if "insufficient_history" in channel_statuses
        else "not_converged"
    )
    record["data_status"] = (
        "ready" if all(record[f"{channel}_observations"] > 0 for channel in
                       ("price_dna", "volume_dna", "pressure_dna"))
        else "warming_up"
    )
    return record


def run_scan(
    interval: str = "1d",
    limit: int = 300,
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
        result = result.sort_values(["jsc_status", "symbol"], ascending=[True, True])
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
    parser.add_argument("--limit", type=int, default=300)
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
