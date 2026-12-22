"""Real-data Binance scanner with per-symbol, per-timeframe JSC analysis."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import product
import logging
from collections.abc import Iterable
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


def _ngram_distribution_with_gaps(
    sequence: Iterable[str], n: int, smoothing: float = 0.5
) -> dict[str, float]:
    """Count n-grams within valid contiguous runs; never bridge missing candles."""
    if n < 1 or n > 5:
        raise ValueError("n must be between 1 and 5")
    if smoothing <= 0:
        raise ValueError("smoothing must be positive")
    categories = ["".join(chars) for chars in product(ALPHABET, repeat=n)]
    counts: Counter[str] = Counter()
    run: list[str] = []

    def flush() -> None:
        if len(run) >= n:
            counts.update("".join(run[i:i + n]) for i in range(len(run) - n + 1))
        run.clear()

    for value in sequence:
        symbol = str(value).upper()
        if symbol in ALPHABET:
            run.append(symbol)
        else:
            flush()
    flush()
    denominator = sum(counts.values()) + smoothing * len(categories)
    return {
        category: (counts.get(category, 0) + smoothing) / denominator
        for category in categories
    }


def _semantic_shift(
    channel: str, centroid: dict[str, float], latest: dict[str, float]
) -> dict[str, object]:
    """Describe category-balance movement without turning it into a trade signal."""
    center_positive = centroid["G"] + centroid["T"]
    latest_positive = latest["G"] + latest["T"]
    center_negative = centroid["A"] + centroid["C"]
    latest_negative = latest["A"] + latest["C"]
    if channel == "pressure_dna":
        label = "Porsi kategori taker-buy (G+T)"
    elif channel in {"volume_dna", "price_dna"}:
        label = "Porsi candle naik (G+T)"
    else:
        label = "Porsi kategori positif (G+T)"
    result: dict[str, object] = {
        "label": label,
        "latest_positive_share": latest_positive,
        "latest_negative_share": latest_negative,
        "latest_net_balance": latest_positive - latest_negative,
        "center_positive_share": center_positive,
        "center_negative_share": center_negative,
        "center_net_balance": center_positive - center_negative,
        "net_balance_delta": (latest_positive - latest_negative) - (center_positive - center_negative),
    }
    if channel == "volume_dna":
        latest_high = latest["C"] + latest["T"]
        center_high = centroid["C"] + centroid["T"]
        result["latest_high_volume_share"] = latest_high
        result["center_high_volume_share"] = center_high
        result["high_volume_share_delta"] = latest_high - center_high
    return result


def analyze_channel_centroid(
    sequence: str | Iterable[str],
    window_size: int = DEFAULT_DISTRIBUTION_WINDOW,
    min_history_windows: int = MIN_HISTORY_WINDOWS,
    channel: str = "generic",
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

    # Preserve positional gaps. Removing invalid symbols would silently join
    # observations from opposite sides of a missing candle into one fake window.
    raw = list(sequence) if not isinstance(sequence, str) else list(sequence)
    raw = [str(symbol).upper() if str(symbol).upper() in ALPHABET else "" for symbol in raw]
    required = (min_history_windows + 1) * window_size
    if len(raw) < required:
        return {
            "status": "insufficient_history",
            "observations": len(raw),
            "valid_observations": sum(bool(x) for x in raw),
            "window_size": window_size,
            "history_windows": 0,
            "centroid": None,
            "latest_distribution": None,
            "semantic_shift": None,
            "jsd_to_centroid_nats": None,
            "converged": False,
            "iterations": 0,
            "objective_jsd_nats": None,
        }

    latest_window = raw[-window_size:]
    if len(latest_window) != window_size or any(not symbol for symbol in latest_window):
        return {
            "status": "incomplete_latest_window",
            "observations": len(raw),
            "valid_observations": sum(bool(x) for x in raw),
            "window_size": window_size,
            "history_windows": 0,
            "centroid": None,
            "latest_distribution": None,
            "semantic_shift": None,
            "jsd_to_centroid_nats": None,
            "converged": False,
            "iterations": 0,
            "objective_jsd_nats": None,
        }

    # Anchor windows backwards from the latest window. Invalid historical
    # windows are skipped, never compacted across missing observations.
    cursor = len(raw) - window_size
    historical_windows: list[str] = []
    while cursor >= window_size:
        candidate = raw[cursor - window_size:cursor]
        if len(candidate) == window_size and all(candidate):
            historical_windows.append("".join(candidate))
        cursor -= window_size
    if len(historical_windows) < min_history_windows:
        return {
            "status": "insufficient_history",
            "observations": len(raw),
            "valid_observations": sum(bool(x) for x in raw),
            "window_size": window_size,
            "history_windows": len(historical_windows),
            "centroid": None,
            "latest_distribution": None,
            "semantic_shift": None,
            "jsd_to_centroid_nats": None,
            "converged": False,
            "iterations": 0,
            "objective_jsd_nats": None,
        }

    historical_distributions = [
        _distribution_from_window(window) for window in historical_windows
    ]
    latest_distribution = _distribution_from_window("".join(latest_window))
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
        "observations": len(raw),
        "valid_observations": sum(bool(x) for x in raw),
        "window_size": window_size,
        "history_windows": len(historical_distributions),
        "centroid": centroid_distribution,
        "latest_distribution": latest_distribution,
        "semantic_shift": _semantic_shift(channel, centroid_distribution, latest_distribution),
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
        raw_sequence = encoded[channel].tolist()
        seq = clean_sequence(raw_sequence)
        dist = _ngram_distribution_with_gaps(raw_sequence, n=ngram_n)
        record[f"{channel}_sequence"] = "".join(symbol if symbol else "." for symbol in raw_sequence)
        record[f"{channel}_entropy"] = _entropy(dist)
        record[f"{channel}_distribution"] = dist
        record[f"{channel}_observations"] = len(raw_sequence)

        # JSC uses four unigram probabilities; bigram output remains a separate
        # descriptive statistic and is not silently mixed into the JSC simplex.
        analysis = analyze_channel_centroid(raw_sequence, window_size=distribution_window, channel=channel)
        record[f"{channel}_jsc"] = analysis
        channel_statuses.append(analysis["status"])

    record["jsc_status"] = (
        "ready" if all(status == "ready" for status in channel_statuses)
        else "warming_up" if any(status in {"insufficient_history", "incomplete_latest_window"} for status in channel_statuses)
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
