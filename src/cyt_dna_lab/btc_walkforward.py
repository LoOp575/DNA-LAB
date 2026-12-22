"""Chronological BTCUSDT JSC/forward-return research; never emits trade signals."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cyt_dna_lab.collectors.binance import BinanceFuturesClient
from cyt_dna_lab.dna import encode_frame
from cyt_dna_lab.live_scan import analyze_channel_centroid

LOG = logging.getLogger("cyt_dna_lab.btc_walkforward")
INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "2h": 7_200_000,
    "4h": 14_400_000, "6h": 21_600_000, "8h": 28_800_000,
    "12h": 43_200_000, "1d": 86_400_000, "3d": 259_200_000,
}


def insert_missing_candles(frame: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Reindex gaps as missing rows so encoders cannot bridge time gaps."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"Unsupported fixed-duration interval: {interval}")
    if frame.empty:
        return frame.copy()
    ordered = frame.sort_values("open_time").drop_duplicates("open_time").copy()
    index = pd.DatetimeIndex(ordered["open_time"], name="open_time")
    ordered = ordered.set_index("open_time")
    expected = pd.date_range(index.min(), index.max(), freq=pd.Timedelta(milliseconds=INTERVAL_MS[interval]))
    result = ordered.reindex(expected)
    result.index.name = "open_time"
    return result.reset_index()


def summarize_relationship(feature: list[float], forward_returns: list[float], train_fraction: float = 0.7) -> dict[str, object]:
    """Describe a feature/return relationship on a chronological holdout."""
    x = np.asarray(feature, dtype=float)
    y = np.asarray(forward_returns, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = int(len(x))
    split = int(n * train_fraction)
    if n < 10 or split < 5 or n - split < 5:
        return {"status": "insufficient_samples", "n": n, "train_n": split, "test_n": n - split}
    train_x, train_y = x[:split], y[:split]
    test_x, test_y = x[split:], y[split:]
    rho, p_value = spearmanr(test_x, test_y)
    nonzero = test_x != 0
    directional = float(np.mean(np.sign(test_x[nonzero]) == np.sign(test_y[nonzero]))) if nonzero.any() else None
    train_up_rate = float(np.mean(train_y > 0))
    baseline_direction = 1 if train_up_rate >= 0.5 else -1
    baseline_accuracy = float(np.mean(np.sign(test_y) == baseline_direction))
    positive = test_y[test_x > 0]
    negative = test_y[test_x < 0]
    return {
        "status": "evaluated",
        "n": n,
        "train_n": split,
        "test_n": n - split,
        "test_spearman_rho": float(rho) if np.isfinite(rho) else None,
        "test_spearman_p_value": float(p_value) if np.isfinite(p_value) else None,
        "test_feature_sign_agreement": directional,
        "test_train_majority_baseline_accuracy": baseline_accuracy,
        "test_mean_return_when_feature_positive": float(positive.mean()) if len(positive) else None,
        "test_mean_return_when_feature_negative": float(negative.mean()) if len(negative) else None,
        "test_mean_forward_return": float(test_y.mean()),
        "test_median_forward_return": float(np.median(test_y)),
    }


def build_walkforward_rows(frame: pd.DataFrame, interval: str, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Create point-in-time JSC features and future-return labels."""
    if not horizons or any(h < 1 for h in horizons):
        raise ValueError("Horizons must be positive candle counts")
    data = insert_missing_candles(frame, interval)
    encoded = encode_frame(data)
    max_horizon = max(horizons)
    rows: list[dict[str, object]] = []
    # 90 prior candles warm up the lagged price threshold, then 3 x 20
    # contiguous symbols are required for two historical windows + latest.
    first = 91 + 3 * 20 - 1
    last = len(encoded) - max_horizon
    for index in range(first, last):
        close_now = float(encoded.iloc[index]["close"])
        if not np.isfinite(close_now) or close_now <= 0:
            continue
        features: dict[str, dict[str, object]] = {}
        for channel in ("price_dna", "volume_dna", "pressure_dna"):
            analysis = analyze_channel_centroid(
                encoded[channel].iloc[: index + 1].tolist(),
                window_size=20,
                min_history_windows=2,
                channel=channel,
            )
            if analysis["status"] != "ready":
                break
            shift = analysis["semantic_shift"]
            features[channel] = {
                "jsd_nats": float(analysis["jsd_to_centroid_nats"]),
                "net_balance_delta": float(shift["net_balance_delta"]),
                "latest_positive_share": float(shift["latest_positive_share"]),
            }
        if len(features) != 3:
            continue
        row: dict[str, object] = {
            "open_time": str(encoded.iloc[index]["open_time"]),
            "close": close_now,
        }
        for channel, values in features.items():
            for key, value in values.items():
                row[f"{channel}_{key}"] = value
        for horizon in horizons:
            future_path = pd.to_numeric(encoded.iloc[index + 1:index + horizon + 1]["close"], errors="coerce")
            future_close = float(encoded.iloc[index + horizon]["close"])
            path_is_complete = len(future_path) == horizon and bool(np.isfinite(future_path).all())
            row[f"forward_return_{horizon}"] = future_close / close_now - 1.0 if path_is_complete and future_close > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_rows(rows: pd.DataFrame, horizons: tuple[int, ...], train_fraction: float = 0.7) -> dict[str, object]:
    """Report out-of-time descriptive relationships; no fitted trading model."""
    results: dict[str, object] = {}
    feature_names = [
        f"{channel}_{feature}"
        for channel in ("price_dna", "volume_dna", "pressure_dna")
        for feature in ("net_balance_delta", "jsd_nats")
    ]
    for horizon in horizons:
        label = f"forward_return_{horizon}"
        results[str(horizon)] = {
            feature: summarize_relationship(
                rows[feature].astype(float).tolist(),
                rows[label].astype(float).tolist(),
                train_fraction=train_fraction,
            )
            for feature in feature_names
        }
    return results


def run(interval: str = "1h", limit: int = 1500, horizons: tuple[int, ...] = (1, 3, 6, 12), output_dir: str = "datasets/backtests") -> tuple[Path, Path]:
    client = BinanceFuturesClient()
    candles = client.klines("BTCUSDT", interval=interval, limit=limit, closed_only=True)
    if candles.empty:
        raise RuntimeError("Binance returned no closed BTCUSDT candles")
    rows = build_walkforward_rows(candles, interval, horizons)
    if rows.empty:
        raise RuntimeError("Not enough valid contiguous BTCUSDT history for JSC and forward labels")
    report = {
        "source": "Binance USD-M Futures public klines",
        "symbol": "BTCUSDT",
        "interval": interval,
        "requested_candles": limit,
        "received_candles": int(len(candles)),
        "rows_after_warmup_and_gap_checks": int(len(rows)),
        "horizons_in_candles": list(horizons),
        "train_fraction": 0.7,
        "method": "chronological 70/30 holdout; no model fitting; descriptive feature/forward-return association",
        "results": evaluate_rows(rows, horizons),
        "warning": "Research only. Correlation and sign agreement are not proof of predictive edge, causality, or a trade signal. Overlapping forward labels are dependent.",
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"btc_jsc_walkforward_{interval}"
    rows_path = directory / f"{stem}.csv"
    report_path = directory / f"{stem}.json"
    rows.to_csv(rows_path, index=False)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return rows_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="BTCUSDT real-data JSC forward-return research")
    parser.add_argument("--interval", choices=sorted(INTERVAL_MS), default="1h")
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 6, 12])
    parser.add_argument("--output-dir", default="datasets/backtests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    rows, report = run(args.interval, args.limit, tuple(args.horizons), args.output_dir)
    print(f"BACKTEST_ROWS={rows}")
    print(f"BACKTEST_REPORT={report}")


if __name__ == "__main__":
    main()
