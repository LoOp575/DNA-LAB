"""Four-state market DNA encoders and n-gram distributions.

Symbol mapping is fixed: A=00, C=01, G=10, T=11.
Thresholds must be fitted on the training window only.
"""

from collections import Counter
from itertools import product
from math import prod
from typing import Iterable

import numpy as np
import pandas as pd

ALPHABET = ("A", "C", "G", "T")
BINARY = {"A": "00", "C": "01", "G": "10", "T": "11"}


def encode_signed(values: Iterable[float], strong_threshold: float) -> list[str]:
    """Encode signed returns: strong down=A, weak down=C, weak up=G, strong up=T."""
    if strong_threshold <= 0:
        raise ValueError("strong_threshold must be positive")
    result: list[str] = []
    for raw in values:
        value = float(raw)
        if not np.isfinite(value):
            result.append("")
        elif value <= -strong_threshold:
            result.append("A")
        elif value < 0:
            result.append("C")
        elif value < strong_threshold:
            result.append("G")
        else:
            result.append("T")
    return result


def encode_volume(
    returns: Iterable[float], volume: Iterable[float], baseline: Iterable[float]
) -> list[str]:
    """Encode volume regime conditioned on direction.

    A=low-volume down, C=high-volume down, G=low-volume up, T=high-volume up.
    Zero return is treated as the non-negative direction.
    """
    output: list[str] = []
    for ret, vol, base in zip(returns, volume, baseline, strict=True):
        ret, vol, base = float(ret), float(vol), float(base)
        if not all(np.isfinite(x) for x in (ret, vol, base)) or base <= 0:
            output.append("")
        elif ret < 0 and vol < base:
            output.append("A")
        elif ret < 0:
            output.append("C")
        elif vol < base:
            output.append("G")
        else:
            output.append("T")
    return output


def encode_pressure(
    taker_buy_volume: Iterable[float],
    total_volume: Iterable[float],
    weak_sell_max: float = 0.45,
    weak_buy_max: float = 0.55,
) -> list[str]:
    """Encode taker-buy share: strong sell=A, weak sell=C, weak buy=G, strong buy=T."""
    if not 0 <= weak_sell_max < weak_buy_max <= 1:
        raise ValueError("Require 0 <= weak_sell_max < weak_buy_max <= 1")
    output: list[str] = []
    for buy, total in zip(taker_buy_volume, total_volume, strict=True):
        buy, total = float(buy), float(total)
        if not np.isfinite(buy) or not np.isfinite(total) or total <= 0:
            output.append("")
            continue
        share = buy / total
        if share < weak_sell_max:
            output.append("A")
        elif share < 0.5:
            output.append("C")
        elif share <= weak_buy_max:
            output.append("G")
        else:
            output.append("T")
    return output


def clean_sequence(sequence: Iterable[str]) -> str:
    """Join valid symbols, ignoring missing observations."""
    symbols = [str(s).upper() for s in sequence if str(s).upper() in ALPHABET]
    return "".join(symbols)


def ngram_distribution(
    sequence: str, n: int = 1, smoothing: float = 0.5
) -> dict[str, float]:
    """Return a normalized probability distribution over all 4**n possible n-grams."""
    if n < 1 or n > 5:
        raise ValueError("n must be between 1 and 5")
    if smoothing <= 0:
        raise ValueError("smoothing must be positive")
    seq = clean_sequence(sequence)
    categories = ["".join(chars) for chars in product(ALPHABET, repeat=n)]
    counts = Counter(seq[i : i + n] for i in range(max(0, len(seq) - n + 1)))
    denominator = sum(counts.values()) + smoothing * len(categories)
    return {key: (counts.get(key, 0) + smoothing) / denominator for key in categories}


def distribution_vector(distribution: dict[str, float]) -> np.ndarray:
    """Convert an ordered probability mapping to a validated NumPy vector."""
    values = np.asarray(list(distribution.values()), dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("distribution must contain at least one category")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("probabilities must be finite and non-negative")
    total = values.sum()
    if total <= 0:
        raise ValueError("probability mass must be positive")
    return values / total


def encode_frame(frame: pd.DataFrame, volume_window: int = 20) -> pd.DataFrame:
    """Create the three DNA channels from Binance-style OHLCV columns.

    Expected columns: close, volume, taker_buy_base_volume.
    The first return and incomplete rolling baselines remain missing.
    """
    required = {"close", "volume", "taker_buy_base_volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if volume_window < 2:
        raise ValueError("volume_window must be >= 2")

    out = frame.copy()
    close = pd.to_numeric(out["close"], errors="coerce")
    volume = pd.to_numeric(out["volume"], errors="coerce")
    taker_buy = pd.to_numeric(out["taker_buy_base_volume"], errors="coerce")
    returns = close.pct_change()
    valid_abs_returns = returns.dropna().abs()
    threshold = float(valid_abs_returns.quantile(0.75)) if not valid_abs_returns.empty else 0.01
    threshold = max(threshold, 1e-8)

    baseline = volume.shift(1).rolling(volume_window, min_periods=volume_window).median()
    out["return"] = returns
    out["price_dna"] = encode_signed(returns.fillna(np.nan), threshold)
    out["volume_dna"] = encode_volume(returns, volume, baseline)
    out["pressure_dna"] = encode_pressure(taker_buy, volume)
    out["price_strong_threshold"] = threshold
    return out
