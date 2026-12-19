"""Forward-return labels for research targets; never use as live features."""

import numpy as np
import pandas as pd


def add_forward_class(
    frame: pd.DataFrame,
    horizon_bars: int = 3,
    positive_threshold: float = 0.03,
    negative_threshold: float = -0.03,
    close_column: str = "close",
) -> pd.DataFrame:
    """Add forward_return and forward_class using only future close as the target.

    Thresholds are fractions: 0.03 means +3%. The caller must ensure these
    target columns are excluded from all feature construction.
    """
    if horizon_bars < 1:
        raise ValueError("horizon_bars must be >= 1")
    if positive_threshold <= 0 or negative_threshold >= 0:
        raise ValueError("positive threshold must be > 0 and negative threshold < 0")
    if negative_threshold >= positive_threshold:
        raise ValueError("negative threshold must be smaller than positive threshold")
    if close_column not in frame:
        raise ValueError(f"Missing close column: {close_column}")

    out = frame.copy()
    close = pd.to_numeric(out[close_column], errors="coerce")
    forward = close.shift(-horizon_bars) / close - 1.0
    out["forward_return"] = forward
    out["forward_class"] = np.select(
        [forward >= positive_threshold, forward <= negative_threshold],
        ["bullish", "bearish"],
        default="sideways",
    )
    out.loc[forward.isna(), "forward_class"] = None
    return out
