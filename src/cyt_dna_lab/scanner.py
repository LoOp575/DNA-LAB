"""Small research scanner utilities; prediction probabilities are not produced here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cyt_dna_lab.dna import encode_frame, ngram_distribution
from cyt_dna_lab.divergence import jensen_shannon_divergence


@dataclass
class ReferenceCentroids:
    bullish: np.ndarray
    sideways: np.ndarray
    bearish: np.ndarray
    categories: tuple[str, ...]


def compare_to_centroids(
    distribution: dict[str, float], centroids: ReferenceCentroids
) -> dict[str, float | str]:
    """Return raw JSD distances and nearest reference, not calibrated probabilities."""
    categories = tuple(distribution.keys())
    if categories != centroids.categories:
        raise ValueError("Distribution categories/order must match centroid categories")
    vector = np.asarray(list(distribution.values()), dtype=float)
    distances = {
        "bullish_jsd": jensen_shannon_divergence(vector, centroids.bullish),
        "sideways_jsd": jensen_shannon_divergence(vector, centroids.sideways),
        "bearish_jsd": jensen_shannon_divergence(vector, centroids.bearish),
    }
    nearest = min(distances, key=distances.get)
    return {**distances, "nearest_reference": nearest.removesuffix("_jsd")}


def inspect_market_frame(frame: pd.DataFrame, n: int = 2) -> dict[str, object]:
    """Encode a market frame and summarize the latest channel distributions."""
    encoded = encode_frame(frame)
    result: dict[str, object] = {"encoded": encoded}
    for channel in ("price_dna", "volume_dna", "pressure_dna"):
        sequence = "".join(s for s in encoded[channel].astype(str) if s in "ACGT")
        result[f"{channel}_sequence"] = sequence
        result[f"{channel}_distribution"] = ngram_distribution(sequence, n=n)
    return result
