import numpy as np
import pandas as pd

from cyt_dna_lab.btc_walkforward import insert_missing_candles, summarize_relationship


def test_insert_missing_candles_preserves_gap_as_nan_row():
    frame = pd.DataFrame({
        "open_time": pd.to_datetime([
            "2026-01-01T00:00:00Z",
            "2026-01-01T02:00:00Z",
        ]),
        "close": [100.0, 102.0],
        "volume": [10.0, 12.0],
    })
    result = insert_missing_candles(frame, "1h")
    assert len(result) == 3
    assert pd.isna(result.loc[1, "close"])


def test_relationship_summary_uses_chronological_holdout():
    feature = np.arange(1.0, 21.0).tolist()
    returns = np.arange(1.0, 21.0).tolist()
    result = summarize_relationship(feature, returns, train_fraction=0.7)
    assert result["status"] == "evaluated"
    assert result["train_n"] == 14
    assert result["test_n"] == 6
    assert result["test_spearman_rho"] == 1.0
    assert result["test_feature_sign_agreement"] == 1.0


def test_relationship_summary_reports_small_samples_instead_of_fabricating_metrics():
    result = summarize_relationship([1.0, 2.0, 3.0], [0.1, 0.2, 0.3])
    assert result["status"] == "insufficient_samples"
    assert result["n"] == 3
