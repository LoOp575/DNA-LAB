from cyt_dna_lab.live_scan import analyze_channel_centroid, _ngram_distribution_with_gaps


def test_channel_centroid_uses_history_and_keeps_latest_separate():
    result = analyze_channel_centroid("AAAACCCCGGGG", window_size=4)
    assert result["status"] == "ready"
    assert result["history_windows"] == 2
    assert result["latest_distribution"] == {
        "A": 1 / 12, "C": 1 / 12, "G": 0.75, "T": 1 / 12
    }
    assert abs(sum(result["centroid"].values()) - 1.0) < 1e-10
    assert result["jsd_to_centroid_nats"] >= 0


def test_channel_centroid_reports_insufficient_history():
    result = analyze_channel_centroid("AAAACCCC", window_size=4)
    assert result["status"] == "insufficient_history"
    assert result["centroid"] is None


def test_channel_centroid_does_not_compact_missing_positions():
    sequence = ["A"] * 20 + [""] * 20 + ["G"] * 20
    result = analyze_channel_centroid(sequence, window_size=20)
    assert result["status"] == "insufficient_history"
    assert result["history_windows"] == 1
    assert result["valid_observations"] == 40


def test_pressure_semantic_shift_uses_documented_buy_side_categories():
    result = analyze_channel_centroid(
        ["A"] * 40 + ["T"] * 20,
        window_size=20,
        channel="pressure_dna",
    )
    assert result["status"] == "ready"
    shift = result["semantic_shift"]
    assert shift["label"] == "Porsi kategori taker-buy (G+T)"
    assert shift["latest_positive_share"] > shift["center_positive_share"]
    assert shift["net_balance_delta"] > 0


def test_incomplete_latest_window_is_not_reported_as_ready():
    sequence = ["A"] * 40 + ["G"] * 19 + [""]
    result = analyze_channel_centroid(sequence, window_size=20)
    assert result["status"] == "incomplete_latest_window"
    assert result["centroid"] is None


def test_ngram_distribution_does_not_create_pairs_across_missing_candles():
    result = _ngram_distribution_with_gaps(["A", "C", "", "G", "T"], n=2)
    assert len(result) == 16
    assert result["AC"] > result["AG"]
    assert result["GT"] > result["AG"]
    assert result["CG"] == result["AG"]


def test_missing_close_is_not_forward_filled_into_a_fake_return():
    import pandas as pd
    from cyt_dna_lab.dna import encode_frame

    frame = pd.DataFrame({
        "close": [100.0, 101.0, float("nan"), 103.0, 104.0],
        "volume": [10.0] * 5,
        "taker_buy_base_volume": [6.0] * 5,
    })
    encoded = encode_frame(frame, volume_window=2, price_threshold_window=5)
    assert pd.isna(encoded.loc[3, "return"])
    assert encoded.loc[3, "price_dna"] == ""
