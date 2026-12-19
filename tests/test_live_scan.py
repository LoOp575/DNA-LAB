from cyt_dna_lab.live_scan import analyze_channel_centroid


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
