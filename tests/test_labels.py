import pandas as pd

from cyt_dna_lab.labels import add_forward_class


def test_forward_labels_use_future_close_and_leave_tail_unlabeled():
    frame = pd.DataFrame({"close": [100, 104, 97, 110]})
    result = add_forward_class(frame, horizon_bars=1, positive_threshold=0.03, negative_threshold=-0.03)
    assert result.loc[0, "forward_class"] == "bullish"
    assert result.loc[1, "forward_class"] == "bearish"
    assert result.loc[2, "forward_class"] == "bullish"
    assert pd.isna(result.loc[3, "forward_class"])
