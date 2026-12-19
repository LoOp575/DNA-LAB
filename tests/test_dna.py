import pandas as pd
import pytest

from cyt_dna_lab.dna import (
    encode_pressure,
    encode_signed,
    encode_volume,
    ngram_distribution,
)


def test_two_bit_symbol_mapping_and_signed_encoding():
    assert encode_signed([-0.04, -0.01, 0.01, 0.04], 0.03) == ["A", "C", "G", "T"]


def test_volume_encoding_uses_direction_and_relative_volume():
    assert encode_volume([-1, -1, 1, 1], [5, 20, 5, 20], [10, 10, 10, 10]) == [
        "A", "C", "G", "T"
    ]


def test_pressure_encoding():
    assert encode_pressure([2, 4.6, 5.4, 8], [10, 10, 10, 10]) == ["A", "C", "G", "T"]


def test_ngram_distribution_is_normalized_and_complete():
    dist = ngram_distribution("ACGT", n=2)
    assert len(dist) == 16
    assert sum(dist.values()) == pytest.approx(1.0)
    assert dist["AC"] > dist["AA"]


def test_encode_frame_requires_expected_columns():
    with pytest.raises(ValueError):
        from cyt_dna_lab.dna import encode_frame
        encode_frame(pd.DataFrame({"close": [1, 2]}))
