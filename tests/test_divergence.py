import numpy as np
import pytest

from cyt_dna_lab.divergence import (
    jensen_shannon_centroid,
    jensen_shannon_distance,
    jensen_shannon_divergence,
)


def test_jsd_is_symmetric_and_zero_for_identical_distributions():
    p = [0.7, 0.2, 0.1]
    q = [0.1, 0.2, 0.7]
    assert jensen_shannon_divergence(p, p) == pytest.approx(0.0)
    assert jensen_shannon_divergence(p, q) == pytest.approx(
        jensen_shannon_divergence(q, p)
    )
    assert 0 <= jensen_shannon_divergence(p, q) <= np.log(2)


def test_js_distance_is_square_root_of_jsd():
    value = jensen_shannon_divergence([1, 0], [0, 1])
    assert jensen_shannon_distance([1, 0], [0, 1]) == pytest.approx(np.sqrt(value))


def test_cccp_centroid_is_on_probability_simplex_and_symmetric_case():
    centroid, info = jensen_shannon_centroid(
        [[0.8, 0.2], [0.2, 0.8]], return_info=True
    )
    assert np.all(centroid > 0)
    assert centroid.sum() == pytest.approx(1.0)
    assert centroid[0] == pytest.approx(0.5, abs=1e-7)
    assert info["converged"] is True
    assert info["iterations"] > 0


def test_identical_distributions_return_the_same_centroid():
    expected = np.array([0.1, 0.2, 0.3, 0.4])
    centroid, info = jensen_shannon_centroid(
        [expected, expected, expected], return_info=True
    )
    assert np.allclose(centroid, expected, atol=1e-8)
    assert info["converged"] is True


def test_weighted_centroid_accepts_weights():
    centroid = jensen_shannon_centroid(
        [[0.8, 0.2], [0.2, 0.8]], weights=[0.9, 0.1]
    )
    assert centroid[0] > 0.5
    assert centroid.sum() == pytest.approx(1.0)


def test_centroid_rejects_invalid_weights():
    with pytest.raises(ValueError):
        jensen_shannon_centroid([[0.5, 0.5], [0.2, 0.8]], weights=[0, 0])
