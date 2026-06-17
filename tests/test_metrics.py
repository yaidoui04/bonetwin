from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bonetwin.residuals.delong import delong_test
from bonetwin.residuals.discrimination import auc_score


def _labelled(seed: int, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n).astype(np.int64)
    scores = rng.normal(y.astype(np.float64), 1.0)
    return y, scores


@settings(max_examples=30, deadline=None)
@given(seed=st.integers(min_value=0, max_value=5000), scale=st.floats(0.1, 5.0))
def test_auc_invariant_to_positive_affine(seed: int, scale: float) -> None:
    y, scores = _labelled(seed)
    base = auc_score(y, scores)
    transformed = auc_score(y, scale * scores + 3.0)
    assert abs(base - transformed) < 1e-9


def test_auc_perfect_separation() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    assert auc_score(y, scores) == 1.0


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(min_value=0, max_value=5000))
def test_delong_pvalue_in_unit_interval(seed: int) -> None:
    y, a = _labelled(seed)
    _, b = _labelled(seed + 1)
    _, _, p = delong_test(y, a, b[: y.shape[0]])
    assert 0.0 <= p <= 1.0


def test_delong_identical_scores_gives_high_pvalue() -> None:
    y, a = _labelled(7)
    _, _, p = delong_test(y, a, a.copy())
    assert p > 0.99
