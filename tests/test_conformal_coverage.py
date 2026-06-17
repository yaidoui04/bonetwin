from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bonetwin.alerts.thresholds import conformal_quantile
from bonetwin.bounds.marginal import marginal_coverage


def _draw(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    latent = rng.normal(0.0, 1.5, size=n)
    p = 1.0 / (1.0 + np.exp(-latent))
    y = (rng.random(n) < p).astype(np.int64)
    p_obs = np.clip(p + rng.normal(0.0, 0.05, size=n), 1e-3, 1 - 1e-3)
    return p_obs, y


@settings(max_examples=40, deadline=None)
@given(
    alpha=st.sampled_from([0.01, 0.05, 0.10]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_marginal_coverage_meets_guarantee(alpha: float, seed: int) -> None:
    p_cal, y_cal = _draw(3000, seed)
    p_test, y_test = _draw(3000, seed + 1)
    coverage = marginal_coverage(p_cal, y_cal, p_test, y_test, alpha)
    assert coverage >= 1.0 - alpha - 0.04


def test_conformal_quantile_is_monotone_in_alpha() -> None:
    rng = np.random.default_rng(0)
    scores = np.abs(rng.normal(size=500))
    q_strict = conformal_quantile(scores, 0.01)
    q_loose = conformal_quantile(scores, 0.10)
    assert q_strict >= q_loose
