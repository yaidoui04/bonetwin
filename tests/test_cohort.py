from __future__ import annotations

import math

import numpy as np

from bonetwin.network.endpoints import primary_endpoint, sample_trajectory, trajectory_grid
from bonetwin.network.synthesis import synthesize
from bonetwin.recorder.schema import DataConfig
from bonetwin.swarms.benefit import number_needed_to_treat
from bonetwin.swarms.mixture import fit_phenotype


def test_endpoint_fires_when_trajectory_crosses_threshold() -> None:
    grid = trajectory_grid(5.0, 0.25)
    baseline = np.array([-1.0, -2.4], dtype=np.float32)
    delta = np.array([-0.2, -0.5], dtype=np.float32)
    traj = sample_trajectory(baseline, delta, grid)
    endpoint = primary_endpoint(traj)
    assert endpoint.tolist() == [0, 1]


def test_phenotype_recovers_two_components_and_fractions() -> None:
    cfg = DataConfig(n_train=4000)
    cohort = synthesize(cfg, 4000, seed=3)
    fit = fit_phenotype(cohort.delta_tscore.astype("float64"), max_components=5, seed=0)
    assert fit.n_components == 2
    assert 0.20 < fit.fast_fraction < 0.45


def test_nnt_matches_published_values() -> None:
    assert math.isclose(number_needed_to_treat(0.621, 0.35), 4.6, abs_tol=0.1)
    assert math.isclose(number_needed_to_treat(0.116, 0.35), 24.6, abs_tol=0.3)


def test_synthetic_baseline_within_pre_osteoporotic_band() -> None:
    cohort = synthesize(DataConfig(), 1024, seed=1)
    assert cohort.baseline_tscore.min() >= -2.5
    assert cohort.baseline_tscore.max() <= -1.0
