"""Synthetic pre-osteoporotic cohort matching Tables I-III marginals.

Ref: Sec. III-A problem set-up; Sec. III-D / IV-E phenotype statistics.
"""

from __future__ import annotations

import numpy as np

from bonetwin.network.endpoints import primary_endpoint, sample_trajectory, trajectory_grid
from bonetwin.network.types import Cohort
from bonetwin.recorder.schema import DataConfig

N_VENDORS = 4
DESCRIPTOR_DIM = 32


def _baseline_tscore(rng: np.random.Generator, n: int) -> np.ndarray:
    raw = rng.normal(-1.75, 0.45, size=n)
    return np.clip(raw, -2.49, -1.0).astype(np.float32)


def synthesize(cfg: DataConfig, n: int, seed: int) -> Cohort:
    rng = np.random.default_rng(seed)
    baseline = _baseline_tscore(rng, n)
    sex = rng.integers(0, 2, size=n).astype(np.int64)
    age = rng.normal(73.0, 6.5, size=n).astype(np.float32)
    age = np.clip(age, 50.0, 89.0).astype(np.float32)
    vendor = rng.integers(0, N_VENDORS, size=n).astype(np.int64)

    women_old = (sex == 1) & (age >= 70.0)
    fast_prob = np.where(women_old, cfg.fast_fraction * 1.6, cfg.fast_fraction * 0.85)
    is_fast = rng.random(n) < np.clip(fast_prob, 0.0, 1.0)
    phenotype = is_fast.astype(np.int64)

    delta_fast = rng.normal(cfg.fast_mean_delta, cfg.fast_sd, size=n)
    delta_slow = rng.normal(cfg.slow_mean_delta, cfg.slow_sd, size=n)
    delta = np.where(is_fast, delta_fast, delta_slow).astype(np.float32)

    grid = trajectory_grid(5.0, 0.25)
    trajectory = sample_trajectory(baseline, delta, grid)
    endpoint = primary_endpoint(trajectory)

    descriptor = _descriptor(rng, baseline, delta, sex, age, vendor)

    return Cohort(
        baseline_tscore=baseline,
        delta_tscore=delta,
        trajectory=trajectory,
        endpoint=endpoint,
        phenotype=phenotype,
        sex=sex,
        age=age,
        vendor=vendor,
        descriptor=descriptor,
    )


def _descriptor(
    rng: np.random.Generator,
    baseline: np.ndarray,
    delta: np.ndarray,
    sex: np.ndarray,
    age: np.ndarray,
    vendor: np.ndarray,
) -> np.ndarray:
    n = baseline.shape[0]
    out = np.zeros((n, DESCRIPTOR_DIM), dtype=np.float32)
    out[:, 0] = baseline
    out[:, 1] = delta
    out[:, 2] = (age - 70.0) / 10.0
    out[:, 3] = sex.astype(np.float32)
    out[:, 4] = vendor.astype(np.float32) / N_VENDORS
    out[:, 5:] = rng.normal(0.0, 0.1, size=(n, DESCRIPTOR_DIM - 5)).astype(np.float32)
    out[:, 5] += baseline * 0.5
    out[:, 6] += delta * 0.5
    return out


def split_cohort(cfg: DataConfig) -> dict[str, Cohort]:
    return {
        "train": synthesize(cfg, cfg.n_train, cfg.seed),
        "calibration": synthesize(cfg, cfg.n_calibration, cfg.seed + 1),
        "test": synthesize(cfg, cfg.n_test, cfg.seed + 2),
    }
