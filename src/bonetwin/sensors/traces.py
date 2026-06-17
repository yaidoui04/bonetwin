"""Volume materialisation and batching for the encode step.

Ref: Sec. III-A stratifier g=(sex, age, vendor); Sec. III-B 96^3 ROI input.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from bonetwin.network.types import Cohort

N_VENDORS = 4


class Sample(TypedDict):
    volume: torch.Tensor
    context: torch.Tensor
    baseline: torch.Tensor
    delta: torch.Tensor
    endpoint: torch.Tensor
    phenotype: torch.Tensor
    stratum: torch.Tensor


class Batch(TypedDict):
    volume: torch.Tensor
    context: torch.Tensor
    baseline: torch.Tensor
    delta: torch.Tensor
    endpoint: torch.Tensor
    phenotype: torch.Tensor
    stratum: torch.Tensor


class BoneVolumes(Dataset[Sample]):
    def __init__(self, cohort: Cohort, volume_size: int) -> None:
        self.cohort = cohort
        self.volume_size = volume_size
        self._stratum = cohort.stratum_key()

    def __len__(self) -> int:
        return len(self.cohort)

    def _render(self, index: int) -> torch.Tensor:
        rng = np.random.default_rng(1000 + index)
        size = self.volume_size
        axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
        gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
        radius = np.sqrt(gx**2 + gy**2 + gz**2)
        cortical = np.exp(-((radius - 0.8) ** 2) / 0.02)
        density = float(self.cohort.baseline_tscore[index] + 2.5)
        trabecular = density * np.exp(-(radius**2) / 0.5)
        texture = rng.normal(0.0, 0.05, size=(size, size, size)).astype(np.float32)
        volume = 1500.0 * cortical + 400.0 * trabecular + 50.0 * texture
        return torch.from_numpy(volume).float().unsqueeze(0)

    def __getitem__(self, index: int) -> Sample:
        c = self.cohort
        context = torch.tensor(
            [
                float(c.sex[index]),
                (float(c.age[index]) - 70.0) / 10.0,
                float(c.vendor[index]) / N_VENDORS,
            ],
            dtype=torch.float32,
        )
        return Sample(
            volume=self._render(index),
            context=context,
            baseline=torch.tensor(float(c.baseline_tscore[index]), dtype=torch.float32),
            delta=torch.tensor(float(c.delta_tscore[index]), dtype=torch.float32),
            endpoint=torch.tensor(int(c.endpoint[index]), dtype=torch.long),
            phenotype=torch.tensor(int(c.phenotype[index]), dtype=torch.long),
            stratum=torch.tensor(int(self._stratum[index]), dtype=torch.long),
        )


def collate(samples: list[Sample]) -> Batch:
    return Batch(
        volume=torch.stack([s["volume"] for s in samples]),
        context=torch.stack([s["context"] for s in samples]),
        baseline=torch.stack([s["baseline"] for s in samples]),
        delta=torch.stack([s["delta"] for s in samples]),
        endpoint=torch.stack([s["endpoint"] for s in samples]),
        phenotype=torch.stack([s["phenotype"] for s in samples]),
        stratum=torch.stack([s["stratum"] for s in samples]),
    )
