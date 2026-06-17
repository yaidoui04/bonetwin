from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from bonetwin.inversion.seed import set_seed
from bonetwin.inversion.trainer import Trainer
from bonetwin.misfit.objective import kl_weight
from bonetwin.network.synthesis import synthesize
from bonetwin.propagation.station import BoneTwin
from bonetwin.recorder.schema import Config
from bonetwin.sensors.traces import BoneVolumes, collate


def test_two_step_training_reduces_elbo(smoke_config: Config) -> None:
    set_seed(smoke_config.seed)
    cohort = synthesize(smoke_config.data, smoke_config.data.n_train, seed=0)
    loader: DataLoader = DataLoader(
        BoneVolumes(cohort, smoke_config.sensors.volume_size),
        batch_size=smoke_config.optim.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    model = BoneTwin(smoke_config.sensors, smoke_config.propagation)
    trainer = Trainer(
        model, smoke_config.optim, smoke_config.misfit, torch.device("cpu"), total_steps=2
    )
    beta = kl_weight(0, smoke_config.misfit.kl_warmup_epochs, smoke_config.misfit.beta_kl_max)
    batch = next(iter(loader))
    first = trainer.train_step(batch, beta)
    last = first
    for _ in range(4):
        last = trainer.train_step(batch, beta)
    assert last < first


def test_pipeline_triage_produces_three_bucket_labels(smoke_config: Config) -> None:
    from bonetwin.inversion.pipeline import BoneTwinPipeline

    pipeline = BoneTwinPipeline(smoke_config)
    pipeline.run()
    cohort = synthesize(smoke_config.data, smoke_config.data.n_test, seed=5)
    result = pipeline.triage(cohort, alpha=0.05)
    assert result.bucket.shape[0] == len(cohort)
    assert set(result.bucket.tolist()).issubset({0, 1, 2})
