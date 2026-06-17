"""CLI: run triage on a synthetic patient batch and print bucket counts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import typer

from bonetwin.alerts.levels import HIGH, LOW, UNCERTAIN
from bonetwin.inversion.pipeline import BoneTwinPipeline
from bonetwin.network.synthesis import synthesize
from bonetwin.recorder.config import load_config
from bonetwin.recorder.telemetry import get_logger

_LOG = get_logger("bonetwin.infer")


def run(
    config: Path | None = typer.Argument(None),
    n: int = typer.Option(64),
    overrides: list[str] | None = typer.Argument(None),
) -> None:
    cfg = load_config(config, list(overrides) if overrides else None)
    pipeline = BoneTwinPipeline(cfg)
    pipeline.run()
    patients = synthesize(cfg.data, n, cfg.data.seed + 7)
    result = pipeline.triage(patients, alpha=0.05)
    counts = {
        "low": int(np.sum(result.bucket == LOW)),
        "uncertain": int(np.sum(result.bucket == UNCERTAIN)),
        "high": int(np.sum(result.bucket == HIGH)),
    }
    _LOG.info("triage buckets over %d patients: %s", n, counts)


def main() -> None:
    typer.run(run)


if __name__ == "__main__":
    main()
