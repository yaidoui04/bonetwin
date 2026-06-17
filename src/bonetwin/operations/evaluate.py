"""CLI: train, calibrate, then report the primary-endpoint table."""

from __future__ import annotations

from pathlib import Path

import typer

from bonetwin.bulletin.t1_main import evaluate_primary
from bonetwin.bulletin.t7_phenotype import evaluate_phenotype
from bonetwin.inversion.pipeline import BoneTwinPipeline
from bonetwin.network.synthesis import synthesize
from bonetwin.recorder.config import load_config
from bonetwin.recorder.telemetry import get_logger

_LOG = get_logger("bonetwin.eval")


def run(
    config: Path | None = typer.Argument(None),
    overrides: list[str] | None = typer.Argument(None),
) -> None:
    cfg = load_config(config, list(overrides) if overrides else None)
    pipeline = BoneTwinPipeline(cfg)
    pipeline.run()
    test = synthesize(cfg.data, cfg.data.n_test, cfg.data.seed + 2)
    result = pipeline.triage(test, alpha=0.05)
    primary = evaluate_primary(
        result.p_hat,
        test.endpoint,
        test.stratum_key(),
        result.lo,
        result.hi,
        target_coverage=0.95,
        n_boot=cfg.report.n_bootstrap,
        seed=cfg.seed,
    )
    phenotype = evaluate_phenotype(
        test.delta_tscore.astype("float64"),
        test.endpoint,
        cfg.swarms.relative_risk_reduction,
        cfg.swarms.bic_max_components,
        cfg.seed,
    )
    _LOG.info("T1 primary: %s", primary)
    _LOG.info("T7 phenotype: %s", phenotype)


def main() -> None:
    typer.run(run)


if __name__ == "__main__":
    main()
