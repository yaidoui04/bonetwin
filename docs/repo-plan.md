# Repo Plan

## Layout
src-layout package `bonetwin`, organised as a seismograph network: each
sub-package is one stage from record -> propagate -> threshold -> cluster,
plus the formal-property bounds.

    sensors/      dual-tower FM encoding + instrument-response (HU) correction + traces
    propagation/  latent SDE medium (drift/diffusion), Euler-Maruyama marching, origin posterior, picker decoder, ensemble MC, station
    misfit/       ELBO objective with KL annealing
    alerts/       conformity scoring, stratified thresholds, 3-level funnel
    swarms/       GMM K=2 phenotype mixture + treatment benefit (NNT)
    residuals/    AUC/CI, DeLong, coverage gap, Brier, bootstrap
    bounds/       Theorem 1-3 numerical verifiers
    network/      endpoints + synthetic-cohort synthesis + types
    inversion/    pipeline (Alg.1), trainer, seed, checkpoint, ema, schedule
    bulletin/     T1/T2/T4/T7 evaluation loops
    recorder/     OmegaConf load, schema, telemetry
    operations/   typer CLIs: train / eval / infer / export_onnx

## Config
OmegaConf structured configs. Dataclasses in `recorder/schema.py` define the
schema; YAML files in `configs/**` provide values; `recorder/config.py` merges
defaults + file + dotlist CLI overrides.

## Dependencies (pinned)
torch==2.4.1, numpy==1.26.4, scipy==1.13.1, scikit-learn==1.5.1,
omegaconf==2.3.0, typer==0.12.5, onnx==1.16.2.
Dev: pytest==8.3.2, hypothesis==6.112.0, ruff==0.6.4, black==24.8.0,
isort==5.13.2, mypy==1.11.2, pre-commit==3.8.0.

## Tests
Property/statistical-led (Hypothesis):
- conformal marginal coverage >= 1-alpha (Theorem 1) over random label streams;
- stratified gap bound holds (Theorem 2);
- synergy lower bound monotonicity I_123 >= 0 (Theorem 3);
- SDE integrator metamorphic: diffusion=0 collapses to deterministic ODE;
- DeLong p in [0,1], AUC invariant to score affine transform.
Unit: endpoint logic, GMM BIC selection, NNT arithmetic, HU response correction.
Smoke: tests/test_training_smoke.py trains 2 steps on _smoke.yaml, ELBO drops.
