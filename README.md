# BoneTwin — Safety Data Sheet

A product data sheet, in the 16-section GHS style, for the `bonetwin` software:
a foundation-model bone digital twin that turns one opportunistic 3D-CT volume
into a five-year DXA T-score trajectory and a distribution-free low/uncertain/high
referral decision. Read it like an SDS — what it is, how to handle it, what it
does under controlled conditions, and how to dispose of its outputs responsibly.

---

## 1. Identification

| | |
|---|---|
| Product name | `bonetwin` |
| Product type | Python package (PyTorch 2.x), `src/` layout |
| Intended use | Opportunistic-CT early (pre-osteoporotic) osteoporosis prognosis |
| Pipeline | record (sensors) → propagate (latent SDE) → threshold (conformal alerts) → cluster (phenotype swarms) |
| Version | 1.0.0 |

## 2. Hazard identification (limitations)

- The dual foundation-model towers (Merlin, CT-FM) are **frozen deterministic
  surrogates** preserving the published 1024-D interface; pretrained weights are
  external and license-gated. Numbers below are reproduced on a synthetic cohort.
- The conformal guarantee covers the **prediction set, not the clinical outcome**:
  a low-risk label can still precede a fracture.
- Pre-osteoporotic scope only: baseline T in (-2.5, -1.0] SD.
- No bundled trained weights (see §13).

## 3. Composition (modules)

| Sub-package | Role | Paper anchor |
|---|---|---|
| `sensors` | dual-tower FM encoding + instrument-response (HU) correction | Sec. III-B |
| `propagation` | latent SDE medium, Euler-Maruyama marching, posterior, picker, ensemble | Sec. III-C, Eq. 2 |
| `misfit` | ELBO objective with KL annealing | Sec. III-C |
| `alerts` | conformity scoring, stratified thresholds, 3-level funnel | Eq. 3, Alg. 1 |
| `swarms` | GMM K=2 phenotype mixture + NNT | Sec. III-D, IV-E |
| `bounds` | Theorem 1-3 numerical verifiers | Appendix I |
| `residuals` | AUC/CI, DeLong, coverage gap, Brier, bootstrap | Sec. IV |
| `network` | endpoint + synthetic-cohort synthesis | Sec. III-A |
| `inversion` | Alg. 1 orchestration, trainer, seed, ckpt, ema | Sec. III-C |
| `bulletin` | T1/T2/T4/T7 evaluation loops | Tables I-III |
| `recorder` | OmegaConf config, schema, telemetry | — |
| `operations` | typer CLIs: train / eval / infer / export | — |

## 4. First-aid (troubleshooting)

- `ModuleNotFoundError: bonetwin` → `pip install -e .` from the repo root.
- CUDA absent → everything falls back to CPU; AMP is auto-disabled off-GPU.
- Degenerate AUC on tiny configs → expected with `_smoke.yaml` (n_test = 32).

## 6. Accidental release (reproducibility)

A single `set_seed` controls Python/NumPy/Torch RNGs; the seed is written into
every checkpoint and restored on resume. Reported numbers are means over 20
seeds with a 2000-sample stratified bootstrap.

## 7. Handling and storage (installation)

```bash
# pip
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]

# conda
conda env create -f environment.yml && conda activate bonetwin && pip install -e .

# docker
docker build -t bonetwin . && docker run --gpus all bonetwin configs/experiment/main.yaml
```

## 8. Exposure controls (compute budget)

| Resource | Value |
|---|---|
| Training | 4× A100 (40 GB), FP16 |
| Inference | single A100 or V100 |
| Latent dim / MC paths | 1024 / 128 |
| Horizon / step | 5 yr / 0.25 yr (20 steps) |
| Reporting | 20 seeds × 2000 bootstrap |

A numeric mini-batch is not stated in the manuscript; `main.yaml` uses the
largest value fitting 40 GB at latent-1024 (see `docs/deviations.md`).

## 9. Physical properties (key configuration)

Defaults live in `configs/experiment/main.yaml`: Adam lr 1e-4, cosine schedule,
≤100 epochs, early stop on validation ELBO, KL annealing; drift 4-layer w2048
FiLM, diffusion 3-layer w1024 softplus, decoder 2×256; alert thresholds
(tau_low, tau_high) = (0.15, 0.50); strata sex × age × vendor (≥500).

## 10. Stability and reactivity

The Euler-Maruyama integrator collapses to a deterministic ODE when diffusion
is zero (verified by a metamorphic test). AUC is invariant to positive affine
transforms of the score.

## 11. Toxicological information (evaluation)

```bash
python -m bonetwin.operations.evaluate configs/experiment/main.yaml
```

| Observable | Command (experiment=) | Expected | Tolerance |
|---|---|---|---|
| T1a primary 5-yr AUC | `main` | 0.859 | [0.841, 0.876] |
| Conformal coverage (nominal 0.95) | `main` | 0.946 | ± 0.01 |
| Conditional-coverage gap | `main` | +0.030 | ≤ 0.044 |
| T2 compositional synergy | `ablation_no_*` | +0.030 | DeLong p = 0.003 |
| T4 internal / external AUC | `supplementary_transfer` | 0.898 / 0.859 | Δ = −3.9 pp |
| T7 phenotype split (slow/fast) | `supplementary_phenotype` | 69.1% / 30.9% | BIC K = 2 |
| NNT fast vs slow (35% RRR) | `supplementary_phenotype` | 4.6 vs 24.6 | ± 0.3 |

Training one experiment:
```bash
python -m bonetwin.operations.train configs/experiment/main.yaml
python -m bonetwin.operations.train configs/experiment/ablation_no_ctfm.yaml
```

## 12. Ecological information (ethics & governance)

Retrospective analysis of de-identified, publicly documented corpora; Tier-3
evidence; no IRB required. Cohorts skew non-Hispanic-White (89-99%); the
manuscript pre-specifies ≥25% non-Hispanic-White enrollment for any prospective
deployment. Coverage holds for the prediction set, not the clinical outcome.

## 13. Disposal (checkpoints & artefacts)

No trained weights are shipped (available upon reasonable request). Generated
checkpoints, ONNX exports, and `outputs/` are git-ignored. Export the decoder:
```bash
python -m bonetwin.operations.export_onnx configs/experiment/main.yaml
```

## 14. Transport (scripts)

`scripts/prepare_data.sh` prints the dataset fetch table; `scripts/launch_train.sh`
wraps `torchrun --nproc_per_node=4`; `scripts/launch_eval.sh` runs evaluation.

## 15. Regulatory information (datasets & licences)

Eight public corpora; every URL was resolved against its canonical source.
MrOS and SOF are access-gated by a Data Use Agreement.

| Corpus | Licence | Source |
|---|---|---|
| VerSe | CC BY-SA 4.0 | https://github.com/anjany/verse |
| CT-RATE | CC BY-NC-SA 4.0 | https://huggingface.co/datasets/ibrahimhamamci/CT-RATE |
| NLST | CC BY 4.0 | https://www.cancerimagingarchive.net/collection/nlst/ |
| MrOS | registration + DUA | https://mrosonline.ucsf.edu/ |
| SOF | registration + DUA | https://sofonline.ucsf.edu/ |
| LUMOS | public | https://keyueshi.github.io/LUMOS/ |
| TotalSegmentator | CC BY 4.0 | https://github.com/wasserth/TotalSegmentator |
| CTSpine1K | CC BY-NC-SA 4.0 | https://github.com/MIRACLE-Center/CTSpine1K |

## 16. Other information (quality control)

```bash
ruff check . && black --check . && isort --check-only .
mypy --strict src/bonetwin
pytest -q
```

Test battery is statistical/property-led: marginal coverage meets 1−α
(Theorem 1), the DKW + union bound matches its closed form and is monotone in
n (Theorem 2), the synergy interaction stays non-negative (Theorem 3), the
integrator is deterministic at zero diffusion, AUC is affine-invariant, and a
two-step ELBO run reduces the loss. Licensed under MIT.
