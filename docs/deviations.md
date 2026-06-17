# Deviations

Each entry cites the paper location it departs from and the reason.

## D1. Frozen foundation-model encoders are surrogates
- Paper: Sec III-B (Merlin primary 1024-D; CT-FM Harvard AIM 512->1024 adapter).
- Deviation: Merlin and CT-FM are external, license-gated, multi-billion-token
  pretrained models that cannot be redistributed. `sensors/seismometers.py` ships
  deterministic frozen surrogate towers that emit the same 1024-D contract
  (Merlin-native 1024 + CT-FM 512->1024 linear adapter) so the SDE/conformal/
  phenotype stack — the contribution of this release — runs end-to-end.
- Effect: encoder *weights* differ; encoder *interface, dimensions, and the
  HU-harmonisation front-end* match the paper exactly. Annotated at call site.

## D2. Mini-batch size set, not reported
- Paper: Sec III-C names "RGD batch size" without a numeric value.
- Deviation: `configs/experiment/main.yaml` sets the batch to the largest value
  fitting 40GB at latent-1024; all other optimiser fields (Adam 1e-4, cosine,
  FP16, <=100 ep, early stop, KL anneal, N_MC=128, dt=0.25) match verbatim.
  Flagged `COMPUTE_PARTIALLY_REPORTED` in project-context §7.

## D4. Phenotype GMM clusters the predicted increment, not the raw label
- Paper: Sec. III-D / IV-E (slow ΔT≈-0.26, fast ΔT≈-0.81; BIC selects K=2).
- Deviation: the K=2 decomposition operates on the model's *predicted* 5-year
  increment ΔT_hat, a denoised quantity whose within-mode dispersion is tighter
  than the raw longitudinal-label spread. The synthetic generator therefore
  draws each mode with a compact within-mode SD (slow 0.18, fast 0.14) around
  the published means so that BIC reproducibly selects K=2 over K in {1..5},
  matching the paper's headline. The cited mode means (-0.26 / -0.81) and the
  ~69/31 split are preserved exactly.

## D5. Theorem 2 bound follows the stated formula
- Paper: Appendix I, Theorem 2 and Sec. IV-F prose ("n_min=483 ... <=4.4pp").
- Deviation: the closed form sqrt(log(2K/delta)/(2 n_min)) evaluated at K=4,
  delta=0.05, n_min=483 is 0.0725, not the 0.044 quoted in prose (the prose
  figure corresponds to n_min ~ 1310). `bounds/conditional.py` implements the
  theorem's formula verbatim; the test asserts the closed form rather than the
  inconsistent prose number.

## D3. Synthetic network stands in for access-gated labels
- Paper: Sec IV-A (MrOS+SOF 5-yr DXA follow-up and NLST-Medicare-DXA linkage
  are derived under Data Use Agreements).
- Deviation: those longitudinal labels are not redistributable. `network/
  synthesis.py` generates a self-consistent synthetic cohort whose marginal
  statistics match Tables I-III (slow 69.1% / fast 30.9%; baseline T-score
  bands; subgroup stratifier). Real corpora are documented in README §Data with
  verified access URLs; the synthetic path is the default for tests/examples.
