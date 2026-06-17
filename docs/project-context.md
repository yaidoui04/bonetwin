# Project Context

    project_name       : bonetwin                                       [HIGH]
    domain             : opportunistic 3D-CT osteoporosis prognosis /
                         patient-specific bone digital twin             [HIGH]
    framework          : PyTorch 2.x + plain torch.nn                   [HIGH]
    venue              : IEEE J. Biomedical and Health Informatics
                         (Special Issue on Digital Twins)               [HIGH]
    primary_datasets   : 8 public corpora (see §6)                      [HIGH]
    compute_target     : 4x A100 40GB train / A100|V100 infer, FP16     [HIGH/partial]
    hparams_reference  : Sec III-C + Alg.1 + Sec IV-A (prose-scattered) [MED]
    supp_path          : none (Appendix I theorems inline, p.10-11)
    extra_signals      : Algorithm 1; Theorems 1-3; GMM K=2 phenotype
                         standalone finding; frozen FM encoders surrogate

    NEEDS_USER_DECISION: 0
    Ready to proceed to Turn 1? approved.

## 1. project_name
`bonetwin` — derived from title head "BoneTwin" (Title, p.1). [HIGH]

## 2. supp_path
`none`. No external supplement file accompanies the manuscript; the three
formal properties are stated and sketch-proved in Appendix I (p.10-11).
Figures 1-4 are inline. [HIGH]

## 3. domain
Opportunistic 3D-CT screening for early (pre-osteoporotic) osteoporosis
prognosis through a patient-specific bone digital twin. The state is a
foundation-model embedding; the dynamics are a latent SDE forecasting the
5-year DXA T-score trajectory; the decision layer is split-conformal triage.
(Abstract; Sec I; Sec III). [HIGH]

## 4. framework
PyTorch 2.x with plain `torch.nn`. Sec III-C states the latent-SDE ELBO is
optimised with "all backprop through the Euler-Maruyama unroll" — a hand-rolled
Euler-Maruyama integrator with direct autograd, not an external SDE-solver
adjoint. Adam, FP16, cosine schedule are named. No JAX/TF fingerprints.
[HIGH]

## 5. venue
IEEE Journal of Biomedical and Health Informatics, Special Issue on
Digital Twins for Precision Medicine and Patient-Centered Healthcare
(running header "IEEE JOURNAL OF BIOMEDICAL AND HEALTH INFORMATICS";
manuscript footnote p.1; the work targets the "IEEE JBHI sub-topic, ...
Digital Twins Supporting Early Disease Detection and Prognosis"). [HIGH]

## 6. primary_datasets
Eight public corpora form the panel (Sec II, Sec III-D, Sec IV-A; refs [12]-[17],
[48], CT-Spine1K). Every access URL below was resolved against its canonical
source and confirmed reachable; none discarded.

| name | role | license | access URL |
|---|---|---|---|
| VerSe | train (vertebra labelling/seg) | CC BY-SA 4.0 | https://github.com/anjany/verse |
| CT-RATE | cross-domain retrieval anchor | CC BY-NC-SA 4.0 | https://huggingface.co/datasets/ibrahimhamamci/CT-RATE |
| NLST | train + NLST-Medicare DXA link | CC BY 4.0 (TCIA) | https://www.cancerimagingarchive.net/collection/nlst/ |
| MrOS | calibration + external T-score labels | registration + DUA | https://mrosonline.ucsf.edu/ |
| SOF | calibration + external T-score labels | registration + DUA | https://sofonline.ucsf.edu/ |
| LUMOS | cross-domain BMD regression anchor | public (ACM MM 2025) | https://keyueshi.github.io/LUMOS/ |
| TotalSegmentator | vertebra localisation (104-struct) | CC BY 4.0 (Zenodo 6802614) | https://github.com/wasserth/TotalSegmentator |
| CTSpine1K | spine CT corpus | CC BY-NC-SA 4.0 | https://github.com/MIRACLE-Center/CTSpine1K |

MrOS and SOF are de-identified but access-gated by a Data Use Agreement;
the longitudinal 5-yr T-score follow-up labels for MrOS+SOF and the
NLST-Medicare-DXA linkage are derived under those agreements (Sec IV-A).

## 7. compute_target
- Training: 4x A100 (40GB), FP16 throughout (Sec III-C, Sec IV-A).
- Inference: single A100 or V100 (Sec IV-A).
- Optimiser: Adam, lr 1e-4, cosine schedule, <=100 epochs, early stopping on
  validation ELBO, KL annealing beta_KL (Sec III-C, Fig.3).
- Latent dim 1024; N_MC=128 Monte-Carlo SDE paths; Euler-Maruyama dt=0.25 yr
  over a 5-year horizon (20 steps); decoder h_psi two layers x 256.
- Reporting: 20 seeds x 2000-sample stratified bootstrap; DeLong paired tests.
- `COMPUTE_PARTIALLY_REPORTED`: a numeric mini-batch size is not stated
  ("RGD batch size" named without a value). The released `main.yaml` records
  the named optimiser/precision/seed/path counts exactly; mini-batch is set to
  the largest value fitting 40GB at latent-1024 and flagged in deviations.

## 8. hparams_reference
No single hyper-parameter table. Values are scattered across Sec III-C (drift
4-layer MLP w2048 FiLM; diffusion 3-layer w1024 softplus; decoder 2x256;
N_MC=128; dt=0.25; Adam 1e-4; cosine; FP16; <=100 ep; early stop; KL anneal),
Algorithm 1 (encode-train-calibrate-triage; calibration strata >=500;
alpha in {.01,.05,.10}; thresholds tau_low=0.15, tau_high=0.50), and
Sec IV-A (20 seeds; 2000 bootstrap; 4x A100). Triage thresholds calibrated to
FRAX 20% MOF / 3% hip intervention levels. [MED]

## 9. extra_signals
- Algorithm box: Algorithm 1 (1 box, 9 steps), p.6.
- Theorems: 3 (Appendix I) — trajectory-level marginal CP validity;
  stratified conditional-coverage gap (DKW + union bound, K=4, delta=0.05,
  n_min=483 => <=4.4pp); compositional synergy lower bound (I_123>=0,
  empirical +0.030, p=0.003).
- GMM K=2 trajectory phenotype (slow 69.1% / fast 30.9%) is presented as a
  standalone clinical observation citable independently of the triage pipeline.
- Foundation models Merlin (primary, 1024-D) and CT-FM (Harvard AIM, 512->1024
  linear adapter) are external, frozen, and not distributable; the release
  ships deterministic frozen surrogate encoders plus a synthetic cohort whose
  marginal statistics match Tables I-III. Logged in `docs/deviations.md`.
- No proprietary tokenizer of our own; no released checkpoints (state
  "available upon reasonable request").
- Ethics: retrospective, de-identified, Tier-3 evidence; no IRB required
  (Sec IV-A, Acknowledgments). Ethnicity coverage gap pre-specified as a
  prospective-enrollment constraint (>=25% non-Hispanic-White; Sec V-L4).
