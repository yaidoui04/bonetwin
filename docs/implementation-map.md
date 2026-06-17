# Implementation Map

Every numbered equation, the algorithm box, all three theorems, every reported
table and ablation maps to a module below.

| paper item | location | file | module | notes |
|---|---|---|---|---|
| Primary endpoint E5(x)=1[exists t in (0,5]: T(t)<=-2.5] | Eq.1, Sec III-A | src/bonetwin/network/endpoints.py | network | binary 5-yr pre->osteoporotic transition label |
| FM dual-tower encoding z=phi_FM(x) in R^1024 | Sec III-B, Fig.3 left | src/bonetwin/sensors/seismometers.py | sensors | Merlin primary 1024-D + CT-FM 512->1024 linear adapter; frozen |
| HU harmonisation @120 kVp, 96^3 ROI, 10mm margin | Sec III-B | src/bonetwin/sensors/response.py | sensors | piecewise-linear knot calibration; resample to reference scale |
| Latent SDE dz=mu_theta dt + Sigma_phi dW | Eq.2, Sec III-C | src/bonetwin/propagation/medium.py | propagation | drift 4-layer MLP w2048 FiLM(c); diffusion 3-layer w1024 softplus |
| Euler-Maruyama integrator dt=0.25, 5-yr, N_MC=128 | Sec III-C, Fig.3 centre | src/bonetwin/propagation/marching.py | propagation | hand-rolled; direct backprop through unroll |
| Variational posterior q_phi(z(0)|x) | Sec III-C | src/bonetwin/propagation/origin.py | propagation | amortised Gaussian encoder head |
| Transition decoder T_hat(t)=h_psi(z(t)) | Sec III-C | src/bonetwin/propagation/picker.py | propagation | 2 layers x 256, sigmoid output |
| p_hat(5)=N_MC^-1 sum 1[h_psi(z^(m)(5))<=-2.5] | Sec III-C, Alg.1 L6 | src/bonetwin/propagation/ensemble.py | propagation | MC mean of 5-yr transition probability |
| ELBO = E[log p(T|z) ] - beta_KL KL(q||p) | Sec III-C, Fig.3 | src/bonetwin/misfit/objective.py | misfit | KL annealing schedule for beta_KL |
| Conformity score s=|logit p_hat(5) - logit y*| | Sec III-C | src/bonetwin/alerts/scoring.py | alerts | label-smoothed y*; optional epsilon |
| Stratified split-CP quantile q_hat_alpha^(g) | Eq.3, Sec III-C, Alg.1 L3 | src/bonetwin/alerts/thresholds.py | alerts | strata g in sex x age x vendor, |D_cal(g)|>=500 |
| Prediction interval C_alpha(x) | Eq.3 | src/bonetwin/alerts/thresholds.py | alerts | sigma(logit p_hat -+ q_hat) band |
| 3-bucket alerts rule (tau_low, tau_high)=(0.15,0.50) | Sec III-C, Alg.1 L7-8 | src/bonetwin/alerts/levels.py | alerts | low / uncertain / high referral decision |
| Algorithm 1 encode-train-calibrate-triage | Alg.1, p.6 | src/bonetwin/inversion/pipeline.py | inversion | end-to-end orchestration of all 9 steps |
| Bimodal phenotype GMM K=2, BIC-selected | Sec III-D, Sec IV-E, Fig.1 G-I | src/bonetwin/swarms/mixture.py | swarms | slow 69.1% / fast 30.9% on delta T_hat |
| NNT = 1/(transition_gap x RRR) | Sec III-D, Sec IV-E | src/bonetwin/swarms/benefit.py | swarms | 4.6 (fast) vs 24.6 (slow) at RRR sweep |
| Theorem 1 trajectory-level marginal CP validity | Appendix I | src/bonetwin/bounds/marginal.py | bounds | Vovk-Gammerman split-CP coverage check |
| Theorem 2 stratified conditional-coverage gap | Appendix I | src/bonetwin/bounds/conditional.py | bounds | DKW + union bound; K=4, delta=0.05, n_min=483 |
| Theorem 3 compositional synergy lower bound I_123>=0 | Appendix I | src/bonetwin/bounds/synergy.py | bounds | monotone sufficient-stats composition |
| AUC + 95% CI | Sec IV, Tables I-III | src/bonetwin/residuals/discrimination.py | residuals | bootstrap CI |
| DeLong paired test | Sec IV-A, IV-B | src/bonetwin/residuals/delong.py | residuals | paired AUC difference p-value |
| Conditional coverage gap | Sec IV-F | src/bonetwin/residuals/coverage.py | residuals | per-stratum empirical coverage gap |
| Brier score | Sec III-D, Sec IV-E | src/bonetwin/residuals/calibration.py | residuals | MI 0.187 vs baseline 0.471 |
| Stratified bootstrap (20 seeds x 2000) | Sec IV-A | src/bonetwin/residuals/resample.py | residuals | seed-archived resampling |
| T1 main comparison (16 baselines, 3 endpoints) | Table I, Sec IV-B | src/bonetwin/bulletin/t1_main.py | bulletin | T1a AUC 0.859 [0.841,0.876] |
| T2 component ablation + synergy (P-34) | Table II, Sec IV-C | src/bonetwin/bulletin/t2_ablation.py | bulletin | synergy +0.030, p=0.003 |
| T4 cross-dataset generalisation | Table III, Sec IV-D | src/bonetwin/bulletin/t4_transfer.py | bulletin | internal 0.898 / external 0.859, delta -3.9pp |
| T7 trajectory phenotype characterisation (C4) | Sec IV-E | src/bonetwin/bulletin/t7_phenotype.py | bulletin | I_123=+0.030, p=0.003 |
| Cohort generator (Tables I-III statistics) | Sec III-A/D, Sec IV | src/bonetwin/network/synthesis.py | network | slow/fast trajectories, subgroup stratifier |
| set_seed / checkpoint / EMA / DDP-ready | R4, Sec IV-A | src/bonetwin/inversion/{seed,checkpoint,ema}.py | inversion | atomic ckpt, seed in ckpt |
| OmegaConf config load + logging + device | R4 | src/bonetwin/recorder/*.py | recorder | structured config, CLI override |
| CLI train/eval/infer/export_onnx | R4 | src/bonetwin/operations/*.py | operations | typer apps |
