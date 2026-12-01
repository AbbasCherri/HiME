# Baselines B1–B12: what each one reproduces, and the evidence

Every check below lives in `tests/test_p8_baselines.py` (and `tests/test_p10_arms.py`). All of them passed on WSL on 30 Nov 2026 at `freeze-v1` (runner log `runs/test_logs/20261130-130403`) and again on 1 Dec 2026 at `freeze-v1.1`, with the zero-data regression test (`runs/test_logs/20261201-132508`).

| Arm | Paper (docs/papers) | Reproduced result or defining property | WSL evidence |
|---|---|---|---|
| B1 DELTA | B1_delta.pdf, App. B.1 toy example; Alg. 1, eq. (16) | The toy gradients (2,2), (4,1), (6,−3) make DELTA pick clients 1 and 3, as in the paper. The estimator 1/(s p_i) is unbiased (Monte Carlo). The eq. (16) update keeps the mass of unsampled clients. | "DELTA toy example: scores [1.141 0.404 1.455] -> picks clients 1 and 3 as in the paper" |
| B2 K-Vib | B2_kvib.pdf, Example 3.2; Lemma 2.1; Alg. 2 | Example 3.2: optimal independent-sampling probabilities p* = [0.25, 0.75, 1] for weights [1, 3, 6], K = 2. Independent-sampling variance 6.0 ≤ random-sampling variance 25.0 (Lemma 2.1). The estimator is unbiased. E\|S\| = s. Every probability is at least θs/n. | "K-Vib example 3.2: p* [0.25 0.75 1.] (paper [0.25, 0.75, 1]); ISP variance 6.000 <= RSP 25.000" |
| B3 FedAU | B3_fedau.pdf, Sec. 3, Alg. 2 | The average participation interval with cutoff K = 50 estimates 1/p_n. A periodic client gets exactly its period. | "FedAU interval weights: [2. 4.98 9.96] target (cutoff mean, about 1/p): [2. 5. 9.95]" |
| B4 Fed-CBS | B4_fedcbs.pdf, Sec. 3.3, Table 3 | Selected client sets are more class-balanced than uniform ones (lower QCID), the paper's headline effect. | "Fed-CBS mean QCID 0.2548 vs uniform 0.3723" |
| B5 HiCS-FL | B5_hicsfl.pdf, Thm 3.3, Sec. 3.4 | The entropy estimate from output-bias updates ranks label-balanced clients above imbalanced ones. With γ_t > 0 the sampler favours the balanced cluster. | "HiCS-FL entropy balanced 0.679 vs imbalanced 0.106; balanced share of picks 0.92" |
| B6 Sun et al. | B6_corr_debias.pdf, Alg. 1 | Participation frequency × step scale ν_i equals B/N for every client, even under skewed participation. This is the debiasing mechanism. | "CorrDebias: selection frequency ranges 0.058-0.353, effective weight 0.200 = B/N" |
| B7 MTGC | B7_mtgc.pdf, Alg. 1, Sec. 3 | With full participation and many local steps, the client-to-group correction removes local drift, so the run ends closer to the global optimum. | "MTGC distance to central optimum with/without client correction: 1.5473 / 1.8699" |
| B8 Zhagypar et al. | B8_uav_unbiased_hfl.pdf, eqs. (14)–(15) | Dividing each received update by its success probability makes the UAV aggregate unbiased. | "B8 success-probability weighting: mean -5.854 vs total -5.872 (se 0.032)" |
| B9 Khelf et al. | B9_khelf.pdf, Sec. IV, Table I | K-means placement at a fixed 100 m altitude (Table I). The user ranking reduces to most data first when delays are equal. The fixed altitude never beats the best altitude. | "B9 radius at 100 m 1848 m vs best altitude 150 m: 2055 m" |
| B10 FedMultimodal | B10_fedmultimodal.pdf, Sec. 3.4 | Concatenation-based late fusion trained with FedAvg: the joint design keeps every modality block and the monotone constraints, and learns (AUPRC well above prevalence). | "engine with B10 joint model: AUPRC 0.264 prevalence 0.031" |
| B11 PmcmFL | B11_pmcmfl.pdf, Alg. 1, Eqs. (1)–(3) | Federated class prototypes equal the pooled class means. A missing modality is filled with its class prototype in training and the global prototype at inference. | p8 test assertions; "engine with B11 joint model: AUPRC 0.159 prevalence 0.031" |
| B12 FedLoGe | B12_fedloge.pdf, Alg. 1 Stage 2 | Realignment rescales each class classifier vector to unit norm. For a binary head this leaves the ranking, and so AUPRC, unchanged. | p8 test assertion (identical AUPRC before and after) |

## How each baseline runs inside the study
- **Setting:** every baseline runs in the same UAV hierarchy as HiME-2, with static k-means UAVs.
- **Availability correction:** off, except B3 (FedAU's interval weights) and B8 (known success probability).
- **Group-to-global correction:** off, except B7 (MTGC is that correction).
- **Paper hyperparameters:**
  - B4: β_m = m, λ = 10;
  - B5: T = 0.0025, λ = 10, γ_0 = 4;
  - B3: K = 50;
  - B2: θ and γ as in Section 6.
- **Adaptations:** the module docstrings record each one: `hime/baselines.py`, `hime/multimodal.py` and `hime/arms.py`.
