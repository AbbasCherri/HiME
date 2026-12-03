# Eleven open assumptions (G7), settled 3 Dec 2026

Numbering follows the AMBIGUITY_LOG in `docs/STATUS.md`. Status: **Proven** (a short argument or an exact test),
**Replaced** (by a weaker statement that is proven), **Conjecture** (kept as stated, labeled, with the evidence we have).
Design v1 is still not in hand, so statements about its propositions are settled against what the code and tests
establish, not against the original text.

| # | Assumption | Status | Settlement |
|---|---|---|---|
| 1 | `schedule.kappas` is Prop 7 | Replaced | Proven: for the surrogate problem min sum_m d_m kappa_m^p s.t. sum_m 2 K P_m / kappa_m <= B (p >= 1, convex in kappa_m > 0), the Lagrangian solution is the unique continuous minimiser, and rounding up keeps the load feasible. That the surrogate tracks the true convergence bound is a **Conjecture** (the drift weights are set to one). |
| 2 | Clients attach to the nearest covering UAV; capacity only through s_j <= C_j | Replaced | Proven: at a fixed altitude the Al-Hourani path loss increases with ground distance (free-space loss grows and the LoS probability falls toward the larger NLoS offset), so the nearest covering UAV has the least path loss of those covering the client. Optimality of the whole assignment under capacity is a **Conjecture**. |
| 3 | Al-Hourani constants as commonly quoted | Conjecture | An external parameter set, not derivable. Covered empirically by the path-loss axes (117 and 126 dB) and the urban-channel axis of the v3 robustness grid. Check against the full text before paper use. |
| 4 | Prop 10 (kappa = 1 equals flat FL with correction) only when the edge projection is inactive | Replaced | Proven for the unconstrained case (the average of edge models equals the flat step); with the beta >= 0 projection the average of projected models differs because projection is nonlinear. The scope statement is the replacement. |
| 5 | Byte model (fp32 payloads, 4-byte probes, one broadcast per active edge, backhaul up + down + correction) | Proven | A definition, not a claim; exactness against the engine is tested (`P6_backhaul_bytes_exact`, `test_p14_v3`). Equality with design v1 Prop 6 is not asserted. |
| 6 | Importance for placement is the last probed a_i | Conjecture | A staleness rule: recency is assumed adequate. v3 diagnostics show no placement gain from refreshing it with labels (`hime3_lap` gain +0.002 +- 0.007 at default). |
| 7 | E_S spline columns standardised by exact federated statistics | Proven | Positive rescaling of the I-spline columns maps {beta >= 0} onto itself, so monotonicity is unchanged; the standardisation equals the pooled one (`P3_fed_standardisation_equals_pooled`). |
| 8 | MMI_shape is undefined in the release | Proven | A data fact: the column is not used; the six-feature expert is the specification. |
| 9 | Imagery audit compares against every dated 2024 layer | Conjecture | A heuristic flag, validated by the audit check and by the flagged-chip AUPRC gap (0.22-0.23 against 0.35-0.36), not by a theorem. |
| 10 | Initial UAV positions are k-means centroids | Replaced | Proven: `place` also starts local search from the static (initial) positions and returns the best of its starts, so the placement objective never falls below the initial positions' value, whatever they are. |
| 11 | The oracle's seismic features are Gaussian, not ShakeMap values | Conjecture | A simulation assumption; external validity is what the real-data checks (`scripts/theory_real.py`, 24 of 24 applicable pass) address. |

## Step-size stability threshold (derived; tested in `scripts/theory_real.py --stability`)
Local projected GD on a client objective with smoothness L_i is stable for lr < 2 / L_i. The largest local step of a
run is eta_l0 (the schedule decays it), so a run is predicted to diverge when eta_l0 > eta* = 2 / max_i lambda_max(H_i(0)),
the largest client Hessian eigenvalue at theta = 0 over both experts. The check compares this prediction with the
observed distance to the central optimum (diverged when the final distance is not below the first evaluation) for
eta_l0 in {0.5, 0.25, 0.1} on development worlds. The result, matching or not, is recorded in `docs/STATUS.md`.
