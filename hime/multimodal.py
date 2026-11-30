"""Multimodal baselines B10-B12 on the same frozen features as HiME-2.

B10 FedMultimodal (Feng et al., KDD 2023), Section 3.4: concatenation-based late fusion of the modality
    representations, one downstream classifier, FedAvg. Here: one linear expert "J" on [1, E_S block,
    E_I block] (the spline block keeps its monotone constraints), trained by the engine with uniform
    sampling. No stacker: the joint logit is scored directly.
B11 PmcmFL (Bao et al., ICML 2024), Algorithm 1 and Eqs (1)-(3): class prototypes of each modality's
    representation, aggregated over clients; a missing modality is filled with the prototype of the row's
    class during training and with the label-free global prototype at inference. With frozen encoders the
    prototype-contrastive term (Eq. 8) has no trainable representation to act on, so on rows with both
    modalities B11 equals B10.
B12 FedLoGe (Xiao et al., ICLR 2024), Algorithm 1 Stage 2: after FedAvg, every class classifier vector is
    rescaled to unit norm to undo the long-tailed norm imbalance. For two classes with the binary logit
    theta written as psi_1 = theta / 2, psi_0 = -theta / 2 both norms are equal, so realignment rescales
    the logit by a positive constant, which leaves AUPRC unchanged.
"""
import numpy as np

from .experts import LinearExpert


def prototypes(Z, y, rows):
    """Federated class prototypes: per-client class sums and counts, added at the server."""
    s = {c: sum(Z[r][y[r] == c].sum(0) for r in rows) for c in (0, 1)}
    n = {c: sum(int((y[r] == c).sum()) for r in rows) for c in (0, 1)}
    P = {c: s[c] / max(n[c], 1) for c in (0, 1)}
    P["all"] = (s[0] + s[1]) / max(n[0] + n[1], 1)
    return P


def joint_problem(pb, missing_I=None):
    """B10 (and B11 when `missing_I` marks rows whose image modality is absent)."""
    XS, XI, y = pb["X"]["S"], pb["X"]["I"], pb["y"]
    BI = XI[:, 1:].copy()
    if missing_I is not None and missing_I.any():               # B11 prototype mask
        train = np.concatenate(pb["client_rows"])
        ok = np.zeros(len(y), bool); ok[train] = True; ok &= ~missing_I
        P = prototypes(BI, y, [r[ok[r]] for r in pb["client_rows"]])
        lab = np.zeros(len(y), bool); lab[train] = True
        for c in (0, 1):
            m = missing_I & lab & (y == c)
            BI[m] = P[c]
        BI[missing_I & ~lab] = P["all"]
    X = np.c_[XS, BI]
    eS = pb["experts"]["S"]
    nonneg = np.concatenate([eS.nonneg, np.zeros(BI.shape[1], bool)])
    out = dict(pb)
    out["experts"] = {"J": LinearExpert(X.shape[1], eS.lp, eS.lam, nonneg)}
    out["X"] = {"J": X}
    return out


def fedloge_realign(theta):
    """Stage 2 for a binary linear head: psi_c / ||psi_c||. Returns the realigned binary logit weights."""
    psi1, psi0 = theta / 2, -theta / 2
    return psi1 / max(np.linalg.norm(psi1), 1e-300) - psi0 / max(np.linalg.norm(psi0), 1e-300)
