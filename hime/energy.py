"""UAV energy and flight-time model (G9; parameters and sources in docs/ENERGY.md).

Per round every UAV hovers (or cruises while it relocates at a placement epoch) and its radio transmits and
receives the bytes the engine counts. Rotary-wing propulsion power follows Zeng, Xu and Zhang, IEEE Trans. Wireless
Commun. 18(4), 2019 (eq. 12, constants of their Table II). Radio powers, bandwidth, the backhaul rate and the
per-round computation time are assumed typical values (docs/ENERGY.md), not measurements.
"""
import math

import numpy as np

# Propulsion (Zeng et al. 2019): blade profile P0, induced Pi, tip speed, mean rotor induced velocity, fuselage
# drag ratio, air density, rotor solidity, rotor disc area.
P0, PI, UTIP, V0, D0, RHO, SOL, AREA = 79.8563, 88.6279, 120.0, 4.03, 0.6, 1.225, 0.05, 0.503
V_CRUISE = 20.0                      # m/s, same speed as dmax = 20 m/s x 300 s in hime.engine.Config
# Radio (assumed): 1 MHz channel, noise figure 7 dB, client 23 dBm, UAV 20 dBm, UAV receive chain 0.3 W,
# UAV-to-ground backhaul 10 Mbit/s, 2 s of local computation and aggregation per round.
BW_HZ, NF_DB = 1e6, 7.0
PTX_CLIENT_DBM, PTX_UAV_W, PRX_UAV_W = 23.0, 0.1, 0.3
R_BH, T_COMP = 10e6, 2.0


def propulsion_power(v):
    """Rotary-wing propulsion power in watts at ground speed v (m/s); v = 0 is hover (about 168.5 W)."""
    v = np.asarray(v, float)
    blade = P0 * (1 + 3 * v ** 2 / UTIP ** 2)
    induced = PI * np.sqrt(np.sqrt(1 + v ** 4 / (4 * V0 ** 4)) - v ** 2 / (2 * V0 ** 2))
    parasite = 0.5 * D0 * RHO * SOL * AREA * v ** 3
    return blade + induced + parasite


HOVER_W = float(propulsion_power(0.0))


def rate(ptx_dbm, L):
    """Shannon rate in bit/s at path loss L dB (the cell edge: the worst link the placement admits)."""
    snr_db = ptx_dbm - L - (-174 + 10 * math.log10(BW_HZ) + NF_DB)
    return BW_HZ * math.log2(1 + 10 ** (snr_db / 10))


class Meter:
    """Accumulates UAV energy (J) and campaign time (s) round by round."""

    def __init__(self, K, L=123.0, v=V_CRUISE):
        self.K, self.v = K, v
        self.r_up = rate(PTX_CLIENT_DBM, L)
        self.r_dn = rate(10 * math.log10(PTX_UAV_W * 1e3), L)
        self.fly_w = float(propulsion_power(v))
        self.t = self.hover_j = self.fly_j = self.comm_j = 0.0

    def round(self, fly, up, down, bh):
        """fly: metres each UAV relocates this round (None: none); up, down: bytes per edge, index 0 the direct
        terrestrial edge (no UAV); bh: backhaul bytes per UAV. Returns the round duration in seconds."""
        up, down, bh = (np.asarray(x, float) for x in (up, down, bh))
        t_fly = np.zeros(self.K) if fly is None else np.asarray(fly, float) / self.v
        t_up, t_dn, t_bh = 8 * up / self.r_up, 8 * down / self.r_dn, 8 * bh / R_BH
        t_uav = t_fly + t_up[1:] + t_dn[1:] + t_bh
        dur = T_COMP + max(float(t_uav.max()) if self.K else 0.0, float(t_up[0] + t_dn[0]))
        self.t += dur
        self.hover_j += HOVER_W * dur * self.K
        self.fly_j += (self.fly_w - HOVER_W) * float(t_fly.sum())
        self.comm_j += float(PTX_UAV_W * (t_dn[1:].sum() + t_bh.sum()) + PRX_UAV_W * t_up[1:].sum())
        return dur

    def totals(self):
        e = self.hover_j + self.fly_j + self.comm_j
        return dict(total_j=e, hover_j=self.hover_j, fly_j=self.fly_j, comm_j=self.comm_j, minutes=self.t / 60.0)
