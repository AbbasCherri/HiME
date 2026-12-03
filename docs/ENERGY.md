# UAV energy and flight-time model (G9)

Code: `hime/energy.py`, called once per round by `hime/engine.py`; every run stores `energy_j` and `minutes`.
Reported next to AUPRC per byte as AUPRC per joule and AUPRC per minute (`scripts/make_paper.py`).

## Propulsion (from the literature)
Rotary-wing power at ground speed V (Zeng, Xu, Zhang, "Energy minimization for wireless communication with
rotary-wing UAV", IEEE Trans. Wireless Commun. 18(4), 2019, eq. 12 and the constants of their Table II):

P(V) = P0 (1 + 3V^2 / U_tip^2) + P_i (sqrt(1 + V^4 / (4 v0^4)) - V^2 / (2 v0^2))^(1/2) + 1/2 d0 rho s A V^3

P0 = 79.8563 W, P_i = 88.6279 W, U_tip = 120 m/s, v0 = 4.03 m/s, d0 = 0.6, rho = 1.225 kg/m^3, s = 0.05, A = 0.503 m^2.
Hover power is P0 + P_i = 168.5 W. The constants are those commonly quoted from that paper; check them against the
full text before paper use (same caveat the repo applies to the Al-Hourani constants).

## Assumed (not measured)
| Quantity | Value | Basis |
|---|---|---|
| Cruise speed | 20 m/s | same speed as `dmax` = 20 m/s x 300 s in `Config` |
| Channel | 1 MHz, noise figure 7 dB, Shannon rate at the cell-edge path loss `L` | typical LTE-class link budget |
| Client / UAV transmit power | 23 dBm / 20 dBm | typical handset and small-cell values |
| UAV receive chain | 0.3 W | assumed |
| UAV-to-ground backhaul | 10 Mbit/s | assumed |
| Computation and aggregation per round | 2 s | assumed |

## Accounting
- Every UAV hovers for the whole campaign; a UAV that relocates at a placement epoch flies `distance / 20 m/s` and
  pays `(P(20) - P(0))` extra for that time. UAVs of the HiME placement move; static-placement arms never do.
- Round duration = 2 s + the busiest UAV's flight, uplink, downlink and backhaul time (the terrestrial direct edge in
  parallel).
- Communication energy = 0.1 W x transmit time + 0.3 W x receive time, from the bytes the engine already counts
  (model broadcasts, client updates, gradient-norm probes, backhaul syncs).
- Minutes = campaign time = sum of round durations. Joules = hover + flight surcharge + communication, summed over
  UAVs. The terrestrial direct edge uses no UAV energy.

The model is an accounting layer on the engine's bytes and placements: it does not change any trained model, so AUPRC
is unaffected. Its constants are assumptions; conclusions that depend on joules or minutes are labeled as such.
