"""Second-order Thevenin (2RC) equivalent-circuit model of a Li-ion cell.

    terminal voltage  V = OCV(SOC) - I*R0 - V1 - V2          (I > 0 = discharge)
    dSOC/dt  = -I / (3600 * Q)                               (Q in Ah)
    dV1/dt   = -V1 / (R1 C1) + I / C1
    dV2/dt   = -V2 / (R2 C2) + I / C2

R0 (ohmic), R1C1 (fast charge-transfer, ~seconds) and R2C2 (slow diffusion, ~minutes)
depend on SOC and temperature. The OCV curve is a typical NMC 18650 cell (3.0 Ah).
Parameters are representative of published 18650 characterisations, not one specific cell.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# OCV–SOC table for an NMC cell (SOC 0…1 → volts)
SOC_POINTS = np.array([0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00])
OCV_POINTS = np.array([3.00, 3.30, 3.45, 3.56, 3.62, 3.67, 3.72, 3.79, 3.88, 3.97, 4.06, 4.11, 4.18])


def ocv(soc: np.ndarray | float) -> np.ndarray | float:
    return np.interp(np.clip(soc, 0, 1), SOC_POINTS, OCV_POINTS)


def docv_dsoc(soc: float, h: float = 1e-3) -> float:
    return float((ocv(soc + h) - ocv(soc - h)) / (2 * h))


@dataclass(frozen=True)
class CellParams:
    capacity_ah: float = 3.0
    r0: float = 0.030       # ohm at 25 °C, mid SOC
    r1: float = 0.015
    c1: float = 1500.0      # F  → tau1 ≈ 22 s
    r2: float = 0.020
    c2: float = 20000.0     # F  → tau2 ≈ 400 s
    temp_c: float = 25.0

    def at(self, soc: float) -> tuple[float, float, float, float, float]:
        """Resistances grow at low SOC and at low temperature (Arrhenius-like factor)."""
        soc_f = 1.0 + 0.8 * max(0.0, 0.2 - soc) / 0.2          # up to +80 % below 20 % SOC
        temp_f = float(np.exp(0.035 * (25.0 - self.temp_c)))   # ≈ +70 % at 10 °C
        f = soc_f * temp_f
        return self.r0 * f, self.r1 * f, self.c1, self.r2 * f, self.c2

    def aged(self, capacity_fraction: float = 0.85, resistance_factor: float = 1.3) -> "CellParams":
        return replace(self, capacity_ah=self.capacity_ah * capacity_fraction,
                       r0=self.r0 * resistance_factor, r1=self.r1 * resistance_factor,
                       r2=self.r2 * resistance_factor)


def simulate(current: np.ndarray, dt: float, params: CellParams, soc0: float = 1.0) -> dict[str, np.ndarray]:
    """Exact discretisation of the RC branches for a piecewise-constant current."""
    n = len(current)
    soc = np.empty(n)
    v = np.empty(n)
    v1 = v2 = 0.0
    s = soc0
    for k in range(n):
        i = current[k]
        r0, r1, c1, r2, c2 = params.at(s)
        a1, a2 = np.exp(-dt / (r1 * c1)), np.exp(-dt / (r2 * c2))
        v1 = a1 * v1 + r1 * (1 - a1) * i
        v2 = a2 * v2 + r2 * (1 - a2) * i
        s = s - i * dt / (3600.0 * params.capacity_ah)
        soc[k] = s
        v[k] = ocv(s) - i * r0 - v1 - v2
    return {"soc": soc, "voltage": v}
