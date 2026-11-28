"""Current profiles (1 Hz) and sensor noise.

* ``constant``  – constant-current discharge
* ``pulse``     – HPPC-style discharge pulses with rests, the classic identification test
* ``urban`` / ``highway`` – stochastic drive cycles: a random speed trace (stop-and-go or
  cruising) is turned into battery power with a simple vehicle model (rolling resistance,
  aerodynamic drag, acceleration, regenerative braking), then into cell current.

Sensors are imperfect: the current sensor has Gaussian noise **and a small offset**
(which makes Coulomb counting drift), the voltage sensor has Gaussian noise.
"""
from __future__ import annotations

import numpy as np


def constant(c_rate: float, capacity_ah: float, seconds: int) -> np.ndarray:
    return np.full(seconds, c_rate * capacity_ah)


def pulse(capacity_ah: float, pulses: int = 18, pulse_s: int = 360, rest_s: int = 600, c_rate: float = 1.0) -> np.ndarray:
    block = np.r_[np.full(pulse_s, c_rate * capacity_ah), np.zeros(rest_s)]
    return np.tile(block, pulses)


def _speed_trace(seconds: int, rng: np.random.Generator, kind: str) -> np.ndarray:
    v = np.zeros(seconds)
    t = 0
    while t < seconds:
        if kind == "urban":
            target = rng.uniform(15, 55) / 3.6       # m/s
            cruise = int(rng.uniform(10, 60))
            stop = int(rng.uniform(5, 40))
            acc = rng.uniform(0.8, 1.8)
        else:
            target = rng.uniform(80, 125) / 3.6
            cruise = int(rng.uniform(120, 400))
            stop = 0
            acc = rng.uniform(0.3, 0.8)
        cur = v[t - 1] if t else 0.0
        while cur < target and t < seconds:          # accelerate
            cur = min(target, cur + acc)
            v[t] = cur
            t += 1
        for _ in range(cruise):                       # cruise with small fluctuations
            if t >= seconds:
                break
            cur = max(0.0, cur + rng.normal(0, 0.15))
            v[t] = cur
            t += 1
        if stop:
            while cur > 0 and t < seconds:            # brake
                cur = max(0.0, cur - rng.uniform(1.0, 2.5))
                v[t] = cur
                t += 1
            t += stop                                  # standstill (zeros)
    return v[:seconds]


def drive_cycle(kind: str, seconds: int, capacity_ah: float, seed: int = 0,
                cells_series: int = 96, cells_parallel: int = 30) -> np.ndarray:
    """Cell current (A) for a small EV pack of 96s30p 18650 cells."""
    rng = np.random.default_rng(seed)
    v = _speed_trace(seconds, rng, kind)
    a = np.gradient(v)
    mass, crr, cda, rho, eff = 1600.0, 0.010, 0.62, 1.2, 0.9
    force = mass * a + mass * 9.81 * crr * (v > 0.1) + 0.5 * rho * cda * v ** 2
    power = force * v                                       # W at the wheels
    power = np.where(power > 0, power / eff, power * eff * 0.6)   # regen recovers ~54 %
    power += 300.0                                         # auxiliaries
    pack_v = 3.7 * cells_series
    cell_i = power / pack_v / cells_parallel
    return np.clip(cell_i, -1.0 * capacity_ah, 3.0 * capacity_ah)


def add_sensor_noise(current: np.ndarray, voltage: np.ndarray, rng: np.random.Generator,
                     i_sigma: float = 0.02, i_offset: float = 0.015, v_sigma: float = 0.005):
    return (current + i_offset + rng.normal(0, i_sigma, len(current)),
            voltage + rng.normal(0, v_sigma, len(voltage)))


def repeat_until_empty(profile: np.ndarray, capacity_ah: float, soc0: float, soc_min: float = 0.05) -> np.ndarray:
    """Repeat a cycle until the charge it removes takes SOC from soc0 down to soc_min."""
    per_cycle_ah = profile.sum() / 3600.0
    needed = (soc0 - soc_min) * capacity_ah
    reps = int(np.ceil(needed / max(per_cycle_ah, 1e-6)))
    full = np.tile(profile, max(reps, 1))
    used = np.cumsum(full) / 3600.0
    return full[: int(np.searchsorted(used, needed)) + 1]
