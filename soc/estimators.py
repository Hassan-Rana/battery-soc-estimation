"""Three ways to estimate state of charge from measured current and voltage.

1. **Coulomb counting** – integrate the current from a guessed starting SOC. Simple and
   smooth, but it never corrects a wrong start and drifts with any current-sensor offset.
2. **Extended Kalman filter (EKF)** – runs the 2RC cell model alongside the real cell and
   corrects its SOC with the difference between predicted and measured voltage. It
   recovers from a wrong start and cancels drift, but needs a good cell model.
3. **Neural network (MLP)** – learns SOC directly from recent voltage/current/temperature
   history on simulated training data. No model or starting SOC needed, but it only knows
   what it has seen in training.
"""
from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cell import CellParams, docv_dsoc, ocv


def coulomb_counting(current: np.ndarray, dt: float, capacity_ah: float, soc0: float) -> np.ndarray:
    return np.clip(soc0 - np.cumsum(current) * dt / (3600.0 * capacity_ah), 0.0, 1.0)


def ekf(current: np.ndarray, voltage: np.ndarray, dt: float, params: CellParams, soc0: float,
        p0: float = 0.1, q_soc: float = 1e-8, q_v: float = 1e-6, r_v: float = 2.5e-5) -> dict[str, np.ndarray]:
    """EKF with state x = [SOC, V1, V2] and measurement = terminal voltage.

    p0   – initial SOC variance (0.1 ≈ ±30 % uncertainty in the starting guess)
    q_*  – process noise (model error), r_v – voltage-sensor noise variance (5 mV)²
    """
    n = len(current)
    x = np.array([soc0, 0.0, 0.0])
    P = np.diag([p0, 1e-4, 1e-4])
    Q = np.diag([q_soc, q_v, q_v])
    out_soc, out_sigma = np.empty(n), np.empty(n)
    for k in range(n):
        i = current[k]
        r0, r1, c1, r2, c2 = params.at(x[0])
        a1, a2 = np.exp(-dt / (r1 * c1)), np.exp(-dt / (r2 * c2))
        # predict
        A = np.diag([1.0, a1, a2])
        x = np.array([x[0] - i * dt / (3600.0 * params.capacity_ah),
                      a1 * x[1] + r1 * (1 - a1) * i,
                      a2 * x[2] + r2 * (1 - a2) * i])
        P = A @ P @ A.T + Q
        # update with the voltage measurement
        H = np.array([docv_dsoc(x[0]), -1.0, -1.0])
        v_pred = ocv(x[0]) - i * r0 - x[1] - x[2]
        S = H @ P @ H + r_v
        K = P @ H / S
        x = x + K * (voltage[k] - v_pred)
        x[0] = np.clip(x[0], 0.0, 1.0)
        P = (np.eye(3) - np.outer(K, H)) @ P
        out_soc[k], out_sigma[k] = x[0], np.sqrt(max(P[0, 0], 0.0))
    return {"soc": out_soc, "sigma": out_sigma}


WINDOWS = (10, 60, 300)


def features(current: np.ndarray, voltage: np.ndarray, temp_c: float) -> np.ndarray:
    """Per time step: V, I, T and trailing means/std of V and I over 10 s, 1 min and 5 min."""
    cols = [voltage, current, np.full(len(current), temp_c)]
    cs_v, cs_i = np.cumsum(np.r_[0, voltage]), np.cumsum(np.r_[0, current])
    cs_v2 = np.cumsum(np.r_[0, voltage ** 2])
    idx = np.arange(1, len(current) + 1)
    for w in WINDOWS:
        lo = np.maximum(idx - w, 0)
        cnt = idx - lo
        mv = (cs_v[idx] - cs_v[lo]) / cnt
        mi = (cs_i[idx] - cs_i[lo]) / cnt
        sv = np.sqrt(np.maximum((cs_v2[idx] - cs_v2[lo]) / cnt - mv ** 2, 0))
        cols += [mv, mi, sv]
    return np.column_stack(cols)


def make_mlp(seed: int = 0):
    return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64, 32), activation="relu",
                                                        alpha=1e-4, learning_rate_init=1e-3, max_iter=200,
                                                        early_stopping=True, n_iter_no_change=12,
                                                        random_state=seed))
