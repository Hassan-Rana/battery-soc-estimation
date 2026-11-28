"""Training data, test scenarios and metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import profiles
from .cell import CellParams, simulate
from .estimators import coulomb_counting, ekf, features, make_mlp

DT = 1.0


@dataclass
class Run:
    name: str
    current_true: np.ndarray
    current_meas: np.ndarray
    voltage_meas: np.ndarray
    soc_true: np.ndarray
    temp_c: float
    params: CellParams


def make_run(name: str, kind: str, params: CellParams, seed: int, soc0: float = 1.0) -> Run:
    rng = np.random.default_rng(seed + 1000)
    cap = params.capacity_ah
    if kind == "pulse":
        base = profiles.pulse(cap)
    elif kind == "constant":
        base = profiles.constant(0.5, cap, 3600)
    else:
        base = profiles.drive_cycle(kind, 1800, cap, seed=seed)
    cur = profiles.repeat_until_empty(base, cap, soc0)
    sim = simulate(cur, DT, params, soc0)
    i_m, v_m = profiles.add_sensor_noise(cur, sim["voltage"], rng)
    return Run(name, cur, i_m, v_m, sim["soc"], params.temp_c, params)


def training_runs(n: int = 24, seed: int = 0) -> list[Run]:
    """New cells, mixed cycles and temperatures 15–35 °C (10 °C is held out for testing)."""
    rng = np.random.default_rng(seed)
    runs = []
    kinds = ["urban", "highway", "pulse", "constant"]
    for k in range(n):
        t = float(rng.choice([15, 20, 25, 30, 35]))
        runs.append(make_run(f"train{k}", kinds[k % 4], CellParams(temp_c=t), seed=100 + k,
                             soc0=float(rng.uniform(0.7, 1.0))))
    return runs


def train_mlp(runs: list[Run], subsample: int = 5, seed: int = 0):
    X = np.vstack([features(r.current_meas, r.voltage_meas, r.temp_c)[::subsample] for r in runs])
    y = np.concatenate([r.soc_true[::subsample] for r in runs])
    return make_mlp(seed).fit(X, y)


SCENARIOS = {
    "Urban drive, 25 °C": dict(kind="urban", params=CellParams(temp_c=25)),
    "Highway drive, 25 °C": dict(kind="highway", params=CellParams(temp_c=25)),
    "HPPC pulses, 25 °C": dict(kind="pulse", params=CellParams(temp_c=25)),
    "Urban drive, 10 °C (unseen temperature)": dict(kind="urban", params=CellParams(temp_c=10)),
    "Urban drive, aged cell (85 % capacity, +30 % resistance)": dict(kind="urban", params=CellParams(temp_c=25).aged()),
}
NOMINAL = CellParams(temp_c=25)   # new-cell capacity the Coulomb counter and EKF assume (EKF also uses the measured temperature)
WRONG_START = 0.80                # estimators start here; the true SOC is 100 %


def metrics(est: np.ndarray, true: np.ndarray, settle_s: int = 600) -> dict:
    err = (est - true) * 100
    ok = np.abs(err) < 2.0
    bad = np.where(~ok)[0]
    conv = 0 if len(bad) == 0 else (int(bad[-1]) + 1 if bad[-1] + 1 < len(err) else None)
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "max_after_10min": float(np.max(np.abs(err[settle_s:]))) if len(err) > settle_s else float("nan"),
            "final": float(err[-1]),
            "converged_s": conv}


@dataclass
class Result:
    scenario: str
    duration_h: float
    scores: dict = field(default_factory=dict)
    traces: dict = field(default_factory=dict)


def evaluate(mlp, seed: int = 7) -> list[Result]:
    results = []
    for j, (name, sc) in enumerate(SCENARIOS.items()):
        run = make_run(name, sc["kind"], sc["params"], seed=seed + j)
        cc = coulomb_counting(run.current_meas, DT, NOMINAL.capacity_ah, WRONG_START)
        ek = ekf(run.current_meas, run.voltage_meas, DT, CellParams(temp_c=run.temp_c), WRONG_START)["soc"]
        nn = np.clip(mlp.predict(features(run.current_meas, run.voltage_meas, run.temp_c)), 0, 1)
        # light smoothing of the network output (2-minute moving average, causal)
        nn_s = np.convolve(nn, np.ones(120) / 120)[: len(nn)]
        nn_s[:120] = nn[:120]
        est = {"Coulomb counting": cc, "EKF": ek, "Neural network": nn_s}
        res = Result(name, len(run.soc_true) / 3600)
        res.scores = {k: metrics(v, run.soc_true) for k, v in est.items()}
        res.traces = {"true": run.soc_true, **est, "current": run.current_true}
        results.append(res)
    return results
