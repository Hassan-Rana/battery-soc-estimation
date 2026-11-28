import numpy as np

from soc.cell import CellParams, ocv, simulate
from soc.estimators import coulomb_counting, ekf, features
from soc.experiments import make_run, metrics, train_mlp, training_runs
from soc.profiles import drive_cycle, pulse


def test_ocv_is_monotonic_and_in_range():
    s = np.linspace(0, 1, 101)
    v = ocv(s)
    assert np.all(np.diff(v) > 0)
    assert 2.9 < v[0] < 3.1 and 4.1 < v[-1] < 4.25


def test_simulation_conserves_charge():
    p = CellParams()
    cur = np.full(3600, 1.5)                       # 1.5 A for one hour = 1.5 Ah
    out = simulate(cur, 1.0, p, soc0=1.0)
    assert abs((1.0 - out["soc"][-1]) - 1.5 / p.capacity_ah) < 1e-9
    assert out["voltage"][-1] < ocv(out["soc"][-1])   # voltage sags under load


def test_cold_and_aged_cells_have_more_resistance():
    assert CellParams(temp_c=10).at(0.5)[0] > CellParams(temp_c=25).at(0.5)[0]
    aged = CellParams().aged()
    assert aged.capacity_ah < CellParams().capacity_ah and aged.r0 > CellParams().r0


def test_drive_cycles_have_regen_and_rest():
    cur = drive_cycle("urban", 1800, 3.0, seed=1)
    assert (cur < 0).any() and (cur > 0).any()     # regenerative braking and traction
    assert pulse(3.0).min() == 0


def test_coulomb_counting_cannot_fix_a_wrong_start():
    run = make_run("t", "pulse", CellParams(), seed=1)
    cc = coulomb_counting(run.current_meas, 1.0, 3.0, soc0=0.8)
    assert abs(cc[600] - run.soc_true[600]) > 0.15


def test_ekf_recovers_from_wrong_start():
    run = make_run("t", "pulse", CellParams(), seed=1)
    est = ekf(run.current_meas, run.voltage_meas, 1.0, CellParams(), soc0=0.8)
    m = metrics(est["soc"], run.soc_true)
    assert m["max_after_10min"] < 2.0
    assert est["sigma"][-1] < est["sigma"][0]       # uncertainty shrinks


def test_features_use_only_the_past():
    rng = np.random.default_rng(0)
    i, v = rng.normal(1, 0.1, 500), rng.normal(3.7, 0.01, 500)
    f1 = features(i, v, 25)
    i2, v2 = i.copy(), v.copy()
    i2[300:] += 5
    v2[300:] -= 1
    f2 = features(i2, v2, 25)
    assert np.allclose(f1[:300], f2[:300])


def test_network_learns_soc():
    mlp = train_mlp(training_runs(n=6), subsample=10)
    run = make_run("t", "urban", CellParams(), seed=99)
    pred = mlp.predict(features(run.current_meas, run.voltage_meas, 25))
    assert np.sqrt(np.mean((pred - run.soc_true) ** 2)) < 0.06
