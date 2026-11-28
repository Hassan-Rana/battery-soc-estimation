"""python -m soc  → trains the network, runs all scenarios, writes results/metrics.md and SVG charts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .experiments import evaluate, train_mlp, training_runs
from .svgplot import bars, lines

OUT = Path(__file__).resolve().parent.parent / "results"
METHODS = ["Coulomb counting", "EKF", "Neural network"]
COLORS = {"true": "#222222", "Coulomb counting": "#b7862a", "EKF": "#2f6aa8", "Neural network": "#6f8f1c"}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    print("simulating training data and training the network …")
    mlp = train_mlp(training_runs())
    print("evaluating …")
    results = evaluate(mlp)

    lines_md = ["# Results", "",
                "All estimators start at **80 % SOC while the cell is really full (100 %)**, and the current "
                "sensor has a 15 mA offset plus noise. Errors in SOC percentage points.", "",
                "| Scenario | Duration | Method | RMSE | Max error after 10 min | Final error |",
                "|---|---:|---|---:|---:|---:|"]
    for r in results:
        for i, m in enumerate(METHODS):
            s = r.scores[m]
            lines_md.append(f"| {r.scenario if i == 0 else ''} | {f'{r.duration_h:.1f} h' if i == 0 else ''} | {m} | "
                            f"{s['rmse']:.2f} | {s['max_after_10min']:.2f} | {s['final']:+.2f} |")
    (OUT / "metrics.md").write_text("\n".join(lines_md) + "\n")
    (OUT / "metrics.json").write_text(json.dumps({r.scenario: r.scores for r in results}, indent=2))

    # chart 1: SOC trajectories in the urban scenario
    r = results[0]
    n = len(r.traces["true"])
    idx = np.linspace(0, n - 1, 240).astype(int)
    hours = idx / 3600
    series = {k: r.traces[k][idx] * 100 for k in ["true"] + METHODS}
    (OUT / "soc_urban.svg").write_text(lines(hours, series, COLORS, "SOC during an urban drive (start guess 80 %, true 100 %)",
                                             "hours", "SOC %", labels={"true": "True SOC"}))
    # chart 2: error trajectories (zoom on the good estimators)
    err = {m: (r.traces[m][idx] - r.traces["true"][idx]) * 100 for m in ["EKF", "Neural network"]}
    (OUT / "error_urban.svg").write_text(lines(hours, err, COLORS, "Estimation error, urban drive", "hours",
                                               "error, % SOC", zero_line=True))
    # chart 3: RMSE by scenario
    short = ["Urban 25 °C", "Highway 25 °C", "HPPC 25 °C", "Urban 10 °C", "Aged cell"]
    vals = {m: [res.scores[m]["rmse"] for res in results] for m in ["EKF", "Neural network"]}
    (OUT / "rmse_by_scenario.svg").write_text(bars(short, vals, COLORS, "RMSE by scenario (Coulomb counting: 16–22 %, off the chart)",
                                                   "RMSE, % SOC"))
    print((OUT / "metrics.md").read_text())


if __name__ == "__main__":
    main()
