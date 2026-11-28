# Results

All estimators start at **80 % SOC while the cell is really full (100 %)**, and the current sensor has a 15 mA offset plus noise. Errors in SOC percentage points.

| Scenario | Duration | Method | RMSE | Max error after 10 min | Final error |
|---|---:|---|---:|---:|---:|
| Urban drive, 25 °C | 13.3 h | Coulomb counting | 21.41 | 25.18 | -5.00 |
|  |  | EKF | 0.53 | 1.17 | +0.14 |
|  |  | Neural network | 0.26 | 1.53 | +0.14 |
| Highway drive, 25 °C | 1.8 h | Coulomb counting | 19.54 | 20.78 | -5.00 |
|  |  | EKF | 0.38 | 0.84 | +0.11 |
|  |  | Neural network | 1.33 | 3.08 | +0.92 |
| HPPC pulses, 25 °C | 2.5 h | Coulomb counting | 19.55 | 21.00 | -5.00 |
|  |  | EKF | 0.25 | 0.61 | -0.18 |
|  |  | Neural network | 1.04 | 2.22 | +0.59 |
| Urban drive, 10 °C (unseen temperature) | 14.0 h | Coulomb counting | 21.62 | 25.56 | -4.99 |
|  |  | EKF | 0.90 | 1.48 | +0.02 |
|  |  | Neural network | 0.57 | 1.85 | +0.21 |
| Urban drive, aged cell (85 % capacity, +30 % resistance) | 11.1 h | Coulomb counting | 15.73 | 19.89 | -4.99 |
|  |  | EKF | 0.73 | 1.26 | +0.43 |
|  |  | Neural network | 0.57 | 1.52 | -0.05 |
