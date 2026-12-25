# Inference experiments

Full experiment budgets.

Requested seeds were 7, 19, 41. Repeated entries show the mean ± sample standard deviation. Deterministic fits appear once. Accuracy and probabilities use a 0–1 scale. Smaller errors and log losses are better.

![Study comparisons](comparison.png)

## Grid marginals

Mean and maximum absolute differences from exact enumeration across nine nodes. The suffix gives the coupling. The convergence flag refers only to message residuals.

| Method | mae | max_error | iterations | converged |
|---|---:|---:|---:|---:|
| BP 0.25 | 0.00104 | 0.00221 | 28 | 1 |
| Gibbs 0.25 | 0.00427 ± 0.00059 | 0.01099 ± 0.00223 | — | — |
| BP 0.50 | 0.01980 | 0.03767 | 71 | 1 |
| Gibbs 0.50 | 0.00463 ± 0.00115 | 0.00936 ± 0.00104 | — | — |
| BP 0.85 | 0.37915 | 0.43165 | 137 | 1 |
| Gibbs 0.85 | 0.06033 ± 0.06261 | 0.06713 ± 0.06827 | — | — |

## Predicting latency

Negative log likelihood per held-out symbol in nats. The known HMM also reports state accuracy online and after smoothing. Only the latter uses future observations.

| Method | nll | filtered_acc | smoothed_acc |
|---|---:|---:|---:|
| IID | 1.02230 ± 0.05715 | — | — |
| Baum-Welch | 0.88543 ± 0.08933 | — | — |
| Known HMM | 0.88324 ± 0.09137 | 0.91296 ± 0.03572 | 0.94630 ± 0.01628 |

## Tracking position

Position RMSE uses simulated truth. Filter RMSE compares particle means with the exact online Kalman mean. RTS uses future data, so it is an offline comparison.

| Method | position_rmse | filter_rmse | resamples |
|---|---:|---:|---:|
| Kalman | 0.61336 ± 0.06230 | — | — |
| RTS | 0.48997 ± 0.11634 | — | — |
| PF 64 | 0.71369 ± 0.11775 | 0.30523 ± 0.24015 | 17.66667 ± 2.30940 |
| PF 256 | 0.63661 ± 0.09796 | 0.12098 ± 0.05087 | 17.00000 ± 1.73205 |
| PF 1024 | 0.61250 ± 0.05448 | 0.04251 ± 0.00834 | 17.66667 ± 2.08167 |

## Digit probabilities

NB assumes conditional independence. TAN adds a tree. Scaled models use validation temperature scaling. Masked inputs omit two central columns. Brier scores sum across classes.

| Method | accuracy | log_loss | brier | masked_accuracy | masked_log_loss | masked_brier | temperature |
|---|---:|---:|---:|---:|---:|---:|---:|
| NB | 0.88519 | 0.66990 | 0.19352 | 0.81852 | 0.99368 | 0.29254 | 1.00000 |
| NB scaled | 0.88519 | 0.33320 | 0.16088 | 0.81852 | 0.53697 | 0.25008 | 3.34188 |
| TAN | 0.94444 | 0.26745 | 0.08222 | 0.90370 | 0.40487 | 0.15468 | 1.00000 |
| TAN scaled | 0.94444 | 0.18059 | 0.07595 | 0.90370 | 0.31201 | 0.14841 | 1.98938 |

[Raw metrics](metrics.csv) · [Run metadata and records](results.json)
