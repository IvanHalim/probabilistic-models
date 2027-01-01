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

## Can all nine marginals be right while the joint distribution is wrong?

**Predict first.** With zero fields and J = 0.85, each spin is positive half the time. How often do neighbors agree?

Enumeration gives **95.21%** across the 12 edges. Mean field (MF) started at zero stays there and gives **50.00%**. Reversing all spins preserves the weight, so each site is fair. Positive coupling rewards alignment in both orientations.

### Strongest coupling (J = 0.85)

MAE averages absolute errors over sites. TV compares the full magnetization distribution by total variation distance. Smaller is better for each. Dashes mark unavailable values. BP supplies only node beliefs.

| Fields | Method (start) | Mean P(+) | MAE | Agreement | Absolute agreement error | TV | ELBO |
|---|---|---:|---:|---:|---:|---:|---:|
| zero | Exact | 0.5000 | 0.0000 | 0.9521 | 0.0000 | 0.0000 | — |
| zero | BP | 0.5000 | 0.0000 | — | — | — | — |
| zero | MF (-0.9) | 0.0186 | 0.4814 | 0.9696 | 0.0175 | 0.5327 | 10.3630 |
| zero | MF (0.0) | 0.5000 | 0.0000 | 0.5000 | 0.4521 | 0.8739 | 6.2383 |
| zero | MF (0.9) | 0.9814 | 0.4814 | 0.9696 | 0.0175 | 0.5327 | 10.3630 |
| zero | Gibbs (positive) | 0.5087 ± 0.0419 | 0.0339 ± 0.0122 | 0.9496 ± 0.0018 | 0.0025 ± 0.0018 | 0.0387 ± 0.0126 | — |
| zero | Flip (positive) | 0.4936 ± 0.0061 | 0.0066 ± 0.0059 | 0.9516 ± 0.0011 | 0.0007 ± 0.0009 | 0.0142 ± 0.0059 | — |
| zero | Gibbs (dispersed) | 0.5087 ± 0.0419 | 0.0339 ± 0.0122 | 0.9496 ± 0.0018 | 0.0025 ± 0.0018 | 0.0387 ± 0.0126 | — |
| zero | Flip (dispersed) | 0.4936 ± 0.0061 | 0.0066 ± 0.0059 | 0.9516 ± 0.0011 | 0.0007 ± 0.0009 | 0.0142 ± 0.0059 | — |
| original | Exact | 0.5006 | 0.0000 | 0.9226 | 0.0000 | 0.0000 | — |
| original | BP | 0.1215 | 0.3792 | — | — | — | — |
| original | MF (-0.9) | 0.0299 | 0.4707 | 0.9509 | 0.0283 | 0.5708 | 10.4009 |
| original | MF (0.0) | 0.9804 | 0.4797 | 0.9655 | 0.0429 | 0.5709 | 10.4161 |
| original | MF (0.9) | 0.9804 | 0.4797 | 0.9655 | 0.0429 | 0.5709 | 10.4161 |
| original | Gibbs (positive) | 0.4917 ± 0.0144 | 0.0119 ± 0.0108 | 0.9191 ± 0.0031 | 0.0035 ± 0.0031 | 0.0281 ± 0.0152 | — |
| original | Flip (positive) | 0.4989 ± 0.0149 | 0.0112 ± 0.0067 | 0.9181 ± 0.0060 | 0.0052 ± 0.0050 | 0.0241 ± 0.0167 | — |
| original | Gibbs (dispersed) | 0.4917 ± 0.0144 | 0.0119 ± 0.0108 | 0.9191 ± 0.0031 | 0.0035 ± 0.0031 | 0.0281 ± 0.0152 | — |
| original | Flip (dispersed) | 0.4989 ± 0.0149 | 0.0112 ± 0.0067 | 0.9181 ± 0.0060 | 0.0052 ± 0.0050 | 0.0241 ± 0.0167 | — |

### What moved?

Each run uses four independent chains, 250 warm-up and 1,200 retained sweeps per chain. Positive starts all four at +1. Dispersed starts two at each sign. Reusing the same streams across starts lets trajectories coincide during warm-up, which can give identical retained estimates.

Flip proposes a global reversal with probability 0.1 after each Gibbs sweep. Each attempt adds a field dot product and possibly a sign reversal. Proposal counts, acceptance and sampling time include warm-up. Switches count retained sign changes across the four chains.

A reversal changes magnetization (M) and leaves agreement (A) unchanged. Compare their effective sample sizes (ESS) separately and check errors above. Split R-hat and ESS are unavailable without within-half variation or with fewer than two chains or four draws.

| Fields | Sampler (start) | Switches | Proposals | Acceptance | R-hat (M) | ESS (M) | ESS (A) | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| zero | Gibbs (positive) | 65.0 ± 11.5 | 0.0 ± 0.0 | — | 1.088 ± 0.027 | 39.9 ± 18.6 | 1706.3 ± 133.8 | 0.147 ± 0.001 |
| zero | Flip (positive) | 531.3 ± 27.6 | 582.0 ± 20.1 | 1.000 ± 0.000 | 1.008 ± 0.005 | 529.8 ± 67.7 | 1770.2 ± 192.4 | 0.150 ± 0.001 |
| zero | Gibbs (dispersed) | 65.0 ± 11.5 | 0.0 ± 0.0 | — | 1.088 ± 0.027 | 39.9 ± 18.6 | 1706.3 ± 133.8 | 0.146 ± 0.000 |
| zero | Flip (dispersed) | 531.3 ± 27.6 | 582.0 ± 20.1 | 1.000 ± 0.000 | 1.008 ± 0.005 | 529.8 ± 67.7 | 1770.2 ± 192.4 | 0.151 ± 0.001 |
| original | Gibbs (positive) | 148.3 ± 18.5 | 0.0 ± 0.0 | — | 1.057 ± 0.054 | 49.1 ± 26.6 | 968.6 ± 80.0 | 0.153 ± 0.011 |
| original | Flip (positive) | 507.3 ± 20.7 | 582.0 ± 20.1 | 0.749 ± 0.008 | 1.006 ± 0.002 | 468.8 ± 45.9 | 976.9 ± 140.5 | 0.155 ± 0.008 |
| original | Gibbs (dispersed) | 148.3 ± 18.5 | 0.0 ± 0.0 | — | 1.057 ± 0.054 | 49.1 ± 26.6 | 968.6 ± 80.0 | 0.147 ± 0.002 |
| original | Flip (dispersed) | 507.3 ± 20.7 | 582.0 ± 20.1 | 0.751 ± 0.008 | 1.006 ± 0.002 | 468.8 ± 45.9 | 976.9 ± 140.5 | 0.151 ± 0.001 |

![Zero-field chains from positive starts for seed 7](traces.png)

The [retained traces](traces.npz) include both statistics for every chain. Use each record’s `details.trace_key` in results.json to select an array. The raw files cover both grids, every coupling and every initialization.

[Raw metrics](metrics.csv) · [Run metadata and records](results.json)
