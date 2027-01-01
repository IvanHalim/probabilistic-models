# Reproducing the lab

[Project guide](../README.md) · [Reference report](reference/README.md) · [Numeric results](reference/metrics.csv)

## Environment

The v0.2 reference run used Python 3.12.16 on a macOS CPU. The [constraints](../constraints-py312.txt) fix direct dependencies for that setup. The package declares Python 3.10 or newer. For a different interpreter, omit the constraints and let pip resolve compatible packages. The first installation needs access to the dependencies. The studies and notebooks run offline after installation.

Run commands in the extracted project directory. The [main setup](../README.md) uses a virtual environment on macOS or Linux. On Windows PowerShell you can use the environment's executable directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c constraints-py312.txt -e ".[lab,dev]"
.\.venv\Scripts\python.exe -m probabilistic_models_lab all --quick
.\.venv\Scripts\python.exe -m jupyterlab
```

For just the package and CLI, use `python -m pip install -e .` inside an activated environment. Add `.[lab]` for notebooks or `.[lab,dev]` for all checks. If the notebook kernel cannot import the package, compare `import sys; print(sys.executable)` with your terminal's Python and select the environment where you installed the project.

## Recreate the report

```bash
python -m probabilistic_models_lab all --seeds 7 19 41 --output runs/reproduction
```

The installed `prob-lab` command is equivalent. Choose `graphs`, `series`, `tracking`, `digits` or `ising` in place of `all` for one study. Output goes into a new or empty directory. Omit `--output` for a timestamped folder. Quick mode shortens stochastic runs and keeps the full digit experiment. Full `all` and `ising` runs default to seeds 7, 19 and 41. Other commands default to seed 7. Set `--seeds` to override these choices.

Each report includes a Markdown overview, a PNG comparison, a CSV with one row per metric, and a JSON record of package versions, run mode, seeds and results. The JSON `quick` flag identifies the budget defined in [experiments.py](../src/probabilistic_models_lab/experiments.py). Repeated results show the mean and sample standard deviation across seeds. Fixed calculations appear once with a blank CSV seed. Floating point results may differ slightly across systems.

### Ising

**Predict first.** With zero fields and coupling 0.85, every spin is positive half the time. How often do neighbors agree? Try [notebook 11](../notebooks/11_variational_inference.ipynb) before reading the [measured answers](reference/README.md). Then change the proposal rate in [notebook 12](../notebooks/12_mcmc_mixing.ipynb) or run the comparison directly.

```bash
python -m probabilistic_models_lab ising --quick
python -m probabilistic_models_lab ising --seeds 7 19 41 --output runs/ising
python -m probabilistic_models_lab ising --flip-probability 0.01 --seeds 7 19 41
```

**Targets and measurements.** Use the original nine fields and a grid with all fields zero, each at coupling 0, 0.25, 0.50 and 0.85. Sum 512 log weights using log-sum-exp. Record log Z, nine positive-spin probabilities, the expected fraction of matching pairs over the same 12 edges even at zero coupling, and the distribution of mean spin M. Entry k in that distribution corresponds to k positive spins, or M = 2k/9 − 1. The tests check log Z, node probabilities and pair agreement against variable elimination on every grid.

**Approximations.** Run loopy belief propagation with the settings below under Graphs. It supplies only node marginals. Fit a product distribution by sequentially updating each mean in row-major order from starts −0.9, 0 and +0.9. Stop after a largest absolute change of at most `1e-10` or 500 sweeps. Keep the initial ELBO, every sweep's ELBO and largest change, all final probabilities and the stopping reason. Every start gets its own row. The gap between log Z and the final ELBO measures reverse KL in nats. Exact values enter only when evaluating a fit.

**Matched sampling budgets.** Run four independent chains per method, start and seed. Start all four positive or put two at each sign. Use 250 warm-up sweeps and retain 1,200 draws per chain (30 and 100 in quick mode). Each sweep visits all nine sites in random order. The hybrid also tests whether to propose a global reversal after each sweep, with default probability 0.1. A proposal costs a field dot product, an acceptance draw and possibly a sign reversal. Its log acceptance probability is `min(0, -2 * h @ s)` because reversing the signs preserves every interaction. Proposal counts, acceptance rates and elapsed sampling seconds include warm-up. Timings exclude diagnostics and plotting and vary with hardware and load.

Each seed spawns one stream per chain, then separate streams for local and global draws. Reuse these streams across methods and initializations to pair comparisons. Once two corresponding chains meet, the same subsequent random draws keep them together under the same method. In the reference run, all 48 pairs of positive and dispersed runs had identical retained M and agreement traces. Treat those rows as paired. The stronger coupling of 1.55 in notebook 12 illustrates how the starts can still matter.

**Diagnostics.** Count sign changes between retained draws of M within each chain. Compute classical split R-hat and estimate effective sample size (ESS) separately for M and the fraction of agreeing pairs. Split each chain in half, dropping the middle draw for odd lengths. Use pooled split-chain autocorrelations, summing adjacent lag pairs from (0, 1) until the first nonpositive pair. Cap ESS at the number of draws used. With fewer than two chains, fewer than four draws or no variation within halves, both diagnostics are unavailable. The original `split_rhat` function still returns infinity for zero within-chain variance. The reporting layer writes unavailable values as JSON `null`, blank CSV values and Markdown dashes. The particle filter's ESS measures weight concentration at one time step.

On the original grid at 0.85 with positive starts, mean magnetization ESS rose from 49 to 469 with flips. Agreement ESS changed from 969 to 977, and mean absolute agreement error rose from 0.35 to 0.52 percentage points. These are averages across three seeds. A reversal can help explore both signs while leaving the alignment pattern untouched. Neither diagnostic rules out a mode missed by all chains.

**Inspect a run.** The full study saves 40 deterministic fits and 96 sampling runs. The `ising_settings` section of [results.json](reference/results.json) records the fields, pairs, starts, solver settings and trace axes. In each record, `mae` averages absolute site errors, `agreement_error` is the absolute error of mean agreement, and `magnetization_tv` is half the sum of absolute differences between magnetization probabilities. [traces.png](reference/traces.png) shows the first seed on the zero-field grid at 0.85. To inspect another run from the project root, load [traces.npz](reference/traces.npz).

```python
import json
from pathlib import Path

import numpy as np

out = Path("docs/reference")  # Or Path("runs/ising") after the full command above
data = json.loads((out / "results.json").read_text(encoding="utf-8"))
row = next(
    r
    for r in data["records"]
    if r["study"] == "ising"
    and r["seed"] == 19
    and r["method"] == "original 0.85 Flip (dispersed)"
)
with np.load(out / "traces.npz") as traces:
    magnetization, agreement = traces[row["details"]["trace_key"]]
print(magnetization.shape, magnetization.mean(axis=1), agreement.mean(axis=1))
```

### Graphs

Hold the nine local fields fixed and vary the coupling over 0.25, 0.50 and 0.85. Enumerate all 512 spin assignments to obtain each node's probability of being positive. Compare absolute marginal errors against that reference.

- Belief propagation retains 25% of each old log message. It stops at an undamped maximum change of at most `1e-10` or after 250 iterations. Convergence measures message stability.
- Gibbs sampling uses four chains with separate spin draws and a shared random update order each sweep. Discard 250 sweeps and keep 1,200 per chain. Quick mode uses 30 and 100. Compare runs with different initial states in [notebook 04](../notebooks/04_gibbs_sampling.ipynb) before interpreting a pooled estimate.

### Sequences

Each seed generates eight training sequences and four independent test sequences with 90 symbols apiece. The hidden state labels remain outside training. Fit a two-state HMM from four random starts for up to 40 EM iterations each and retain the highest training likelihood. The independent baseline uses training symbol frequencies with one extra count per symbol. The known model supplies a simulator reference. Quick mode uses three training sequences, four test sequences, length 35, two starts and up to six iterations.

Reset the state prior at each sequence boundary. Average negative log predictive probability in nats over held-out observations. State accuracy is reported only for the known model because latent labels in an unconstrained fit are interchangeable. Smoothing has access to future readings.

### Tracking

Each seed generates a 60-step trajectory with a seven-step sensor outage. Kalman filtering, smoothing and the particle filters see the same measurements. Quick mode uses 30 steps with a three-step outage. The particle budgets are 64, 256 and 1,024. Systematic resampling occurs when effective sample size drops below half the budget and another step follows.

`position_rmse` compares estimated position with simulated truth. `filter_rmse` compares the particle estimate with the exact Kalman filtering mean to isolate approximation error. The smoother uses future observations. The nonlinear, two-peak experiment in [notebook 09](../notebooks/09_particle_filtering.ipynb) is separate from this linear benchmark.

### Digits

`sklearn.datasets.load_digits` supplies 1,797 images. Stratify by class with split seeds 31415 and 31416 to obtain 1,257 training, 270 validation and 270 test images. The fixed pixel boundaries are 1, 6 and 12. Train on complete examples with additive smoothing of one count per category. For the tree-augmented model, choose a maximum spanning tree using empirical conditional mutual information given the label.

Fit a single temperature per classifier on clean validation images by minimizing log loss over [0.2, 10]. Freeze it before scoring both complete test images and the same images with columns 3 and 4 hidden, counting from zero. Sum over missing pixel states. Accuracy uses the most probable class. Log loss uses natural logs. The Brier score sums squared probability errors across all ten classes before averaging over images.

The split is by image, so some writers may be present in both training and test data. The fixed artificial mask tests one type of missingness. These results do not establish performance on unseen writers or arbitrary damage.

## Implementation map

| Module | Convention and limits |
|---|---|
| [discrete.py](../src/probabilistic_models_lab/discrete.py) | One named axis per variable. Children occupy the last axis. Log mass is log evidence for a normalized network and a restricted log partition sum for unnormalized factors. Joined tables default to a two-million-entry cap. |
| [ising.py](../src/probabilistic_models_lab/ising.py) | Spin values are −1 and +1. Factor state 1 means +1. Enumeration stops above 16 spins. Couplings and messages use dense matrices. |
| [variational.py](../src/probabilistic_models_lab/variational.py) | A scalar or vector initializes the means. Sweep zero records the initial ELBO. Entropy at a point mass is zero. |
| [mixing.py](../src/probabilistic_models_lab/mixing.py) | Samples have axes chain, draw, site. Global proposals follow local sweeps. The ESS estimate applies to the supplied scalar trace. |
| [markov.py](../src/probabilistic_models_lab/markov.py) | Transition rows index the previous state. Symbol −1 is missing. Viterbi returns the path and its joint log probability with the observations. |
| [dynamic.py](../src/probabilistic_models_lab/dynamic.py) | A leading minus marks a previous-time parent. Omit an absent sensor from a row. Dense compilation defaults to at most 256 joint states. |
| [kalman.py](../src/probabilistic_models_lab/kalman.py) | Time zero is the initial prior. Use NaN for a missing channel. The smoother requires nonsingular predicted covariances. |
| [particles.py](../src/probabilistic_models_lab/particles.py) | Scalar observations can use NaN. Stored weighted clouds precede resampling. Memory grows with time steps, particles and state dimension. |
| [digits.py](../src/probabilistic_models_lab/digits.py) | Supply a matrix of integer categories. Prediction accepts −1 for an unknown value. Training expects complete data. |

## Run the checks

```bash
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python tools/check_notebooks.py
python -m probabilistic_models_lab all --quick
```

The notebook runner validates the files and executes each in a fresh Python process with an in-process IPython kernel. Use `python tools/check_notebooks.py --match "05*"` to check a single chapter. Add `--write` to replace saved outputs after making changes.

The tests compare posterior tables with direct sums, HMM states with enumerated paths, a dynamic network with its expanded graph, and the Kalman smoother with conditioning a batch Gaussian. For the digit model, every missingness pattern on three binary features is checked against the generic inference engine.
