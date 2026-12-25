# Reproducing the lab

[Project guide](../README.md) · [Reference report](reference/README.md) · [Numeric results](reference/metrics.csv)

## Environment

The reference run used Python 3.12 on a Linux CPU. The [constraints](../constraints-py312.txt) fix direct dependencies for that setup. The package declares Python 3.10 or newer. For a different interpreter, omit the constraints and let pip resolve compatible packages. The first installation needs access to the dependencies.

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

The installed `prob-lab` command is equivalent. Choose `graphs`, `series`, `tracking` or `digits` in place of `all` for one study. Output goes into a new or empty directory. Omit `--output` for a timestamped folder. Quick mode shortens stochastic runs and keeps the full digit experiment.

Each report includes a Markdown overview, a PNG comparison, a CSV with one row per metric, and a JSON record of package versions, run mode, seeds and results. The JSON `quick` flag identifies the budget defined in [experiments.py](../src/probabilistic_models_lab/experiments.py). Repeated results show the mean and sample standard deviation across seeds. Fixed calculations appear once with a blank CSV seed. Floating point results may differ slightly across systems.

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
```

The notebook runner validates the files and executes each in a fresh Python process with an in-process IPython kernel. Use `python tools/check_notebooks.py --match "05*"` to check a single chapter. Add `--write` to replace saved outputs after making changes.

The tests compare posterior tables with direct sums, HMM states with enumerated paths, a dynamic network with its expanded graph, and the Kalman smoother with conditioning a batch Gaussian. For the digit model, every missingness pattern on three binary features is checked against the generic inference engine.
