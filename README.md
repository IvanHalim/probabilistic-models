# Probabilistic Models Lab

**Can an inference algorithm converge, get every individual probability right, and still misunderstand the system?**

Make a prediction. On a 3×3 grid with zero external fields and neighbor coupling 0.85, each spin is positive half the time. Pick a neighboring pair at random. How often will they agree?

[Notebook 11](notebooks/11_variational_inference.ipynb) checks your prediction against all 512 configurations, then derives and implements mean-field inference. [Notebook 12](notebooks/12_mcmc_mixing.ipynb) lets you change how a sampler moves between the two signs. Both are new in v0.2.

The lab also covers inference in graphs, time series and incomplete images. Each notebook derives a step, runs a Python implementation and invites you to change an assumption. The small examples have exact solutions you can use to check the approximations.

**[Start with the first notebook](notebooks/01_bayesian_networks.ipynb)** · [Browse measured results](docs/reference/README.md) · [Reproduce the experiments](docs/reproduce.md)

## Run locally

All twelve notebooks include their outputs. To edit them, open a terminal inside the folder containing `pyproject.toml`. On macOS or Linux with Python 3.12, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-py312.txt -e ".[lab,dev]"
python -m probabilistic_models_lab all --quick
python -m jupyterlab
```

Select a notebook under `notebooks/` and run all cells from the top. Each one works independently. The command before JupyterLab creates a short report under `runs/`. For Windows, other Python versions and a smaller install, see the [setup notes](docs/reproduce.md).

The lab runs on CPU. After installation the examples work offline. NumPy and SciPy provide the numerical tools. The inference algorithms live in [the Python package](src/probabilistic_models_lab/__init__.py), and scikit-learn supplies the digit images and the split.

## Choose a question

Basic probability, matrix multiplication and Python arrays are enough to start.

| Notebook | Question | What you implement or inspect |
|---|---|---|
| [01 · Bayesian networks](notebooks/01_bayesian_networks.ipynb) | Why can a second symptom make a cause less likely? | Conditional tables, explaining away, sampling and interventions |
| [02 · Variable elimination](notebooks/02_variable_elimination.ipynb) | Can the same answer take 4 or 65,536 table entries? | Named factors, log-sum-exp, elimination order and min-fill |
| [03 · Belief propagation](notebooks/03_belief_propagation.ipynb) | Should a noisy pixel trust its neighbors? | Ising Markov random fields, tree and loopy sum-product |
| [04 · Gibbs sampling](notebooks/04_gibbs_sampling.ipynb) | When can four chains agree and still be wrong? | Local conditionals, MCMC traces, split R-hat and trapped modes |
| [05 · Hidden Markov models](notebooks/05_hidden_markov_models.ipynb) | Can the best path disagree with the best state at each tick? | Filtering, forward–backward, Viterbi and missing observations |
| [06 · Baum–Welch](notebooks/06_baum_welch.ipynb) | How do you learn transitions without state labels? | EM, expected counts, restarts and held-out prediction |
| [07 · Dynamic Bayesian networks](notebooks/07_dynamic_bayesian_networks.ipynb) | Can a fault lead to a later load spike? | Two-slice graphs, joint-state inference and exact unrolling |
| [08 · Kalman smoothing](notebooks/08_kalman_smoothing.ipynb) | What happens to uncertainty during a sensor outage? | Kalman updates, Rauch–Tung–Striebel smoothing and interval coverage |
| [09 · Particle filtering](notebooks/09_particle_filtering.ipynb) | Can the mean fall between two plausible positions? | Sequential Monte Carlo, effective sample size and systematic resampling |
| [10 · Handwritten digits](notebooks/10_digit_networks.ipynb) | Is a missing pixel equivalent to a black pixel? | Naive Bayes, tree structure learning, marginalization and calibration |
| [11 · Variational inference](notebooks/11_variational_inference.ipynb) | What can nine correct marginals hide? | Product distributions, reverse KL, ELBO, coordinate ascent and sensitivity to initialization |
| [12 · MCMC mixing](notebooks/12_mcmc_mixing.ipynb) | Which estimates improve when all spins can flip? | Metropolis proposals, mode switches, split R-hat and effective sample size |

## Check the prediction

With no external fields, reversing all nine signs leaves every pair product unchanged. Opposite configurations have equal weight, so each site is fair. Positive coupling rewards agreement in both orientations. Enumeration gives **95.21%** mean agreement over the 12 edges. Mean field started at zero stops after one sweep with every marginal correct and predicts **50%** agreement. It treats the spins as independent.

Change the fields or nudge one starting mean in notebook 11. For the complete comparison in a new timestamped directory, run

```bash
python -m probabilistic_models_lab ising --seeds 7 19 41
```

In the [three-seed report](docs/reference/README.md), the original fields at coupling 0.85 give an exact average positive probability of **50.06%**. Mean field from −0.9 and +0.9 gives **2.99%** and **98.04%**.

With those same fields and all-positive starts, adding occasional global flips to Gibbs raised the estimated effective sample size for magnetization from **49 to 469**. Mean absolute error in neighbor agreement rose from **0.35 to 0.52 percentage points**. A flip reverses the magnetization while preserving every agreement. [Inspect the zero-field traces](docs/reference/traces.png) or [vary the proposal rate](docs/reproduce.md#ising).

## Try a query

A slow request raises the probability of high server load from **12% to 58%** in the first model. Add a timeout and that estimate falls to **18%**. The timeout implicates the network, giving us another explanation for the delay.

```python
from probabilistic_models_lab.discrete import incident_network

service = incident_network()
for evidence in ({}, {"slow": 1}, {"slow": 1, "timeout": 1}):
    result = service.query("load", evidence)
    print(evidence, f"{result.posterior.values[1]:.1%}")
```

Now try `service.intervene({"slow": 1}).query("load")`. Under the assumed causal model, imposing a delay leaves the load probability at 12%. That difference between seeing and forcing a delay is the subject of notebook 01.

## What the experiments show

![Exact and approximate inference on a grid, in latency sequences, in tracking and on digits](docs/reference/comparison.png)

- On the nine-node grid, belief propagation met its stopping rule at every coupling. Its mean absolute probability error grew from **0.001 to 0.379** as neighbors became more strongly connected.
- In simulated tracking, increasing the particle count from 64 to 1,024 reduced mean position RMSE against the Kalman filter from **0.305 to 0.043** across three seeds.
- On 270 held-out digits, adding a tree of pixel dependencies raised accuracy from **88.5% to 94.4%**. Temperature scaling cut the tree model's log loss from **0.267 to 0.181** without changing a single predicted class.

The service, grid and tracking examples are controlled simulations. The digits come from the UCI Optical Recognition of Handwritten Digits data bundled with scikit-learn. The image split matches Deep Learning Lab, so you can compare predictions on the same examples. No other project is required. The [experiment notes](docs/reproduce.md) cover sample sizes, assumptions, checks and limits.
