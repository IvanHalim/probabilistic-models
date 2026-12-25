"""Fixed learning experiments used by both the notebooks and command line."""

from dataclasses import asdict, dataclass

import numpy as np

from .digits import (
    digit_data,
    fit_classifier,
    fit_temperature,
    hide_center,
    metrics,
    probabilities,
)
from .ising import grid
from .kalman import kalman, tracking_example
from .markov import CategoricalHMM, baum_welch, latency_hmm
from .particles import track


@dataclass(frozen=True)
class Record:
    study: str
    method: str
    seed: int | None
    scores: dict[str, float]

    def as_dict(self):
        return asdict(self)


def small_grid(coupling):
    return grid([[0.4, -0.6, 0.1], [0.9, 0.15, -0.5], [0.05, -0.55, 0.1]], coupling)


def graph_runs(seeds, quick):
    for j in (0.25, 0.5, 0.85):
        m = small_grid(j)
        reference = m.exact()
        bp = m.propagate(damping=0.25)
        yield Record(
            "graphs",
            f"BP {j:.2f}",
            None,
            {
                "mae": float(np.mean(abs(bp.positive - reference))),
                "max_error": float(np.max(abs(bp.positive - reference))),
                "iterations": len(bp.residuals),
                "converged": int(bp.converged),
            },
        )
        for seed in seeds:
            draws = m.gibbs(
                100 if quick else 1200, 30 if quick else 250, np.random.default_rng(seed)
            )
            approx = (draws > 0).mean((0, 1))
            error = abs(approx - reference)
            yield Record(
                "graphs",
                f"Gibbs {j:.2f}",
                seed,
                {"mae": float(error.mean()), "max_error": float(error.max())},
            )


def sequences(seed, quick=False):
    """Independent sequences from one model. No artificial boundary transitions."""
    source = latency_hmm()
    train_rng, test_rng = np.random.SeedSequence(seed).spawn(2)
    train_rng, test_rng = np.random.default_rng(train_rng), np.random.default_rng(test_rng)
    n, length = (3, 35) if quick else (8, 90)
    train = [source.sample(length, train_rng)[1] for _ in range(n)]
    test = [source.sample(length, test_rng) for _ in range(4)]
    return train, test


def fit_restarts(data, seed, restarts=4, max_iter=40):
    starts = np.random.SeedSequence([seed, 997]).spawn(restarts)
    return [
        baum_welch(
            CategoricalHMM.random(2, 3, np.random.default_rng(s)), data, max_iter=max_iter
        )
        for s in starts
    ]


def series_runs(seeds, quick):
    for seed in seeds:
        data, holdout = sequences(seed, quick)
        candidates = fit_restarts(data, seed, 2 if quick else 4, 6 if quick else 40)
        fitted = max(candidates, key=lambda item: item[1][-1])[0]
        counts = np.bincount(np.concatenate(data), minlength=3) + 1
        marginal = counts / counts.sum()
        baseline = CategoricalHMM([1.0], [[1.0]], marginal[None, :])
        for name, model in [
            ("IID", baseline),
            ("Baum-Welch", fitted),
            ("Known HMM", latency_hmm()),
        ]:
            result = [model.infer(obs) for _, obs in holdout]
            scores = {"nll": float(-np.concatenate([r.log_scores for r in result]).mean())}
            if name == "Known HMM":
                states = np.concatenate([s for s, _ in holdout])
                for field in ("filtered", "smoothed"):
                    prediction = np.concatenate([getattr(r, field).argmax(-1) for r in result])
                    scores[field + "_acc"] = float((prediction == states).mean())
            yield Record("series", name, seed, scores)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def tracking_runs(seeds, quick):
    for seed in seeds:
        truth, y, params = tracking_example(seed, 30 if quick else 60)
        exact = kalman(y, **params)
        reference = exact.filtered[:, 0]
        for name, pred in [("Kalman", reference), ("RTS", exact.smoothed[:, 0])]:
            yield Record("tracking", name, seed, {"position_rmse": rmse(pred, truth[:, 0])})
        for n in (64, 256, 1024):
            result = track(y, params, n, np.random.SeedSequence([seed, 882, n]))
            estimated = result.means[:, 0]
            yield Record(
                "tracking",
                f"PF {n}",
                seed,
                {
                    "position_rmse": rmse(estimated, truth[:, 0]),
                    "filter_rmse": rmse(estimated, reference),
                    "resamples": int(result.resampled.sum()),
                },
            )


def digit_runs():
    train, (val, labels), (test, targets) = digit_data()
    for name, tree in [("NB", False), ("TAN", True)]:
        model = fit_classifier(*train, tree=tree)
        temperature = fit_temperature(model.log_joint(val), labels)
        clean = model.log_joint(test)
        missing = model.log_joint(hide_center(test))
        for method, temp in [(name, 1.0), (name + " scaled", temperature)]:
            scores = metrics(probabilities(clean, temp), targets)
            masked = metrics(probabilities(missing, temp), targets)
            scores.update({"masked_" + k: v for k, v in masked.items()})
            scores["temperature"] = temp
            yield Record("digits", method, None, scores)


def benchmark(study, seeds, quick=False):
    functions = {"graphs": graph_runs, "series": series_runs, "tracking": tracking_runs}
    if study not in (*functions, "all", "digits"):
        raise ValueError("Unknown study")
    for name, run in functions.items():
        if study in ("all", name):
            yield from run(seeds, quick)
    if study in ("all", "digits"):
        yield from digit_runs()
