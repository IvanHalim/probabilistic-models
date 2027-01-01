"""Fixed learning experiments used by both the notebooks and command line."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .digits import (
    digit_data,
    fit_classifier,
    fit_temperature,
    hide_center,
    metrics,
    probabilities,
)
from .ising import agreement, grid, grid_pairs, product_agreement
from .kalman import kalman, tracking_example
from .markov import CategoricalHMM, baum_welch, latency_hmm
from .mixing import diagnostics, mode_switches, sample_chains
from .particles import track
from .variational import mean_field, product_magnetization


@dataclass(frozen=True)
class Record:
    study: str
    method: str
    seed: int | None
    scores: dict[str, float | None]
    details: dict | None = None
    traces: np.ndarray | None = None

    def as_dict(self):
        # Large retained traces go into the separate, compressed NumPy archive.
        result = dict(study=self.study, method=self.method, seed=self.seed, scores=self.scores)
        if self.details is not None:
            result["details"] = self.details
        return result


def small_grid(coupling):
    return grid([[0.4, -0.6, 0.1], [0.9, 0.15, -0.5], [0.05, -0.55, 0.1]], coupling)


def chain_starts(start):
    """Four nine-spin chains, all positive or split across opposite modes."""
    signs = {"positive": [1, 1, 1, 1], "dispersed": [-1, -1, 1, 1]}
    return np.repeat(np.array(signs[start])[:, None], 9, axis=1)


COUPLINGS = (0, 0.25, 0.50, 0.85)
MF_STARTS = (-0.9, 0.0, 0.9)
CHAIN_STARTS = ("positive", "dispersed")
DEFAULT_FLIP = 0.1


def ising_settings(quick, flip_probability=DEFAULT_FLIP):
    return {
        "fields": {"zero": [0.0] * 9, "original": small_grid(0).fields.tolist()},
        "couplings": COUPLINGS,
        "pairs": grid_pairs((3, 3)).tolist(),
        "magnetization_support": np.linspace(-1, 1, 10).tolist(),
        "bp": {"damping": 0.25, "tolerance": 1e-10, "max_steps": 250},
        "mean_field": {"tolerance": 1e-10, "max_sweeps": 500},
        "mean_starts": MF_STARTS,
        "chain_starts": {s: chain_starts(s).tolist() for s in CHAIN_STARTS},
        "burn": 30 if quick else 250,
        "draws": 100 if quick else 1200,
        "flip_probability": flip_probability,
        "trace_axes": ["statistic", "chain", "draw"],
        "trace_statistics": ["magnetization", "agreement"],
    }


def ising_label(fields, coupling, algorithm, start=None):
    label = f"{fields} {coupling:.2f} {algorithm}"
    return label if start is None else f"{label} ({start})"


def _chain_summary(model, settings, seed, start, probability):
    initial = settings["chain_starts"][start]
    t0 = perf_counter()
    run = sample_chains(model, settings["draws"], settings["burn"], seed, initial, probability)
    seconds = perf_counter() - t0
    magnet = run.samples.mean(axis=-1)
    matches = agreement(run.samples, settings["pairs"])
    switches = mode_switches(magnet)
    rhat, ess = diagnostics(magnet)
    agreement_rhat, agreement_ess = diagnostics(matches)
    counts = (run.samples > 0).sum(axis=-1).ravel()
    pmf = np.bincount(counts, minlength=len(model.fields) + 1) / counts.size
    return dict(
        positive=(run.samples > 0).mean(axis=(0, 1)),
        match=float(matches.mean()),
        pmf=pmf,
        traces=np.stack((magnet, matches)),
        scores={
            "seconds": seconds,
            "proposals": int(run.proposed.sum()),
            "accepted": int(run.accepted.sum()),
            "acceptance": run.acceptance_rate,
            "switches": int(switches.sum()),
            "rhat": rhat,
            "ess": ess,
            "agreement_rhat": agreement_rhat,
            "agreement_ess": agreement_ess,
        },
        extra={
            "flip_probability": probability,
            "switches": switches.tolist(),
            "proposed": run.proposed.tolist(),
            "accepted": run.accepted.tolist(),
        },
    )


def _grid_runs(model, fields, coupling, seeds, settings):
    pairs = settings["pairs"]
    exact = model.exact_stats(pairs)

    def record(
        algorithm,
        positive,
        match,
        pmf,
        scores,
        *,
        start=None,
        seed=None,
        extra=None,
        traces=None,
    ):
        error = abs(positive - exact.positive)
        scores.update(
            mean_positive=float(positive.mean()),
            mae=float(error.mean()),
            max_error=float(error.max()),
            agreement=match,
            agreement_error=None if match is None else abs(match - exact.agreement),
            mean_magnetization=float(2 * positive.mean() - 1),
            magnetization_tv=None
            if pmf is None
            else float(abs(pmf - exact.magnetization).sum() / 2),
        )
        details = dict(
            fields=fields,
            coupling=coupling,
            algorithm=algorithm,
            start=start,
            positive=positive.tolist(),
            magnetization=None if pmf is None else pmf.tolist(),
        )
        if extra:
            details.update(extra)
        if traces is not None:
            details["trace_key"] = f"{fields}_{coupling:.2f}_{algorithm}_{start}_{seed}"
        name = ising_label(fields, coupling, algorithm, start)
        return Record("ising", name, seed, scores, details, traces)

    yield record(
        "Exact", exact.positive, exact.agreement, exact.magnetization, {"log_z": exact.log_z}
    )
    bp = model.propagate(**settings["bp"])
    # The BP solver exposes only node beliefs. Pair and joint statistics are unavailable.
    yield record(
        "BP",
        bp.positive,
        None,
        None,
        {
            "converged": int(bp.converged),
            "iterations": len(bp.residuals),
            "residual": float(bp.residuals[-1]),
        },
    )
    for start in settings["mean_starts"]:
        fit = mean_field(model, start, **settings["mean_field"])
        yield record(
            "MF",
            fit.positive,
            product_agreement(fit.means, pairs),
            product_magnetization(fit.means),
            {
                "iterations": len(fit.changes),
                "converged": int(fit.converged),
                "max_change": float(fit.changes[-1]),
                "elbo": float(fit.elbo[-1]),
                "reverse_kl": float(exact.log_z - fit.elbo[-1]),
            },
            start=start,
            extra={
                "reason": fit.reason,
                "elbo": fit.elbo.tolist(),
                "changes": fit.changes.tolist(),
            },
        )
    for seed in seeds:
        for start in settings["chain_starts"]:
            for method, prob in [("Gibbs", 0), ("Flip", settings["flip_probability"])]:
                summary = _chain_summary(model, settings, seed, start, prob)
                yield record(method, start=start, seed=seed, **summary)


def ising_runs(seeds, quick, flip_probability=DEFAULT_FLIP):
    """Compare single-site and joint predictions on the same eight targets."""
    settings = ising_settings(quick, flip_probability)
    for coupling in settings["couplings"]:
        zero = grid(np.zeros((3, 3)), coupling)
        yield from _grid_runs(zero, "zero", coupling, seeds, settings)
        yield from _grid_runs(small_grid(coupling), "original", coupling, seeds, settings)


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


def benchmark(study, seeds, quick=False, *, flip_probability=DEFAULT_FLIP):
    functions = {"graphs": graph_runs, "series": series_runs, "tracking": tracking_runs}
    if study not in (*functions, "all", "digits", "ising"):
        raise ValueError("Unknown study")
    for name, run in functions.items():
        if study in ("all", name):
            yield from run(seeds, quick)
    if study in ("all", "digits"):
        yield from digit_runs()
    if study in ("all", "ising"):
        yield from ising_runs(seeds, quick, flip_probability)
