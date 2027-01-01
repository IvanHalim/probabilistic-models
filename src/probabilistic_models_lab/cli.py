"""Compare probabilistic inference methods on CPU and save a self-contained report."""

import argparse
import csv
import json
import platform
from collections import defaultdict
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import __version__
from .experiments import DEFAULT_FLIP, benchmark, ising_settings
from .ising_report import ising_report, plot_ising, plot_traces

TITLES = {
    "graphs": "Grid marginals",
    "series": "Predicting latency",
    "tracking": "Tracking position",
    "digits": "Digit probabilities",
    "ising": "Ising marginals and dependence",
}
NOTES = {
    "graphs": "Mean and maximum absolute differences from exact enumeration across nine nodes. "
    "The suffix gives the coupling. The convergence flag refers only to message residuals.",
    "series": "Negative log likelihood per held-out symbol in nats. The known HMM also reports "
    "state accuracy online and after smoothing. Only the latter uses future observations.",
    "tracking": "Position RMSE uses simulated truth. Filter RMSE compares particle means with the "
    "exact online Kalman mean. RTS uses future data, so it is an offline comparison.",
    "digits": "NB assumes conditional independence. TAN adds a tree. Scaled models use validation "
    "temperature scaling. Masked inputs omit two central columns. Brier scores sum across classes.",
}


def group(records):
    result = {}
    for record in records:
        values = result.setdefault(record.study, {}).setdefault(
            record.method, defaultdict(list)
        )
        for key, value in record.scores.items():
            values[key].append(value)
    return result


def report(groups, seeds, quick, *, flip_probability=DEFAULT_FLIP):
    lines = [
        "# Inference experiments",
        "",
        "Short smoke run. Use full budgets to draw conclusions."
        if quick
        else "Full experiment budgets.",
        "",
        f"Requested seeds were {', '.join(map(str, seeds))}. "
        "Repeated entries show the mean ± sample standard deviation. Deterministic fits appear once. "
        "Accuracy and probabilities use a 0–1 scale. Smaller errors and log losses are better.",
        "",
        "![Study comparisons](comparison.png)",
        "",
    ]
    for name, methods in groups.items():
        if name == "ising":
            lines.extend(ising_report(methods, seeds, ising_settings(quick, flip_probability)))
            continue
        keys = list(dict.fromkeys(k for metrics in methods.values() for k in metrics))
        lines.extend(
            [
                f"## {TITLES[name]}",
                "",
                NOTES[name],
                "",
                "| Method | " + " | ".join(keys) + " |",
                "|---|" + "---:|" * len(keys),
            ]
        )
        for method, metrics in methods.items():
            cells = [method]
            for key in keys:
                x = metrics.get(key, [])
                if not x:
                    cells.append("—")
                elif len(x) == 1:
                    cells.append(f"{x[0]:.5f}" if isinstance(x[0], float) else str(x[0]))
                else:
                    cells.append(f"{np.mean(x):.5f} ± {np.std(x, ddof=1):.5f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["[Raw metrics](metrics.csv) · [Run metadata and records](results.json)", ""])
    return "\n".join(lines)


def plot(groups, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .plots import BLUE, ORANGE, TEAL, VIOLET, style

    style()
    # The Ising comparison uses two adjacent panels, one for each set of fields.
    single = [(name, methods) for name, methods in groups.items() if name != "ising"]
    count = len(single) + (2 if "ising" in groups else 0)
    cols = min(2, count)
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(5.9 * cols, 3.7 * rows), squeeze=False, layout="constrained"
    )
    if "ising" in groups:
        plot_ising(axes.flat[len(single) : count], groups["ising"])
    for unused in axes.flat[count:]:
        unused.set_visible(False)
    for ax, (name, methods) in zip(axes.flat[: len(single)], single, strict=True):
        ax.set_title(TITLES[name], loc="left")
        ax.grid(axis="y")
        if name == "graphs":
            for label, color, marker in [("BP", ORANGE, "o"), ("Gibbs", TEAL, "s")]:
                items = [
                    (float(k.split()[1]), np.mean(v["mae"]))
                    for k, v in methods.items()
                    if k.startswith(label)
                ]
                xs, ys = zip(*items, strict=True)
                ax.plot(xs, ys, marker=marker, label=label, c=color, lw=2)
            ax.set(
                xticks=xs,
                xlabel="Neighbor coupling J",
                ylabel="Mean absolute error",
                yscale="log"
                if all(v > 0 for m in methods.values() for v in m["mae"])
                else "linear",
            )
            ax.legend()
        elif name == "digits":
            x = np.arange(len(methods))
            for offset, metric, label, color in [
                (-0.17, "log_loss", "Complete", BLUE),
                (0.17, "masked_log_loss", "Missing pixels", ORANGE),
            ]:
                ax.bar(
                    x + offset,
                    [np.mean(v[metric]) for v in methods.values()],
                    width=0.34,
                    color=color,
                    label=label,
                )
            ax.set(xticks=x, xticklabels=list(methods), ylabel="Log loss (nats per digit)")
            ax.legend()
        else:
            track = name == "tracking"
            metric = "filter_rmse" if track else "nll"
            items = {k: v[metric] for k, v in methods.items() if metric in v}
            for i, values in enumerate(items.values()):
                ax.bar(i, np.mean(values), width=0.6, color=[BLUE, TEAL, VIOLET][i], alpha=0.88)
                offsets = (
                    np.linspace(-0.105, 0.105, len(values)) if len(values) > 1 else np.zeros(1)
                )
                ax.scatter(
                    i + offsets, values, s=24, color="#142839", edgecolor="white", zorder=3
                )
            ax.set(
                xticks=np.arange(len(items)),
                xticklabels=list(items),
                ylabel="RMSE vs Kalman mean" if track else "Log loss (nats per symbol)",
            )
            if track:
                ax.set_xlabel("Particle budget")
    fig.savefig(path, dpi=145, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", *TITLES], default="all", nargs="?")
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="Default 7, or 7 19 41 for full all/ising"
    )
    parser.add_argument("--quick", action="store_true", help="Shorten stochastic experiments")
    parser.add_argument(
        "--flip-probability",
        type=float,
        help=f"Chance of a global proposal after each sweep in ising (default {DEFAULT_FLIP})",
    )
    parser.add_argument("--output", type=Path, help="New or empty report directory")
    args = parser.parse_args(argv)
    if args.seeds is None:
        args.seeds = [7, 19, 41] if args.study in ("all", "ising") and not args.quick else [7]
    if args.flip_probability is None:
        args.flip_probability = DEFAULT_FLIP
    elif args.study not in ("all", "ising") or not 0 <= args.flip_probability <= 1:
        parser.error("Use --flip-probability in [0, 1] with ising or all")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Choose distinct, nonnegative seeds")
    out = args.output or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose an empty or new --output folder")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with threadpool_limits(limits=1):
        for row in benchmark(
            args.study, args.seeds, args.quick, flip_probability=args.flip_probability
        ):
            print(
                row.study,
                row.method,
                row.seed if row.seed is not None else "fixed",
                " ".join(
                    f"{k}={v:.5f}" if v is not None else f"{k}=—" for k, v in row.scores.items()
                ),
                flush=True,
            )
            records.append(row)
    meta = {
        "lab_version": __version__,
        "python": platform.python_version(),
        "study": args.study,
        "seeds": args.seeds,
        "quick": args.quick,
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "matplotlib")},
        "records": [r.as_dict() for r in records],
    }
    if args.study in ("all", "ising"):
        meta["ising_settings"] = ising_settings(args.quick, args.flip_probability)
        traces = {r.details["trace_key"]: r.traces for r in records if r.traces is not None}
        np.savez_compressed(out / "traces.npz", **traces)
    (out / "results.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["study", "method", "seed", "metric", "value"])
        for r in records:
            for k, v in r.scores.items():
                writer.writerow([r.study, r.method, r.seed, k, v])
    groups = group(records)
    plot(groups, out / "comparison.png")
    if "ising" in groups:
        plot_traces(records, args.seeds[0], out / "traces.png")
    markdown = report(groups, args.seeds, args.quick, flip_probability=args.flip_probability)
    (out / "README.md").write_text(markdown, encoding="utf-8")
    print(f"Saved report in {out}")
