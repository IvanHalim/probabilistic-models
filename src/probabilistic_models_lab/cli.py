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
from .experiments import benchmark

TITLES = {
    "graphs": "Grid marginals",
    "series": "Predicting latency",
    "tracking": "Tracking position",
    "digits": "Digit probabilities",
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


def report(groups, seeds, quick):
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
    cols = min(2, len(groups))
    rows = (len(groups) + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(5.9 * cols, 3.7 * rows), squeeze=False, layout="constrained"
    )
    for ax, (name, methods) in zip(axes.flat, groups.items(), strict=True):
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
                yscale="log",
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
    parser.add_argument("--seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--quick", action="store_true", help="Shorten stochastic experiments")
    parser.add_argument("--output", type=Path, help="New or empty report directory")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Choose distinct, nonnegative seeds")
    out = args.output or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Choose an empty or new --output folder")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with threadpool_limits(limits=1):
        for row in benchmark(args.study, args.seeds, args.quick):
            print(
                row.study,
                row.method,
                row.seed if row.seed is not None else "fixed",
                " ".join(f"{k}={v:.5f}" for k, v in row.scores.items()),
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
    (out / "README.md").write_text(report(groups, args.seeds, args.quick), encoding="utf-8")
    print(f"Saved report in {out}")
