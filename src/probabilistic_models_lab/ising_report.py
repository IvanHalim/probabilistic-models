"""Focused views of the Ising study for the CLI report."""

import numpy as np

from .experiments import CHAIN_STARTS, COUPLINGS, MF_STARTS, ising_label


def _cell(values, precision):
    if not values or all(v is None for v in values):
        return "—"
    defined = [v for v in values if v is not None]
    summary = f"{np.mean(defined):.{precision}f}"
    if len(defined) > 1:
        summary += f" ± {np.std(defined, ddof=1):.{precision}f}"
    if len(defined) < len(values):
        summary += f" ({len(defined)}/{len(values)} defined)"
    return summary


def ising_report(methods, seeds, settings):
    j = max(COUPLINGS)
    exact = methods[ising_label("zero", j, "Exact")]["agreement"][0]
    product = methods[ising_label("zero", j, "MF", 0.0)]["agreement"][0]
    lines = [
        "## Can all nine marginals be right while the joint distribution is wrong?",
        "",
        f"**Predict first.** With zero fields and J = {j}, each spin is positive half the time. "
        "How often do neighbors agree?",
        "",
        f"Enumeration gives **{exact:.2%}** across the 12 edges. Mean field (MF) started at "
        f"zero stays there and gives **{product:.2%}**. Reversing all spins preserves the "
        "weight, so each site is fair. Positive coupling rewards alignment in both orientations.",
        "",
        f"### Strongest coupling (J = {j})",
        "",
        "MAE averages absolute errors over sites. TV compares the full magnetization "
        "distribution by total variation distance. Smaller is better for each. "
        "Dashes mark unavailable values. BP supplies only node beliefs.",
        "",
        "| Fields | Method (start) | Mean P(+) | MAE | Agreement | Absolute agreement error | TV | ELBO |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    chains = [(method, start) for start in CHAIN_STARTS for method in ("Gibbs", "Flip")]
    fits = [("Exact", None), ("BP", None), *(("MF", m) for m in MF_STARTS)]
    keys = ("mean_positive", "mae", "agreement", "agreement_error", "magnetization_tv", "elbo")
    for fields in settings["fields"]:
        for algorithm, start in fits + chains:
            metrics = methods[ising_label(fields, j, algorithm, start)]
            label = algorithm if start is None else f"{algorithm} ({start})"
            cells = [_cell(metrics.get(k), 4) for k in keys]
            lines.append(f"| {fields} | {label} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "### What moved?",
            "",
            f"Each run uses four independent chains, {settings['burn']} warm-up and "
            f"{settings['draws']:,} retained sweeps per chain. Positive starts all four at +1. "
            "Dispersed starts two at each sign. Reusing the same streams across starts lets "
            "trajectories coincide during warm-up, which can give identical retained estimates.",
            "",
            f"Flip proposes a global reversal with probability {settings['flip_probability']:g} "
            "after each Gibbs sweep. Each attempt adds a field dot product and possibly a "
            "sign reversal. Proposal counts, acceptance and sampling time include warm-up. Switches count "
            "retained sign changes across the four chains.",
            "",
            "A reversal changes magnetization (M) and leaves agreement (A) unchanged. "
            "Compare their effective sample sizes (ESS) separately and check errors above. "
            "Split R-hat and ESS are unavailable without within-half variation or with "
            "fewer than two chains or four draws.",
            "",
            "| Fields | Sampler (start) | Switches | Proposals | Acceptance | R-hat (M) | ESS (M) | ESS (A) | Seconds |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    stats = {
        "switches": 1,
        "proposals": 1,
        "acceptance": 3,
        "rhat": 3,
        "ess": 1,
        "agreement_ess": 1,
        "seconds": 3,
    }
    for fields in settings["fields"]:
        for algorithm, start in chains:
            metrics = methods[ising_label(fields, j, algorithm, start)]
            cells = [_cell(metrics.get(k), precision) for k, precision in stats.items()]
            lines.append(f"| {fields} | {algorithm} ({start}) | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            f"![Zero-field chains from positive starts for seed {seeds[0]}](traces.png)",
            "",
            "The [retained traces](traces.npz) include both statistics for every chain. "
            "Use each record’s `details.trace_key` in results.json to select an array. "
            "The raw files cover both grids, every coupling and every initialization.",
            "",
        ]
    )
    return lines


def plot_ising(axes, methods):
    from .plots import BLUE, ORANGE, TEAL, VIOLET

    for ax, fields, metric, title, ylabel in [
        (axes[0], "zero", "agreement", "Zero fields", "Neighbor agreement"),
        (axes[1], "original", "mae", "Original fields", "Mean absolute site error"),
    ]:
        reference = ("Exact", None) if fields == "zero" else ("BP", None)
        for (name, start), color, marker in [
            (reference, BLUE, "o"),
            (("MF", 0.0), ORANGE, "s"),
            (("Gibbs", "dispersed"), VIOLET, "^"),
            (("Flip", "dispersed"), TEAL, "x"),
        ]:
            y = [
                np.mean(methods[ising_label(fields, j, name, start)][metric]) for j in COUPLINGS
            ]
            label = name if start is None else f"{name} ({start})"
            ax.plot(COUPLINGS, y, label=label, color=color, marker=marker, lw=1.8)
        ax.set_title(title, loc="left")
        ax.set(xticks=COUPLINGS, xlabel="Neighbor coupling J", ylabel=ylabel)
        ax.grid(axis="y")
        ax.legend(fontsize=9)


def plot_traces(records, seed, path):
    import matplotlib.pyplot as plt

    from .plots import INK

    j = max(COUPLINGS)
    runs = {r.method: r for r in records if r.study == "ising" and r.seed in (None, seed)}
    target = runs[ising_label("zero", j, "Exact")].scores["agreement"]
    fig, axes = plt.subplots(
        5,
        2,
        figsize=(11, 6.6),
        sharex=True,
        sharey="row",
        height_ratios=[1, 1, 1, 1, 2],
        layout="constrained",
    )
    fig.suptitle(
        f"Zero fields  ·  J = {j}  ·  all-positive starts  ·  seed {seed}", weight="bold"
    )
    for column, method in enumerate(("Gibbs", "Flip")):
        magnet, matches = runs[ising_label("zero", j, method, "positive")].traces
        x = np.arange(1, magnet.shape[1] + 1)
        axes[0, column].set_title("Gibbs" if column == 0 else "Gibbs + global proposals")
        last = axes[-1, column]
        for c, (m, a) in enumerate(zip(magnet, matches, strict=True)):
            ax = axes[c, column]
            ax.plot(x, m, color=f"C{c}", lw=0.85)
            ax.set(ylim=(-1.15, 1.15), yticks=[-1, 1], ylabel=f"M · {c + 1}", xmargin=0)
            last.plot(x, np.cumsum(a) / x, color=f"C{c}", lw=1)
        last.axhline(target, color=INK, ls="--", lw=1.3, label="Exact")
        last.set(xlabel="Retained sweep", ylabel="Running agreement")
        last.legend(loc="lower right")
    fig.savefig(path, dpi=145, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
