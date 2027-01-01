import csv
import json
from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_allclose

from probabilistic_models_lab.cli import main


def test_quick_end_to_end(tmp_path):
    main(["all", "--quick", "--output", str(tmp_path)])
    report = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "Short smoke run" in report
    assert (tmp_path / "comparison.png").read_bytes().startswith(bytes.fromhex("89504e47"))
    data = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert data["quick"] and data["seeds"] == [7]
    # Keep all 18 original rows. Each new target has 5 fixed fits and 4 runs per seed.
    assert Counter(r["study"] for r in data["records"]) == {
        "graphs": 6,
        "series": 3,
        "tracking": 5,
        "digits": 4,
        "ising": 8 * (5 + 4),
    }
    assert (tmp_path / "traces.png").read_bytes().startswith(bytes.fromhex("89504e47"))
    assert "95.21%" in report and "50.00%" in report
    settings = data["ising_settings"]
    assert settings["couplings"] == [0, 0.25, 0.5, 0.85]
    assert settings["burn"] == 30 and settings["draws"] == 100
    assert len(settings["pairs"]) == 12
    rows = [r for r in data["records"] if r["study"] == "ising"]
    assert len({r["method"] for r in rows}) == len(rows)
    with np.load(tmp_path / "traces.npz") as traces:
        assert len(traces.files) == 8 * 4
        for r in rows:
            details, scores = r["details"], r["scores"]
            assert len(details["positive"]) == 9
            if details["algorithm"] == "BP":
                assert scores["agreement"] is None and details["magnetization"] is None
                continue
            assert len(details["magnetization"]) == 10
            assert_allclose(sum(details["magnetization"]), 1)
            if details["algorithm"] == "MF":
                assert len(details["elbo"]) == len(details["changes"]) + 1
                assert details["reason"] == "tolerance"
            if r["seed"] is not None:
                m, a = traces[details["trace_key"]]
                assert m.shape == a.shape == (4, settings["draws"])
                assert_allclose(a.mean(), scores["agreement"])
                assert_allclose(m.mean(), scores["mean_magnetization"], atol=1e-15)
                assert sum(details["switches"]) == scores["switches"]
                assert sum(details["proposed"]) == scores["proposals"]
                assert sum(details["accepted"]) == scores["accepted"]
    expected = {
        (r["study"], r["method"], r["seed"], k): v
        for r in data["records"]
        for k, v in r["scores"].items()
    }
    with (tmp_path / "metrics.csv").open(encoding="utf-8") as file:
        actual = {
            (
                r["study"],
                r["method"],
                int(r["seed"]) if r["seed"] else None,
                r["metric"],
            ): float(r["value"]) if r["value"] else None
            for r in csv.DictReader(file)
        }
    assert actual == expected


def test_ising_full_defaults_and_unavailable_diagnostics(tmp_path, monkeypatch):
    # A deliberately tiny synthetic run exercises the full reporting path cheaply.
    from probabilistic_models_lab import experiments
    from probabilistic_models_lab.mixing import Chains

    def frozen_chains(model, draws, burn, seed, initial, flip_probability):
        assert (draws, burn, flip_probability) == (1200, 250, 0)
        samples = np.repeat(np.array(initial)[:, None, :], 3, axis=1)
        return Chains(samples, np.zeros(4, int), np.zeros(4, int))

    monkeypatch.setattr(experiments, "sample_chains", frozen_chains)
    main(["ising", "--output", str(tmp_path), "--flip-probability", "0"])
    raw = (tmp_path / "results.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    data = json.loads(raw)
    assert not data["quick"] and data["seeds"] == [7, 19, 41]
    assert data["ising_settings"]["flip_probability"] == 0
    assert len(data["records"]) == 8 * (5 + 4 * 3)
    counts = Counter(r["seed"] for r in data["records"])
    assert counts == {None: 40, 7: 32, 19: 32, 41: 32}
    for row in data["records"]:
        if row["seed"] is not None:
            assert all(row["scores"][k] is None for k in ("acceptance", "rhat", "ess"))
    assert "—" in (tmp_path / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "args",
    [
        ["--seeds", "7", "7"],
        ["--seeds", "-1"],
        ["unknown"],
        ["ising", "--flip-probability", "nan"],
        ["graphs", "--flip-probability", "0.7"],
    ],
)
def test_bad_args(args, tmp_path):
    with pytest.raises(SystemExit, match="2"):
        main([*args, "--output", str(tmp_path)])
    assert not any(tmp_path.iterdir())


def test_protect_existing_report(tmp_path):
    original = tmp_path / "README.md"
    original.write_text("original")
    with pytest.raises(SystemExit, match="2"):
        main(["--output", str(tmp_path)])
    assert original.read_text() == "original"
