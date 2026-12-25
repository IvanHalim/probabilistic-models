import csv
import json

import pytest

from probabilistic_models_lab.cli import main


def test_quick_end_to_end(tmp_path):
    main(["all", "--quick", "--output", str(tmp_path)])
    report = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "Short smoke run" in report
    assert (tmp_path / "comparison.png").read_bytes().startswith(bytes.fromhex("89504e47"))
    data = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert data["quick"] and data["seeds"] == [7]
    assert len(data["records"]) == 18
    expected = {
        (r["study"], r["method"], k): v for r in data["records"] for k, v in r["scores"].items()
    }
    with (tmp_path / "metrics.csv").open(encoding="utf-8") as file:
        actual = {
            (r["study"], r["method"], r["metric"]): float(r["value"])
            for r in csv.DictReader(file)
        }
    assert actual == expected


@pytest.mark.parametrize("args", [["--seeds", "7", "7"], ["--seeds", "-1"], ["unknown"]])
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
