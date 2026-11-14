import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reference_e2e  # noqa: E402


def test_reference_run_offline(tmp_path):
    point = reference_e2e.main(
        ["--data", "toy", "--judge", "fake-first", "--n-boot", "50", "--out", str(tmp_path)]
    )
    assert point["B_pos"] == 1.0 and point["A"] == 0.5
    for name in ("config.json", "presentations.parquet", "metrics.json"):
        assert (tmp_path / name).is_file()
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["greedy"]["n_pairs"] == 6


def test_oracle_judge_is_perfect(tmp_path):
    point = reference_e2e.main(
        ["--data", "toy", "--judge", "fake-oracle", "--n-boot", "20", "--out", str(tmp_path)]
    )
    assert point["A"] == 1.0 and point["SwapCons"] == 1.0 and point["B_pos"] == 0.0


@pytest.mark.parametrize("bad", ["fake-nonsense"])
def test_unknown_fake_judge(tmp_path, bad):
    with pytest.raises(ValueError):
        reference_e2e.main(["--judge", bad, "--out", str(tmp_path)])
