"""Offline E3 integration checks; requires the e3_training_tables builders and the shared src.

Run in a dependency snapshot or an integrated checkout; no network or model downloads.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import eval_e3 as evaluator
import run_formal as sweep
import train_e3 as entry


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        entry,
        "provenance",
        lambda: {
            "git_sha": "fixture",
            "git_dirty": False,
            "entry_sha256": entry.sha256(Path(entry.__file__)),
        },
    )
    monkeypatch.setattr(evaluator, "provenance", entry.provenance)
    pair_rows, table_rows, teacher_rows = [], [], []
    for i in range(30):
        pair = {
            "pair_id": f"p{i:02}",
            "prompt_id": f"q{i // 2}",
            "prompt": f"Question {i}",
            "response_x": "x" * (10 + (7 * i) % 30),
            "response_y": "y" * 5,
            "human_label": "X",
            "split": "train",
        }
        pair_rows.append(pair)
        p = 0.55 + 0.4 * i / 29
        for order in ("XY", "YX"):
            probs = np.array([p, 0.8 * (1 - p), 0.2 * (1 - p)])
            if order == "YX" and i % 3:
                probs = probs[[1, 0, 2]]
            slot = ["FIRST", "SECOND", "TIE"][probs.argmax()]
            row = {k: v for k, v in pair.items() if k != "split"}
            row.update(order=order, target_probs=np.eye(3)[probs.argmax()], tau=1.0, treated=False)
            table_rows.append(row)
            teacher_rows.append(
                {
                    "pair_id": pair["pair_id"],
                    "prompt_id": pair["prompt_id"],
                    "order": order,
                    "lp_a": np.log(probs[0]),
                    "lp_b": np.log(probs[1]),
                    "lp_c": np.log(probs[2]),
                    "constrained_slot": slot,
                }
            )
    # Three held-out splits, including a human TIE in OOD.
    for split in ("val", "test", "ood"):
        for i in range(3):
            pair_rows.append(
                {
                    **pair_rows[i],
                    "pair_id": f"{split}{i}",
                    "prompt_id": f"{split}-q{i}",
                    "split": split,
                    "human_label": "TIE" if split == "ood" and i == 0 else "X",
                }
            )
    Path("data/teacher_v1").mkdir(parents=True)
    pd.DataFrame(pair_rows).to_parquet("data/pairs_v1.parquet")
    pd.DataFrame(teacher_rows).to_parquet("data/teacher_v1/train.parquet")
    table = pd.DataFrame(table_rows)
    for seed in range(3):
        dest = Path(f"runs/e1/text__s{seed}")
        dest.mkdir(parents=True)
        table.drop(columns=["response_x", "response_y"]).to_parquet(dest / "train_table.parquet")
    return tmp_path


def prepare(condition, seed=0):
    entry.main(["--condition", condition, "--seed", str(seed), "--n-pairs", "30", "--prepare-only"])
    return Path(f"data/e3_tables/{condition}__s{seed}.parquet")


@pytest.mark.parametrize("condition", entry.CONDITIONS)
def test_real_builders_export_all_conditions_with_verified_targets(inputs, condition):
    path = prepare(condition)
    table = pd.read_parquet(path)
    manifest = json.loads(path.with_suffix(".json").read_text())
    assert manifest["table_sha256"] == entry.sha256(path)
    assert manifest["condition"] == condition and manifest["pool_n_pairs"] == 30
    assert len(table) == (60 if condition.startswith(("soft", "swapavg")) else 40)
    assert {"response_x", "response_y"} <= set(table)
    assert len(manifest["inputs"]) == (
        5 if condition.startswith(("soft", "strat-", "swapavg")) else 4
    )
    if condition in ("swapfilter", "swapavg-hard"):
        assert manifest["label_B_pos"] == 0 and manifest["label_F_flip"] == 0
    if condition.startswith("swapavg-"):  # soft: an exact p_x = p_y draw has no meaningful argmax
        assert manifest["label_expected_B_pos"] == pytest.approx(0, abs=1e-12)
    if condition.startswith("strat-"):
        assert all(s["swap"] == s["selected"] for s in manifest["strata"])
    with pytest.raises(SystemExit):
        prepare(condition)  # no export overwrite
    entry.main(
        [
            "--condition",
            condition,
            "--seed",
            "0",
            "--n-pairs",
            "30",
            "--prepare-only",
            "--skip-prepared",
        ]
    )


def test_swapavg_averages_by_content_and_breaks_draws_as_tie(inputs):
    from training_table import build_soft_table, build_swapavg_table, load_text_pool

    pool = load_text_pool(
        pd.read_parquet("data/pairs_v1.parquet"), 30,
        [f"runs/e1/text__s{s}/train_table.parquet" for s in range(3)],
    )
    teacher = pd.read_parquet("data/teacher_v1/train.parquet")
    for (pid, order), probs, slot in (  # p01: FIRST in both orders, 0.9 for x then 0.6 for y
        (("p01", "XY"), [0.9, 0.1, 1e-12], "FIRST"),
        (("p01", "YX"), [0.6, 0.4, 1e-12], "FIRST"),
    ):
        row = teacher["pair_id"].eq(pid) & teacher["order"].eq(order)
        teacher.loc[row, ["lp_a", "lp_b", "lp_c"]] = np.log(probs)
        teacher.loc[row, "constrained_slot"] = slot
        pool_row = pool["pair_id"].eq(pid) & pool["order"].eq(order)
        pool.loc[pool_row, "target_probs"] = pd.Series(
            [np.array([1.0, 0.0, 0.0])], index=pool.index[pool_row]
        )
    soft = build_swapavg_table(pool, teacher, hard=False).set_index(["pair_id", "order"])
    np.testing.assert_allclose(soft.loc[("p01", "XY"), "target_probs"], [0.65, 0.35, 0], atol=1e-9)
    np.testing.assert_allclose(soft.loc[("p01", "YX"), "target_probs"], [0.35, 0.65, 0], atol=1e-9)
    hard = build_swapavg_table(pool, teacher, hard=True).set_index(["pair_id", "order"])
    assert list(hard.loc[("p01", "XY"), "target_probs"]) == [1, 0, 0]
    assert list(hard.loc[("p01", "YX"), "target_probs"]) == [0, 1, 0]
    # p00 gives the same slot probabilities in both orders: p_x = p_y, so TIE in both orders.
    assert all(list(hard.loc[("p00", o), "target_probs"]) == [0, 0, 1] for o in ("XY", "YX"))
    base = build_soft_table(pool, teacher, 1.0)
    assert soft.reset_index()[["pair_id", "order"]].equals(base[["pair_id", "order"]])


def test_within_confidence_measures_certainty_without_content_averaging(inputs):
    from confidence import teacher_confidence
    from training_table import load_text_pool

    pool = load_text_pool(
        pd.read_parquet("data/pairs_v1.parquet"), 30,
        [f"runs/e1/text__s{s}/train_table.parquet" for s in range(3)],
    )
    teacher = pd.read_parquet("data/teacher_v1/train.parquet")
    strata, cuts = entry.within_order_difficulty_strata(pool, teacher)
    indexed = strata.set_index("pair_id")
    expected = np.array([0.55 + 0.4 * i / 29 for i in range(30)])
    np.testing.assert_allclose(indexed["conf"], expected)
    old = teacher_confidence(teacher).set_index("pair_id")
    # p00 confidently picks FIRST in both orders; only the old measure penalizes it.
    assert indexed.loc["p00", "conf"] == pytest.approx(0.55)
    assert old.loc["p00", "conf"] == pytest.approx(0.455)
    assert not indexed.loc["p00", "teacher_swap_consistent"]
    assert indexed.loc["p01", "teacher_swap_consistent"]
    np.testing.assert_allclose(cuts["conf_quintile_cuts"], np.quantile(expected, [.2, .4, .6, .8]))
    shuffled, shuffled_cuts = entry.within_order_difficulty_strata(
        pool.sample(frac=1, random_state=1), teacher.sample(frac=1, random_state=2)
    )
    pd.testing.assert_frame_equal(strata, shuffled)
    assert cuts == shuffled_cuts
    for malformed in (
        teacher.iloc[1:],
        pd.concat([teacher, teacher.iloc[:1]]),
        teacher.assign(lp_a=np.nan),
        teacher.assign(constrained_slot="TIE"),
    ):
        with pytest.raises(ValueError):
            entry.within_order_difficulty_strata(pool, malformed)


def test_within_confidence_keeps_tie_pairs_and_rejects_degenerate_bins(inputs):
    from training_table import load_text_pool

    pool = load_text_pool(
        pd.read_parquet("data/pairs_v1.parquet"), 30,
        [f"runs/e1/text__s{s}/train_table.parquet" for s in range(3)],
    )
    teacher = pd.read_parquet("data/teacher_v1/train.parquet")
    mask = teacher["pair_id"].eq("p29")
    teacher.loc[mask, ["lp_a", "lp_b", "lp_c"]] = np.log([.02, .03, .95])
    teacher.loc[mask, "constrained_slot"] = "TIE"
    pool.loc[pool["pair_id"].eq("p29"), "target_probs"] = pd.Series(
        [np.array([0., 0., 1.])] * 2, index=pool.index[pool["pair_id"].eq("p29")]
    )
    strata, _ = entry.within_order_difficulty_strata(pool, teacher)
    tie = strata.set_index("pair_id").loc["p29"]
    assert len(strata) == 30
    assert tie["conf"] == pytest.approx(.95)
    assert not tie["teacher_swap_consistent"]
    # Saturated/tied confidences must not silently change the stratification scheme.
    teacher[["lp_a", "lp_b", "lp_c"]] = np.log([.02, .03, .95])
    teacher["constrained_slot"] = "TIE"
    pool["target_probs"] = [np.array([0., 0., 1.])] * len(pool)
    with pytest.raises(ValueError, match="degenerate quantile"):
        entry.within_order_difficulty_strata(pool, teacher)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_within_subset_preserves_original_labels_and_records_diagnostics(inputs, seed):
    path = prepare("strat-within-swapsize", seed)
    selected = pd.read_parquet(path)
    manifest = json.loads(path.with_suffix(".json").read_text())
    source = pd.read_parquet("runs/e1/text__s0/train_table.parquet")
    keys = ["pair_id", "order"]
    expected = source.loc[source["pair_id"].isin(selected["pair_id"])].sort_values(keys)
    np.testing.assert_array_equal(np.stack(selected["target_probs"]), np.stack(expected["target_probs"]))
    assert manifest["confidence_method"] == "mean_per_order_max_t1"
    assert manifest["candidate_pool"] == "full_text_pool_including_ties"
    d = manifest["selection_diagnostics"]
    assert d["pool"]["n_pairs"] == 30
    assert d["selected"]["n_pairs"] == d["swapfilter"]["n_pairs"] == 20
    assert d["selected"]["swap_consistent_fraction"] == pytest.approx(
        manifest["overlap_with_swapfilter"] / 20
    )
    assert all(s["swap"] == s["selected"] for s in manifest["strata"])


def test_reject_wrong_seed_tampered_table_and_missing_order(inputs):
    path = prepare("soft-t2")
    with pytest.raises(SystemExit):
        entry.main(["--condition", "soft-t2", "--seed", "1", "--train-table", str(path)])
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(SystemExit):
        entry.main(["--condition", "soft-t2", "--seed", "0", "--train-table", str(path)])
    table = pd.read_parquet("runs/e1/text__s0/train_table.parquet")
    table = table.assign(response_x="x", response_y="y")
    with pytest.raises(ValueError, match="both orders"):
        entry.validate(table.iloc[1:], 1.0)


@pytest.fixture
def tiny_trainer(inputs, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from posbias import train as trainer

    # Use the repository's existing offline random-model fixture, not a downloaded checkpoint.
    fixture_file = Path(__file__).resolve().parents[2] / "tests/test_hf_judge.py"
    spec = importlib.util.spec_from_file_location("e3_tiny_fixture", fixture_file)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    model, tokenizer = fixture._tiny()
    base = inputs / "tiny-base"
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    monkeypatch.setattr(trainer, "STUDENT", str(base))

    def build(seed):
        base_model = AutoModelForCausalLM.from_pretrained(base)
        return trainer.add_lora(base_model, seed), AutoTokenizer.from_pretrained(base)

    monkeypatch.setattr(trainer, "build_model", build)
    return trainer


@pytest.mark.parametrize("condition", ["soft-t2", "swapfilter", "swapavg-soft", "swapavg-hard"])
def test_tiny_train_resume_reload_and_all_eval_splits(inputs, tiny_trainer, condition):
    from safetensors.torch import load_file

    path = prepare(condition)
    common = [
        "--condition",
        condition,
        "--seed",
        "0",
        "--train-table",
        str(path),
        "--steps",
        "4",
        "--effective-batch",
        "4",
        "--micro-batch",
        "2",
    ]
    entry.main(common + ["--runs-root", "runs/full"])
    entry.main(common + ["--runs-root", "runs/resumed", "--stop-at-step", "2"])
    with pytest.raises(SystemExit):
        entry.main(common + ["--runs-root", "runs/resumed", "--lr", "0.0002"])
    partial = Path(f"runs/resumed/{condition}__s0/train_log.jsonl")
    with partial.open("a") as stream:
        stream.write(json.dumps({"step": 3, "loss": 100, "lr": 0}) + "\n" + '{"step":')
    entry.main(common + ["--runs-root", "runs/resumed"])
    run = Path(f"runs/full/{condition}__s0")
    a = load_file(str(run / "adapter/adapter_model.safetensors"))
    b = load_file(f"runs/resumed/{condition}__s0/adapter/adapter_model.safetensors")
    assert a.keys() == b.keys()
    for key in a:
        np.testing.assert_allclose(a[key].numpy(), b[key].numpy(), atol=1e-6)
    assert entry.audit_training(run, 4)["steps"] == 4
    assert np.isfinite(json.loads((run / "train_config.json").read_text())["label_expected_B_pos"])
    with pytest.raises(SystemExit):
        entry.main(common + ["--runs-root", "runs/full"])
    entry.main(common + ["--runs-root", "runs/full", "--skip-completed"])
    # Real saved-adapter loading, real HF scoring. vLLM is separately tested below.
    args = [
        "--condition",
        condition,
        "--seed",
        "0",
        "--runs-root",
        "runs/full",
        "--backend",
        "hf",
        "--n-boot",
        "10",
    ]
    evaluator.main(args)
    for split in ("val", "test", "ood"):
        out = run / "eval" / split
        config = json.loads((out / "config.json").read_text())
        assert config["development_only"] and config["n_pairs"] == 3
        assert config["n_decisive_human_pairs"] == (2 if split == "ood" else 3)
        assert len(pd.read_parquet(out / "presentations.parquet")) == 6
        assert set(json.loads((out / "metrics.json").read_text())) == {
            "greedy",
            "constrained",
            "greedy_ci95",
        }
    evaluator.main(args + ["--skip-existing"])
    # Corrupted cached outputs must not silently count as complete.
    (run / "eval/val/metrics.json").write_text("{}")
    with pytest.raises(SystemExit):
        evaluator.main(args + ["--skip-existing"])


def test_formal_budget_guard_runs_before_model_loading(inputs, monkeypatch):
    from posbias import train as trainer

    path = prepare("soft-t2")
    monkeypatch.setattr(trainer, "build_model", lambda *a: pytest.fail("must not load model"))
    with pytest.raises(SystemExit):
        entry.main(
            ["--condition", "soft-t2", "--seed", "0", "--train-table", str(path), "--steps", "20"]
        )


def test_vllm_loader_uses_saved_adapter_without_training_temperature(monkeypatch, tmp_path):
    from posbias.judge import VLLMJudge

    calls = []
    sentinel = object()
    monkeypatch.setattr(
        VLLMJudge, "from_pretrained", lambda *a, **kw: calls.append((a, kw)) or sentinel
    )
    assert evaluator.load_judge("base", tmp_path, "vllm") is sentinel
    assert calls == [(("base",), {"max_model_len": 2064, "lora_path": str(tmp_path.resolve())})]


def test_formal_plan_is_scoped_and_uses_full_evaluation_without_gpu(inputs, capsys):
    sweep.main(["run", "--conditions", "soft-t2", "swapfilter", "--seeds", "1", "--plan-only"])
    plan = capsys.readouterr().out
    assert "2 assigned runs" in plan
    assert "--steps 500" in plan and "--split val test ood" in plan
    assert "--limit-pairs" not in plan and "soft-t1__s" not in plan
    assert "soft-t2__s1" in plan and "swapfilter__s1" in plan
    assert "gcloud" not in plan
    assert not Path("runs/e3").exists()
    with pytest.raises(SystemExit):
        sweep.main(["run", "--conditions", "soft-t2", "soft-t2", "--seeds", "0", "--plan-only"])


def test_formal_runner_stops_immediately_when_first_command_fails(inputs, monkeypatch):
    import subprocess

    expected = json.loads((sweep.ENTRY / "VALIDATION.json").read_text())["dependencies_tested"][
        "origin/kc/e3-distillation-recipes"
    ]

    def git_output(command, **kwargs):
        if "--show-toplevel" in command:
            return str(inputs)
        if "rev-parse" in command:
            return expected
        return ""

    monkeypatch.setattr(sweep.subprocess, "check_output", git_output)
    calls = []

    def fail(command, env):
        calls.append(command)
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(sweep, "run_command", fail)
    with pytest.raises(SystemExit):
        sweep.main(["prepare", "--conditions", "soft-t1", "swapfilter", "--seeds", "0"])
    assert len(calls) == 1
    status = next(Path("runs/e3_pipeline_logs").glob("*.status.json"))
    assert json.loads(status.read_text())["state"] == "failed"
    log = status.with_suffix("").with_suffix(".log")
    assert "E3 pipeline stopped" in log.read_text()


def test_formal_runner_commit_guard_and_any_commit_override(inputs, monkeypatch):
    def git_output(command, **kwargs):
        if "--show-toplevel" in command:
            return str(inputs)
        if "rev-parse" in command:
            return "0" * 40
        return ""

    monkeypatch.setattr(sweep.subprocess, "check_output", git_output)
    calls = []
    monkeypatch.setattr(sweep, "run_command", lambda command, env: calls.append(command))
    argv = ["prepare", "--conditions", "swapfilter", "--seeds", "0"]
    with pytest.raises((ValueError, SystemExit)):
        sweep.main(argv)
    assert calls == []
    sweep.main([*argv, "--any-commit"])
    assert len(calls) == 1


def test_child_stdout_stderr_and_failure_are_saved_in_log(inputs):
    import subprocess

    path = Path("child.log")
    with sweep.pipeline_log(path):
        with pytest.raises(subprocess.CalledProcessError):
            sweep.run_command(
                [
                    sys.executable,
                    "-u",
                    "-c",
                    "import sys; print('child output'); print('child error', file=sys.stderr); sys.exit(3)",
                ],
                None,
            )
    assert "child output" in path.read_text() and "child error" in path.read_text()


def test_shutdown_plan_never_runs_shutdown(inputs, monkeypatch, capsys):
    monkeypatch.setattr(
        sweep, "check_shutdown_support", lambda: pytest.fail("must not inspect or stop VM")
    )
    monkeypatch.setattr(sweep, "run_command", lambda *a, **kw: pytest.fail("must not execute"))
    sweep.main(
        ["run", "--conditions", "swapfilter", "--seeds", "0", "--plan-only", "--stop-vm-on-success"]
    )
    assert "shutdown -h +1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        sweep.main(
            ["prepare", "--conditions", "swapfilter", "--seeds", "0", "--stop-vm-on-success"]
        )


@pytest.mark.parametrize("fail_upload", [False, True])
def test_shutdown_happens_only_after_all_commands_and_upload_succeed(
    inputs, monkeypatch, fail_upload
):
    import subprocess

    import torch

    from posbias import train as trainer

    path = prepare("swapfilter")
    table, info = entry.load_export(path, "swapfilter", 0)
    info["pool_n_pairs"] = 8000
    monkeypatch.setattr(sweep, "load_export", lambda *a: (table, info))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(trainer, "GRAD_SCALING", "mean")
    monkeypatch.setattr(trainer, "MICRO_BATCH", 2)
    monkeypatch.setattr(sweep, "check_shutdown_support", lambda: None)
    expected = json.loads((sweep.ENTRY / "VALIDATION.json").read_text())["dependencies_tested"][
        "origin/kw/e1-gold-rerun"
    ]

    def git(command, **kwargs):
        if "--show-toplevel" in command:
            return str(inputs)
        return expected if "rev-parse" in command else ""

    monkeypatch.setattr(sweep.subprocess, "check_output", git)
    calls = []

    def run(command, env):
        calls.append(command)
        if fail_upload and command[0] == "gcloud":
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(sweep, "run_command", run)
    args = ["run", "--conditions", "swapfilter", "--seeds", "0", "--upload", "--stop-vm-on-success"]
    if fail_upload:
        with pytest.raises(SystemExit):
            sweep.main(args)
        assert not any(command[0] == "sudo" for command in calls)
    else:
        sweep.main(args)
        assert calls[-2][0] == "gcloud"
        assert calls[-1] == ["sudo", "-n", "/sbin/shutdown", "-h", "+1"]
