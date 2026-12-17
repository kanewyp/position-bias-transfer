"""Run an explicitly assigned E3 condition/seed matrix, without switching branches.

prepare: run on the validated kc commit; run: on the validated kw commit.
--plan-only prints commands without touching data, loading models or using a GPU.
Formal budget is fixed; smoke outputs are never used as a starting checkpoint.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from train_e3 import CONDITIONS, load_export, validate

ENTRY = Path(__file__).resolve().parent


class Tee:
    """Keep console output and the durable log in sync."""

    def __init__(self, console, stream):
        self.console, self.stream = console, stream

    def write(self, text):
        self.console.write(text)
        self.stream.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.stream.flush()


@contextlib.contextmanager
def pipeline_log(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", buffering=1) as stream:
        with (
            contextlib.redirect_stdout(Tee(sys.stdout, stream)),
            contextlib.redirect_stderr(Tee(sys.stderr, stream)),
        ):
            print(f"Pipeline log: {path.resolve()}", flush=True)
            yield
            stream.flush()
            os.fsync(stream.fileno())


def run_command(command, env):
    """Capture both child streams, including tracebacks, without losing console output."""
    with subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def check_shutdown_support():
    """Check without shutting anything down. Only allow explicit use inside a GCE Linux VM."""
    import urllib.request

    if not sys.platform.startswith("linux"):
        raise ValueError("automatic VM stop requires the Linux GCE guest")
    request = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/id",
        headers={"Metadata-Flavor": "Google"},
    )
    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            if not response.read().decode().strip().isdigit():
                raise ValueError("unexpected GCE metadata response")
    except OSError as exc:
        raise ValueError("cannot verify GCE guest; automatic shutdown disabled") from exc
    # sudo -l checks authorization only; it does NOT execute shutdown.
    subprocess.run(
        ["sudo", "-n", "-l", "/sbin/shutdown", "-h", "+1"],
        check=True,
        capture_output=True,
        text=True,
    )


def save_status(path, args, state, command=None, error=None):
    from train_e3 import write_json

    write_json(
        path,
        {
            "state": state,
            "updated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "phase": args.phase,
            "conditions": args.conditions,
            "seeds": args.seeds,
            "splits": args.splits,
            "command": command,
            "error": error,
            "stop_vm_on_success": args.stop_vm_on_success,
        },
    )


def commands(args) -> list[list[str]]:
    result = []
    for condition in args.conditions:
        for seed in args.seeds:
            common = ["--condition", condition, "--seed", str(seed)]
            if args.phase == "prepare":
                result.append(
                    [
                        sys.executable,
                        "-u",
                        str(ENTRY / "train_e3.py"),
                        *common,
                        "--prepare-only",
                        "--skip-prepared",
                    ]
                )
            else:
                result.append(
                    [
                        sys.executable,
                        "-u",
                        str(ENTRY / "train_e3.py"),
                        *common,
                        "--train-table",
                        f"data/e3_tables/{condition}__s{seed}.parquet",
                        "--steps",
                        "500",
                        "--effective-batch",
                        "32",
                        "--micro-batch",
                        "2",
                        "--lr",
                        "0.0001",
                        "--skip-completed",
                    ]
                )
                result.append(
                    [
                        sys.executable,
                        "-u",
                        str(ENTRY / "eval_e3.py"),
                        *common,
                        "--split",
                        *args.splits,
                        "--n-boot",
                        "1000",
                        "--skip-existing",
                    ]
                )
                if args.upload:
                    result.append(
                        [
                            "gcloud",
                            "storage",
                            "rsync",
                            "--recursive",
                            f"runs/e3/{condition}__s{seed}",
                            f"gs://fme-team-bucket/runs/e3/{condition}__s{seed}",
                        ]
                    )
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=["prepare", "run"])
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, choices=[0, 1, 2], required=True)
    ap.add_argument(
        "--splits", nargs="+", choices=["val", "test", "ood"], default=["val", "test", "ood"]
    )
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument(
        "--log-file",
        type=Path,
        help="persistent combined log; default runs/e3_pipeline_logs/<UTC>-<phase>-<pid>.log",
    )
    ap.add_argument(
        "--stop-vm-on-success",
        action="store_true",
        help="schedule guest shutdown one minute after all assigned commands succeed",
    )
    ap.add_argument(
        "--upload",
        action="store_true",
        help="after evaluation, sync ONLY each assigned run to the shared bucket",
    )
    ap.add_argument(
        "--any-commit",
        action="store_true",
        help="skip the check that HEAD is the validated team-branch commit in VALIDATION.json "
        "(needed to reproduce from main; the original runs used those validated commits)",
    )
    args = ap.parse_args(argv)
    if args.phase != "run" and args.stop_vm_on_success:
        ap.error("--stop-vm-on-success is for the run phase only")
    if not args.plan_only:
        timestamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
        args.log_file = args.log_file or Path(
            f"runs/e3_pipeline_logs/{timestamp}-{args.phase}-{os.getpid()}.log"
        )
    status_file = args.log_file.with_suffix(".status.json") if args.log_file else None
    output_context = pipeline_log(args.log_file) if not args.plan_only else contextlib.nullcontext()
    with output_context:
        try:
            execute(args, status_file)
        except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
            if not args.plan_only:
                command = list(exc.cmd) if isinstance(exc, subprocess.CalledProcessError) else None
                save_status(status_file, args, "failed", command=command, error=str(exc))
            ap.exit(2, f"E3 pipeline stopped: {exc}\n")
        except KeyboardInterrupt:
            if not args.plan_only:
                save_status(status_file, args, "interrupted", error="keyboard interrupt")
            ap.exit(130, "E3 pipeline interrupted; see the last checkpoint and log.\n")
        except Exception as exc:
            import traceback

            traceback.print_exc()
            if not args.plan_only:
                save_status(status_file, args, "failed", error=str(exc))
            ap.exit(2, "E3 pipeline stopped with an unexpected error; see log.\n")


def execute(args, status_file):
    for field in ("conditions", "seeds", "splits"):
        if len(set(getattr(args, field))) != len(getattr(args, field)):
            raise ValueError(f"duplicate {field}")
    if args.phase == "prepare" and args.upload:
        raise ValueError("--upload is for the run phase only")
    plan = commands(args)
    print(f"E3 {args.phase}: {len(args.conditions) * len(args.seeds)} assigned runs", flush=True)
    for command in plan:
        print(shlex.join(command), flush=True)
    if args.stop_vm_on_success:
        print("After success: sudo -n /sbin/shutdown -h +1", flush=True)
    if args.plan_only:
        return
    save_status(status_file, args, "checking")
    if args.stop_vm_on_success:
        check_shutdown_support()
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    if root.resolve() != Path.cwd().resolve():
        raise ValueError("run from repository root")
    dependency = (
        "origin/kc/e3-distillation-recipes"
        if args.phase == "prepare"
        else "origin/kw/e1-gold-rerun"
    )
    validated = json.loads((ENTRY / "VALIDATION.json").read_text())["dependencies_tested"][
        dependency
    ]
    current = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if current != validated and not args.any_commit:
        raise ValueError(
            f"expected validated {dependency} commit {validated}; current HEAD is {current}. "
            "No branch was changed. Pass --any-commit to reproduce from another commit (e.g. main)"
        )
    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if dirty:
        raise ValueError(
            "working tree is dirty; use external entry files and a clean dependency checkout"
        )
    env = os.environ.copy()
    # This script is part of the E3 sandbox. Read only the existing e3_training_tables builders.
    if args.phase == "prepare":
        search = [str(root / "src"), str(root / "experiments/e3_training_tables")]
        if env.get("PYTHONPATH"):
            search.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(search)
    else:
        import torch

        from posbias import train as trainer

        if trainer.GRAD_SCALING != "mean" or trainer.MICRO_BATCH != 2:
            raise ValueError("wrong shared trainer settings")
        if not torch.cuda.is_available():
            raise ValueError("CUDA GPU required for formal training")
        # Check all assigned exports before starting the first expensive job.
        for condition in args.conditions:
            for seed in args.seeds:
                table, info = load_export(
                    Path(f"data/e3_tables/{condition}__s{seed}.parquet"), condition, seed
                )
                tau = float(condition[-1]) if condition.startswith("soft-") else 1.0
                validate(table, tau)
                if info["pool_n_pairs"] != 8000:
                    raise ValueError("formal run requires the 8,000-pair E1 source pool")
    lock_path = (
        Path("data/e3_tables/.prepare.lock")
        if args.phase == "prepare"
        else Path("runs/e3/.pipeline.lock")
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another E3 pipeline is already using this checkout") from None
        for command in plan:
            save_status(status_file, args, "running", command=command)
            print(f"Running: {shlex.join(command)}", flush=True)
            run_command(command, env)
        if args.stop_vm_on_success:
            print(
                "All tasks succeeded. Scheduling VM shutdown in one minute; cancel with sudo shutdown -c.",
                flush=True,
            )
            run_command(["sudo", "-n", "/sbin/shutdown", "-h", "+1"], env)
        save_status(
            status_file,
            args,
            "completed_shutdown_scheduled" if args.stop_vm_on_success else "completed",
        )
    print("All assigned commands completed successfully.", flush=True)


if __name__ == "__main__":
    main()
