"""E4 add-on: single-request (batch size 1) latency and GPU memory per judge. Needs one L4 GPU.

Same models, adapters, vLLM engine settings, prompt and workload as the formal E4 suite
(models_formal_20261125.json). Requests are sent one at a time: each presentation is one
`judge.score` call on a one-row frame. A judgment = one pair judged in both orders (XY then YX).

  # once per VM: adapters (from the team bucket) and the frozen data must be present
  uv run python experiments/e4_efficiency/latency.py --model teacher
  uv run python experiments/e4_efficiency/latency.py --model swapfilter
  uv run python experiments/e4_efficiency/latency.py summarize

Writes results/submission_extras/latency/<model>/{latency.json,requests.csv}; never overwrites.
Runtime per model on an L4: model load as measured in E4 (teacher 228 s, students 39-54 s) plus
64 warm-up and 500 timed sequential requests (default 250 pairs), whose duration is what this
script measures; budget 15 minutes per model.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import benchmark as e4  # noqa: E402

from posbias.data import to_presentations  # noqa: E402

CONFIG = Path("experiments/e4_efficiency/models_formal_20261125.json")
OUT = Path("results/submission_extras/latency")
# SwapAvg was trained after the formal suite; same base model and adapter format.
EXTRA = {
    "swapavg-hard": "runs/e3/swapavg-hard__s0/adapter",
    "swapavg-soft": "runs/e3/swapavg-soft__s0/adapter",
}


def workload(cfg: dict, n_pairs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild the formal E4 sample exactly (verified by hash) and take its first n_pairs."""
    pairs = pd.read_parquet(cfg["pairs"])
    test = pairs.loc[pairs["split"].eq("test")].sort_values("pair_id")
    sampled = test.sample(n=cfg["n_pairs"] + cfg["warmup_pairs"], random_state=cfg["sample_seed"])
    measured = sampled.iloc[: cfg["n_pairs"]].sort_values("pair_id")
    warmup = sampled.iloc[cfg["n_pairs"] :].sort_values("pair_id")
    saved = Path(cfg["output"]) / "workload" / "config.json"
    if saved.is_file():
        expected = json.loads(saved.read_text())["pairs_sha256"]
        if e4.digest(cfg["pairs"]) != expected:
            raise ValueError("data/pairs_v1.parquet differs from the file the E4 suite used")
    return to_presentations(measured.iloc[:n_pairs]), to_presentations(warmup)


class GpuMemorySampler:
    """Peak device memory in use (NVML via nvidia-smi), sampled every 50 ms in the background."""

    def __init__(self) -> None:
        self.peak_mib, self._stop = 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _read(self) -> int:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, check=True,
        )
        return int(out.stdout.split()[0])

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mib = max(self.peak_mib, self._read())
            time.sleep(0.05)

    def __enter__(self) -> GpuMemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


def stats_ms(seconds: list[float]) -> dict:
    ms = np.asarray(seconds) * 1000
    return {
        "n": int(ms.size), "mean": float(ms.mean()), "median": float(np.median(ms)),
        "p95": float(np.percentile(ms, 95)), "p99": float(np.percentile(ms, 99)),
        "sd": float(ms.std(ddof=1)), "min": float(ms.min()), "max": float(ms.max()),
    }


def weights_bytes(model_id: str, adapter: str | None) -> dict:
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(model_id, allow_patterns=["*.safetensors"]))
    base = sum(p.stat().st_size for p in root.glob("*.safetensors"))
    extra = sum(p.stat().st_size for p in Path(adapter).glob("adapter_model.*")) if adapter else 0
    return {"base_safetensors_bytes": base, "adapter_bytes": extra}


def run(cfg: dict, name: str, n_pairs: int) -> None:
    if name in EXTRA:
        spec = dict(cfg["models"]["swapfilter"], adapter=EXTRA[name], condition=name, enabled=True,
                    selection="Seed 0, as for the other students; added after the formal suite")
        cfg = dict(cfg, models={**cfg["models"], name: spec})
    spec = e4.model_spec(cfg, name)
    out = OUT / name
    if out.exists():
        raise ValueError(f"Refusing to overwrite {out}")
    pres, warm = workload(cfg, n_pairs)

    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    import torch

    from posbias.judge import VLLMJudge

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one CUDA GPU (set CUDA_VISIBLE_DEVICES)")
    idle_mib = GpuMemorySampler()._read()
    with GpuMemorySampler() as mem:
        t0 = time.perf_counter()
        judge = VLLMJudge.from_pretrained(spec["model"], max_model_len=cfg["max_model_len"],
                                          lora_path=spec.get("adapter"), **cfg["engine"])
        load_seconds = time.perf_counter() - t0
        loaded_mib = GpuMemorySampler()._read()
        for i in range(len(warm)):
            judge.score(warm.iloc[[i]])
        rows = []
        for i in range(len(pres)):
            row = pres.iloc[[i]]
            start = time.perf_counter()
            scored = judge.score(row)
            seconds = time.perf_counter() - start
            r = row.iloc[0]
            rows.append({"pair_id": r.pair_id, "order": r.order, "seconds": seconds,
                         "verdict": scored.iloc[0].greedy_slot})
    req = pd.DataFrame(rows)
    per_pair = req.groupby("pair_id")["seconds"].sum()
    if not (req.groupby("pair_id").size() == 2).all():
        raise ValueError("every pair must be timed in both orders")
    result = {
        "model": name, "model_spec": spec, "engine": cfg["engine"],
        "max_model_len": cfg["max_model_len"], "batch_size": 1,
        "n_pairs": n_pairs, "n_requests": len(req), "warmup_requests": len(warm),
        "timing_scope": "one judge.score call per presentation: tokenization, one greedy "
                        "token, verdict log-probs and exact fallback; excludes load and warm-up",
        "per_request_ms": stats_ms(req["seconds"].tolist()),
        "per_judgment_ms": stats_ms(per_pair.tolist()),
        "load_seconds": load_seconds,
        "gpu_memory_mib": {"idle_before_load": idle_mib, "after_load": loaded_mib,
                           "peak_during_run": mem.peak_mib,
                           "note": "nvidia-smi memory.used; includes the KV-cache reservation "
                                   "set by gpu_memory_utilization, not only what the model needs"},
        "gpu": torch.cuda.get_device_name(0),
        "versions": {p: e4.metadata.version(p) for p in ("vllm", "torch", "transformers")},
        "weights": weights_bytes(spec["model"], spec.get("adapter")),
    }
    out.mkdir(parents=True)
    req.to_csv(out / "requests.csv", index=False)
    (out / "latency.json").write_text(json.dumps(result, indent=2) + "\n")
    p, j = result["per_request_ms"], result["per_judgment_ms"]
    print(f"{name}: request mean {p['mean']:.1f} ms, p50 {p['median']:.1f}, p95 {p['p95']:.1f}, "
          f"p99 {p['p99']:.1f}; judgment mean {j['mean']:.1f} ms; peak {mem.peak_mib} MiB")


def summarize() -> None:
    rows = []
    for f in sorted(OUT.glob("*/latency.json")):
        d = json.loads(f.read_text())
        rows.append({"model": d["model"], "n_requests": d["n_requests"],
                     **{f"request_{k}_ms": d["per_request_ms"][k] for k in ("mean", "median", "p95", "p99")},
                     **{f"judgment_{k}_ms": d["per_judgment_ms"][k] for k in ("mean", "median", "p95", "p99")},
                     "peak_gpu_mib": d["gpu_memory_mib"]["peak_during_run"],
                     "base_weights_gb": d["weights"]["base_safetensors_bytes"] / 1e9})
    if not rows:
        raise ValueError(f"no results under {OUT}")
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "summary.csv", index=False)
    print(frame.to_string(index=False, float_format=lambda x: f"{x:.1f}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="run", choices=["run", "summarize"])
    ap.add_argument("--model", help="teacher, base, text, swapfilter, soft-t4, swapavg-hard, swapavg-soft")
    ap.add_argument("--n-pairs", type=int, default=250, help="pairs timed in both orders (>= 200)")
    args = ap.parse_args()
    try:
        if args.command == "summarize":
            summarize()
            return
        if not args.model or args.n_pairs < 200:
            raise ValueError("run needs --model and --n-pairs >= 200")
        run(e4.load_config(CONFIG), args.model, args.n_pairs)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        ap.exit(2, f"latency: {exc}\n")


if __name__ == "__main__":
    main()
