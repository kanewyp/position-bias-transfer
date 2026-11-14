"""Reference end-to-end run - copy this file to start any new experiment.

  data -> both-order presentations -> judge -> metrics (+ prompt-clustered CIs) -> runs/<dir>/

Examples
  python scripts/reference_e2e.py --data toy --judge fake-first --out runs/demo/fake-first__s0/eval/toy
  python scripts/reference_e2e.py --data arena --n-pairs 20 --judge Qwen/Qwen2.5-0.5B-Instruct \
      --out runs/demo/base-0.5b__s0/eval/all
  # on a GPU VM, E1 "base" on test (the teacher works the same way: Qwen/Qwen2.5-7B-Instruct):
  python scripts/reference_e2e.py --data arena --split test --judge Qwen/Qwen2.5-1.5B-Instruct \
      --out runs/e1/base__s0/eval/test

Outputs (run-folder contract, README rule 4 / BUILD_GUIDE §4.3): config.json, presentations.parquet,
metrics.json in the --out folder (an eval/<split>/ folder inside the run folder).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from posbias import core, data, metrics
from posbias.judge import FakeJudge, HFJudge

HEADLINE = [  # abstract order: primary, secondary, then reported-throughout metrics
    "B_pos",
    "F_flip",
    "A",
    "first_rate",
    "second_rate",
    "tie_rate",
    "invalid_rate",
    "decisive_pair_coverage",
    "n_pairs",
]


def main(argv: list[str] | None = None) -> dict[str, float]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", choices=["toy", "arena"], default="toy")
    ap.add_argument("--n-pairs", type=int, default=None, help="arena: first N pairs by pair_id")
    ap.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    ap.add_argument(
        "--judge", default="fake-first", help="fake-<first|second|oracle|random> or HF id"
    )
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument(
        "--max-tokens", type=int, default=2048, help="drop (never truncate) longer pairs"
    )
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    t0 = time.time()

    # 1) pairs
    pairs = data.toy_pairs() if args.data == "toy" else data.load_arena()
    if args.split != "all":
        pairs = pairs[data.split_by_prompt(pairs) == args.split]
    if args.n_pairs:
        pairs = pairs.head(args.n_pairs)

    # 2) judge (+ drop pairs over the token limit in either order)
    if args.judge.startswith("fake-"):
        judge = FakeJudge(args.judge.removeprefix("fake-"), seed=args.seed)
    else:
        judge = HFJudge.from_pretrained(
            args.judge, batch_size=args.batch_size, max_tokens=args.max_tokens
        )
        keep = [
            max(len(judge.prompt_ids(r.prompt, r.response_x, r.response_y, o)) for o in core.ORDERS)
            <= args.max_tokens
            for r in pairs.itertuples(index=False)
        ]
        print(f"dropped {len(keep) - sum(keep)} pairs over {args.max_tokens} tokens")
        pairs = pairs[keep]
    if pairs.empty:
        raise SystemExit("no pairs left to judge (check --split / --n-pairs / --max-tokens)")

    # 3) score both orders
    pres = judge.score(data.to_presentations(pairs))

    # 4) metrics
    point = metrics.compute_metrics(pres, "greedy_slot")
    constrained = metrics.compute_metrics(pres, "constrained_slot")
    cis = metrics.bootstrap_ci(pres, "greedy_slot", n_boot=args.n_boot, seed=args.seed)

    # 5) save the run folder
    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(prompt_version=core.PROMPT_VERSION, seconds=round(time.time() - t0, 1))
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    pres.to_parquet(args.out / "presentations.parquet", index=False)
    out = {"greedy": point, "constrained": constrained, "greedy_ci95": cis}
    (args.out / "metrics.json").write_text(json.dumps(out, indent=2))

    print(f"\n{args.judge} on {int(point['n_pairs'])} pairs ({args.data}) -> {args.out}")
    for k in HEADLINE[:-1]:
        lo, hi = cis[k]
        print(f"  {k:<23} {point[k]:+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]")
    return point


if __name__ == "__main__":
    main()
