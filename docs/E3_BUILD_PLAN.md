# E3 build plan and task tracker

E3 compares soft-label distillation and swap-consistency filtering with E1 Text.
H2 asks whether Soft changes position bias and human agreement, particularly on
low-confidence teacher judgments. H3 asks whether SwapFilter reduces order flips
at matched human agreement. See [PROJECT_GUIDE §1 and §9–§14](PROJECT_GUIDE.md)
for rationale and [BUILD_GUIDE §4.3 and §8–§15](BUILD_GUIDE.md) for implementation.
The abstract takes precedence. Log any conflict or agreed definition change in
[decisions.md](decisions.md).

## Ownership and dependencies

Fill in a name for each workstream. Check off a task when its acceptance check
passes and add a PR or run-folder reference where applicable.

| Workstream | Owner | Can start with | Handoff |
|---|---|---|---|
| A. Soft labels and H2 | TBD | Synthetic scores and teacher val/test outputs | Soft tables and H2 analysis |
| B. SwapFilter, controls, and H3 | TBD | E1 Text training tables and frozen pairs | Three hard-label tables and H3 analysis |
| C. Training and evaluation integration | TBD | Existing E1 code and a synthetic table | Shared entry points and smoke-run artifacts |
| D. Run audit and report integration | TBD | Downloaded E1 artifacts | Complete run matrix and reproducible tables |

Two people can own A and B separately and divide C and D. Agree on the table
contract first. Keep a single owner for changes to the training entry point.

## Inputs and settings

- [x] Frozen pairs at `data/pairs_v1.parquet`; teacher and all three E1 Text
  runs have local val, test, and OOD presentations.
- [x] E1 Text training artifacts have identical keys and hard targets across
  seeds. Each contains 8,000 pairs with both orders.
- [ ] Obtain `data/teacher_v1/train.parquet` from the E1 owner or shared bucket.
  Verify exactly one score row per `(pair_id, order)` in the E1 training pool,
  finite `lp_a/lp_b/lp_c`, and agreement between constrained verdicts and saved
  Text targets. The teacher file may contain more pairs than E3 uses.
- [ ] Verify the precise pool against the first 8,000 frozen train pairs sorted
  by `pair_id`. Use this same pool for Soft and for selecting filtered subsets.
- [ ] Confirm Base validation agreement is available for the Soft fallback.
  Apply the current §12.5 matched-agreement rule. If the team adopts a change
  for the teacher frontier, record it before inspecting E3 results.

| Setting | Value |
|---|---|
| Models | Frozen Qwen2.5-7B-Instruct teacher; fresh Qwen2.5-1.5B-Instruct student for each run |
| Conditions | `soft-t1`, `soft-t2`, `soft-t4`, `swapfilter`, `rand-swapsize`, `strat-swapsize`; reference E1 `text__s0`–`text__s2` |
| Seeds and budget | Seeds 0, 1, 2; 500 optimizer steps × 32 presentation examples per step; microbatch 2 as used by E1; filtered tables cycle over more epochs |
| Model and prompt | bf16, SDPA, gradient checkpointing, prompt v1, right padding; seed before PEFT wrapping |
| LoRA | Rank 16, alpha 32, dropout 0.05; q/k/v/o and gate/up/down projections |
| Optimizer | AdamW, LR 1e-4, betas (0.9, 0.999), weight decay 0; 3% warmup then cosine to 10% of peak LR; clip gradients at 1.0 |
| Loss | Verdict-position A/B/C logits and temperature-scaled KL. Hard targets are one-hot with tau=1, equivalent to cross-entropy |
| Checkpoints | Save resume state every 30 minutes; evaluate the final-step adapter |

The pair count, update budget, microbatch, learning rate, and prompt version
above come from the downloaded Text run configs. The remaining fixed settings
come from Build Guide §3.3 and §10. Record the actual settings in every run.

## Shared code contract

Start in `experiments/<initials>-e3/` using
[`scripts/reference_e2e.py`](../scripts/reference_e2e.py) as the artifact template
and [E1](../experiments/kw-e1/) as the working training/evaluation reference.
Proposed files are `training_table.py` for targets, `subsets.py` for pair
selection, and `train.py` / `eval.py` for entry points. Put the final collector
in `reports/collect_e3.py`. Follow the
[experiment sandbox and promotion rules](../experiments/README.md) when sharing
E1 functionality across slices. Test every function added to `src/posbias/`;
keep `make test` under a minute.

Builders return one row per `(pair_id, order)` with `pair_id`, `prompt_id`,
`order`, `target_probs` in FIRST/SECOND/TIE order, `tau`, and `treated`,
plus the prompt, responses and human label the trainer and metric code need.
Join using keys, validate both orders and reject missing or duplicate rows.
Join responses from the frozen pair table when using the E1 training tables.
Use `posbias.core` for prompt, verdict, and content/slot handling and
`posbias.metrics` for metric calculations.

## A. Soft labels and H2

- [ ] Build all three Soft tables from per-presentation
  `softmax([lp_a, lp_b, lp_c] / T)` with `tau = T`. On CPU, check known
  probabilities, normalization, both orders, and an unchanged pair pool.
- [ ] Record argmax label metrics and expected label bias
  `mean(p_FIRST - p_SECOND)` in `train_config.json`.
- [ ] Fit H2 confidence terciles on teacher validation predictions before
  training and save to `data/teacher_v1/conf_bins.json`. Use T=1 restricted
  probabilities, convert to content space, average the two orders, then take
  the maximum averaged probability. Apply the saved cut points to test.
- [ ] Select T* by highest seed-averaged validation agreement; break ties
  toward lower T. Apply §10.7 if Soft loss becomes NaN or diverges, or if
  every T has validation A below Base validation A minus 0.05. If triggered,
  keep Text primary and report Soft as attempted.
- [ ] Report low- and high-confidence Soft(T*) minus Text effects and their
  low-minus-high interaction on test B_pos and A.

## B. SwapFilter, controls, and H3

- [ ] Build SwapFilter on the real E1 Text pool using saved one-hot targets
  while teacher train scores are pending. Convert both constrained verdicts
  to content and retain only pairs where both choose the same X or Y.
  Preserve the original one-hot targets and tau=1. Check that training-label
  B_pos is exactly zero.
- [ ] Implement the size-matched control. Uniformly sample the same number of
  pairs without replacement from the full pool. Use the selection RNG from
  §9, separate from model training randomness. Check both orders, exact
  size, and reproducibility.
- [ ] Implement the difficulty-matched control on a synthetic fixture, then
  run it with the frozen teacher train scores. Form train-set teacher
  confidence quintiles crossed with terciles of absolute response character
  length difference. Sample from each full stratum to match its SwapFilter
  count. Verify all counts and record Jaccard overlap with SwapFilter.
- [ ] Report SwapFilter versus Text and versus each control, including
  F_flip, B_pos, and A. For each H3 comparison report the matched-agreement
  verdict and its inputs. The lower 90% paired CI bound for A difference
  must exceed -0.02 and the decisive-pair coverage gap must be at most 0.03.

## C. Training and evaluation integration

- [ ] Connect the builders to one E1-style trainer. Keep the existing
  verdict-only forward pass and tau-squared KL. Record label B_pos, A, and
  F_flip using argmax targets for each table. Record seeds, inputs, subset
  diagnostics, settings, versions, and Git SHA.
- [ ] Support repeatable resume with adapter, optimizer, scheduler, sampler
  position, and RNG state. Verify that an interrupted tiny run matches an
  uninterrupted run. Keep each condition/seed checkpoint isolated.
- [ ] Adapt the E1 vLLM evaluator to E3 run paths. Evaluate val, test, and
  MT-Bench OOD using a separate process from training and the shared prompt
  and verdict definitions.
- [ ] When GPU work is authorized, smoke-test one soft and one hard recipe
  through training, adapter loading, evaluation, and artifact generation.
  Confirm finite loss and complete §4.3 outputs before the sweep.

## E5 OOD setup and handoff

- [ ] Give the E3 evaluator an evaluation-only CLI that accepts a condition,
  seed, and split, including `--split ood`. Load the final adapter from the
  existing run folder and fail with its path if it is missing. Document the
  single-run command and how to run it across all six recipes and three seeds.
- [ ] Read the frozen MT-Bench pairs from `data/pairs_v1.parquet` using
  `split == "ood"`. Use the same vLLM scoring path, prompt, verdict tokens, and
  both presentation orders as Arena evaluation. Carry over the temperature
  selected on validation. Use the OOD split exclusively for evaluation.
- [ ] Save each result to the source run's `eval/ood/` using the §4.3 contract.
  Reference existing E1 Text and teacher OOD outputs directly. Document the
  required inputs and how to rerun a missing split independently. On the GPU
  smoke run, verify a saved adapter can be evaluated by itself and that its
  OOD pair IDs and orders match the frozen split and E1 baseline.
- [ ] Let the E3 report collector accept `--split test` or `--split ood` so
  E5 can reproduce the E3 recipe contrasts with the same paired statistics.
  Hand off the OOD artifacts and collector command for the E5 sign-agreement
  table. Compare each effect's sign with the Arena test result and report
  whether the OOD confidence interval excludes zero.

## D. Run and report checklist

Each unchecked cell represents one train + val/test/OOD evaluation run.
Replace it with a link or reference once the run folder passes validation.

| Condition | s0 | s1 | s2 |
|---|---|---|---|
| soft-t1 | ☐ | ☐ | ☐ |
| soft-t2 | ☐ | ☐ | ☐ |
| soft-t4 | ☐ | ☐ | ☐ |
| swapfilter | ☐ | ☐ | ☐ |
| rand-swapsize | ☐ | ☐ | ☐ |
| strat-swapsize | ☐ | ☐ | ☐ |

- [ ] Check all 18 `runs/e3/<condition>__s<seed>/` folders for `adapter/`,
  `train_table.parquet`, `train_log.jsonl`, and `train_config.json`. Each
  eval split needs `config.json`, `presentations.parquet`, and `metrics.json`.
  Reference the three E1 Text folders directly.
- [ ] Generate recipe-vs-Text, H2, and H3 tables from saved presentations.
  Confirm identical pair sets for paired comparisons, draw common
  `prompt_id` clusters across compared runs and seeds, average over seeds
  within each replicate, and report across-seed SD. Use 2,000 replicates
  for final intervals. A defined metric compared with itself should have
  zero paired difference and a zero-width interval.
- [ ] Report test B_pos, F_flip, and A with verdict rates, invalid rate,
  and decisive-pair coverage. Use greedy as primary and constrained as
  sensitivity. Preserve label metrics for the unified figure and hand off
  OOD evaluations to E5.
- [ ] Share run artifacts through the team bucket and keep only code and
  aggregate reports in Git. Keep raw data, teacher scores, adapters,
  checkpoints, and `.env` out of Git.

E3 is done when a teammate can reproduce the recipe table and H2/H3 results
from the 18 verified run folders and the referenced E1 artifacts.
