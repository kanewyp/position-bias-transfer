# E3 build plan and task tracker

E3 compares soft-label distillation and swap-consistency filtering with E1 Text.
H2 asks whether Soft changes position bias and human agreement, particularly on
low-confidence teacher judgments. H3 asks whether SwapFilter reduces order flips
at matched human agreement. See [PROJECT_GUIDE §1 and §9–§14](PROJECT_GUIDE.md)
for rationale and [BUILD_GUIDE §4.3 and §8–§15](BUILD_GUIDE.md) for implementation.
The abstract takes precedence. Log any conflict or agreed definition change in
[decisions.md](decisions.md).

## How E3 fits together

A **training table** is the data one run trains on: one row per
`(pair_id, order)`, so every pair appears twice (XY and YX), with
`target_probs` over FIRST/SECOND/TIE as the answer the student learns (full
contract under "Shared code contract"). The trainer, model, settings and
500-step budget are the same for every recipe, so the table is the only thing
that differs between conditions:

| Condition | Pairs | Target | Table changes with seed? |
|---|---|---|---|
| E1 `text` (reference) | all 8,000 | teacher verdict, one-hot | no |
| `soft-t1/t2/t4` | all 8,000 | teacher probabilities at T = 1/2/4 | no |
| `swapfilter` | 4,717 order-consistent | teacher verdict, one-hot | no |
| `rand-swapsize` | 4,717 random | teacher verdict, one-hot | yes (selection draw) |
| `strat-swapsize` | 4,717 difficulty-matched | teacher verdict, one-hot | yes (selection draw) |

The seed always sets training randomness (LoRA initialization, dropout and
batch order). For the two controls it also selects the pairs. That gives
18 runs (6 conditions × 3 seeds) from 10 distinct tables.

Pipeline: builders in `experiments/kc-e3/` (CPU) → the trainer calls the
builder and saves `train_table.parquet` in `runs/e3/<condition>__s<seed>/`
→ LoRA distillation of the 1.5B student (GPU) → val/test/OOD evaluation →
H2/H3 analysis against E1 Text.

## Ownership and dependencies

Fill in a name for each workstream. Check off a task when its acceptance check
passes and add a PR or run-folder reference where applicable.

| Workstream | Can start with | Handoff | Status (2026-11-21) |
|---|---|---|---|
| A. Soft labels and H2 | Synthetic scores and teacher val/test outputs | Soft tables and H2 analysis | **Done:** H2 confidence bins fit on val (`conf_bins.json` in the bucket); Soft(T) tables for T = 1, 2, 4 (`03_build_soft_tables.py`).<br>**To do:** record label diagnostics in `train_config.json`; train and evaluate the Soft runs; select T* on val (§10.7 fallback); H2 low/high-confidence analysis with B_cond, tie rate and coverage. |
| B. SwapFilter, controls, and H3 | E1 Text training tables and frozen pairs | Three hard-label tables and H3 analysis | **Done:** SwapFilter (4,717 pairs), rand-swapsize and strat-swapsize for s0–s2 (`02_build_hard_tables.py`, `04_build_strat_tables.py`).<br>**To do:** team decision on the strat-swapsize overlap (Jaccard ≈ 0.88); record epochs and subset diagnostics in `train_config.json`; H3 comparisons against Text and both controls with matched-agreement verdicts. |
| C. Training and evaluation integration | Existing E1 code and a synthetic table | Shared entry points and smoke-run artifacts | **Done:** inputs verified (teacher train scores, Text pool, Base outputs).<br>**To do:** agree trainer location with the E2 owner; copy or promote the trainer with the import and resume fixes; connect the builders; CPU and GPU parity checks; vLLM evaluator for val/test/OOD; smoke-test one soft and one hard recipe; E5 evaluation-only CLI. |
| D. Run audit and report integration | Downloaded E1 artifacts | Complete run matrix and reproducible tables | **Done:** nothing yet (E1 artifacts are local).<br>**To do:** coverage-rule decision before any E3 test metrics; 18 runs and run-folder audit; paired bootstrap in `src/posbias/metrics.py`; `reports/collect_e3.py`; frontier analysis and report tables. |

Two people can own A and B separately and divide C and D. Agree on the table
contract first. Keep a single owner for changes to the training entry point.

- [ ] Fill in an owner for every workstream and agree the table contract
  (below) before writing builders.
- [ ] Coordinate with the E2 owner and the analysis owner: E2 needs the same
  trainer, and the paired bootstrap / `reports/collect.py` may already be in
  progress. Agree who promotes what into `src/posbias/` so there is one copy.

## Inputs and settings

- [x] Frozen pairs at `data/pairs_v1.parquet`; teacher and all three E1 Text
  runs have local val, test, and OOD presentations.
- [x] E1 Text training artifacts have identical keys and hard targets across
  seeds. Each contains 8,000 pairs with both orders.
- [x] Obtain `data/teacher_v1/train.parquet` from the E1 owner or shared bucket.
  Verify exactly one score row per `(pair_id, order)` in the E1 training pool,
  finite `lp_a/lp_b/lp_c`, and agreement between constrained verdicts and saved
  Text targets. The teacher file may contain more pairs than E3 uses.
  *Status (2026-11-21):* 24,000 rows / 12,000 pairs, no duplicate keys, all
  log-probs finite, all `scoring_method = topk`. Covers all 8,000 pool pairs in
  both orders (16,000 rows). Constrained verdict and lp argmax both equal the
  saved Text target on 16,000 / 16,000 rows.
- [x] Verify the precise pool against the first 8,000 frozen train pairs sorted
  by `pair_id`. Use this same pool for Soft and for selecting filtered subsets.
  *Status:* exact match (checked in `load_text_pool` and against the teacher file).
- [x] Pull `runs/e1/base__s0/` from the bucket (`make pull-runs`). Confirm Base
  validation agreement is available for the Soft fallback.
  *Status:* local with val/test/OOD. Base val A (greedy) = 0.554, so the §10.7
  fallback triggers if every T has seed-averaged val A < 0.504.
- [ ] **Coverage rule for matched agreement: decide before any E3 test result
  is inspected.** This does not block coding or training.
  - *Problem.* §12.5 requires |coverage_a − coverage_b| ≤ 0.03 in both
    directions. The teacher's decisive-pair coverage is 0.886 and hard-label
    students reach about 0.98, so no hard-label student can be matched to the
    teacher, and the frontier claim (§12.6) fails by construction
    (`reports/e1.md` §3). The rule exists to stop a judge from looking
    unbiased by answering TIE more often; these students tie *less*.
  - *Options.* (a) Keep it two-sided and report that the frontier claim is not
    testable for hard-label recipes. (b) Make it one-sided: student coverage ≥
    teacher coverage − 0.03, which still blocks tie-dodging. Report B_cond
    as a sensitivity check under either option.
  - *Why it can wait for code but not for results.* The rule is applied only
    in the collector, after evaluation. Training, evaluation and run folders
    are the same whichever rule is chosen, so nothing needs rerunning if it
    changes. But it is a frozen definition (`decisions.md`, staff-requested
    and "fixed before running"). Choosing it after seeing which recipe it
    favours would look like moving the goalposts.
  - *Deadline.* Record the team decision (date, rule, reason) in
    `decisions.md` before anyone looks at E3 **test** metrics, ideally before
    the GPU sweep. Validation results seen while selecting T* do not count,
    because the frontier verdict is computed on test. Consider asking the TA,
    since the criterion was added for the staff.
  - *Collector.* `reports/collect_e3.py` computes and saves the matched
    verdict under both rules, and labels the one chosen in `decisions.md` as
    primary and the other as sensitivity. The H3 comparisons (all hard-label,
    similar coverage) are unlikely to be affected. Soft vs Text and anything
    against the teacher may be.

| Setting | Value |
|---|---|
| Models | Frozen Qwen2.5-7B-Instruct teacher; fresh Qwen2.5-1.5B-Instruct student for each run |
| Conditions | `soft-t1`, `soft-t2`, `soft-t4`, `swapfilter`, `rand-swapsize`, `strat-swapsize`; reference E1 `text__s0`–`text__s2` |
| Seeds and budget | Seeds 0, 1, 2; 500 optimizer steps × 32 presentation examples per step; micro-batch 2, passed explicitly (`--micro-batch 2`; the E1 script and `run_all.sh` default to 4); filtered tables cycle over more epochs |
| Model and prompt | bf16, SDPA, gradient checkpointing, prompt v1, right padding; seed before PEFT wrapping |
| LoRA | Rank 16, alpha 32, dropout 0.05; q/k/v/o and gate/up/down projections |
| Optimizer | AdamW, LR 1e-4, betas (0.9, 0.999), weight decay 0; 3% warmup then cosine to 10% of peak LR; clip gradients at 1.0 |
| Loss | Verdict-position A/B/C logits and temperature-scaled KL. Hard targets are one-hot with tau=1, equivalent to cross-entropy |
| Checkpoints | Save resume state every 30 minutes; evaluate the final-step adapter |

The pair count, update budget, microbatch, learning rate, and prompt version
above come from the downloaded Text run configs. The remaining fixed settings
come from Build Guide §3.3 and §10. Record the actual settings in every run.

## E1 parity (E3 must train and evaluate exactly like E1 Text)

E1 `text__s0`–`text__s2` are the reference for every recipe-vs-Text contrast,
so the E3 trainer and evaluator must reproduce E1's behaviour, including its
quirks. Otherwise a difference could come from the code, not the recipe.

**Keep exactly as in `experiments/kw-e1/03_train.py`:**
- verdict-only forward pass, `verdict_loss` (tau² · KL), LoRA config, seeding
  before PEFT wrapping, AdamW settings, `lr_lambda` warmup/cosine schedule;
- `make_epoch_micro_batches` / `build_micro_batch_schedule`, with the schedule
  RNG seeded by the training seed;
- gradient weighting in `backward_with_oom_retry`. Each micro-batch is
  weighted `len(idx) / accumulation_steps`, which makes the accumulated
  gradient micro-batch-size × the batch mean (2× at micro-batch 2), so
  clipping at 1.0 acts like clipping at about 0.5. Do not "fix" this unless
  the team also reruns E1 Text; log the decision in `decisions.md`.

**Allowed changes, because they leave an uninterrupted run unchanged.** Make
them in the E3 copy of the trainer (or in the promoted `src/` version), not in
`experiments/kw-e1/`, which belongs to the E1 owner; tell them about the
`SyntaxError` so they can fix their copy.
- Put `from __future__ import annotations` directly after the module
  docstring (the current `03_train.py` raises `SyntaxError`), and keep the
  `PYTORCH_CUDA_ALLOC_CONF` line before `import torch`. That setting changes
  only the memory allocator, not the numbers.
- Resume fixes (task C2), required by Build Guide §10.6. Each one runs only
  when resuming or only reads state (saving the CUDA RNG does not advance it),
  so a run that is never interrupted trains identically.
- Extra fields in `train_config.json`: Git SHA and package versions (required
  by Build Guide §0 rule 5 and §4.3; E1's configs lack them), `tau`, table
  size, epochs, input paths. No E1 script reads `train_config.json` back, so
  added keys break nothing.

**Evaluation:** same `VLLMJudge` path and settings as
`experiments/kw-e1/04_eval_trained.py` (`max_model_len = 2048 + 16`, LoRA
adapter loaded the same way, greedy primary, constrained sensitivity).

- [ ] Do not import across experiment folders: copy the trainer into
  `experiments/<initials>-e3/`, or promote it into `src/posbias/` with tests,
  agreed with the E2 owner.
- [ ] Parity check, CPU: the E3 Text builder rebuilds
  `runs/e1/text__s*/train_table.parquet` exactly (keys, order, targets), and
  the micro-batch schedule for (table, seed) matches E1's.
- [ ] Parity check, GPU (with the smoke run): rerun `text` seed 0 with the E3
  trainer for about 20 steps and compare per-step loss with
  `runs/e1/text__s0/train_log.jsonl` (equal up to bf16 nondeterminism).
- [ ] Confirm which commit produced the E1 Text runs, since their configs
  have no Git SHA; record it here.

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
`treated` is always `False` for E3 tables; subset membership is recorded in
`train_config.json`, not in the table. Join using keys, validate both orders
and reject missing or duplicate rows.
Join responses from the frozen pair table when using the E1 training tables.
Use `posbias.core` for prompt, verdict, and content/slot handling and
`posbias.metrics` for metric calculations.

## A. Soft labels and H2

- [x] Build all three Soft tables from per-presentation
  `softmax([lp_a, lp_b, lp_c] / T)` with `tau = T`. On CPU, check known
  probabilities, normalization, both orders, and an unchanged pair pool.
  *Status:* `experiments/kc-e3/training_table.py` (`build_soft_table`), fixture
  `check_soft` in `selfcheck.py`, checked by `03_build_soft_tables.py`. Same
  8,000 pairs and row order as Text; argmax label metrics equal Text's at every
  T. Expected label bias 0.192 / 0.170 / 0.120 and mean TIE probability
  0.078 / 0.101 / 0.152 for T = 1 / 2 / 4 (Text: 0.211 and 0.064).
- [ ] Record argmax label metrics and expected label bias
  `mean(p_FIRST - p_SECOND)` in `train_config.json`.
- [x] Fit H2 confidence terciles on teacher validation predictions before
  training and save to `data/teacher_v1/conf_bins.json`. Use T=1 restricted
  probabilities, convert to content space, average the two orders, then take
  the maximum averaged probability. Apply the saved cut points to test.
  `data/` is git-ignored, so upload `conf_bins.json` to the bucket. This can
  be done now from local `runs/e1/teacher__s0/eval/val/`.
  *Status:* `experiments/kc-e3/confidence.py` and `01_conf_bins.py`. Cut
  points on 3,251 val pairs: c1 = 0.6228, c2 = 0.9904 (1,084 / 1,083 / 1,084
  pairs). Test under the val cuts: 2,362 / 2,274 / 2,145 low / mid / high.
  Matches the literal §11.3 formula exactly. Generated locally on 2026-11-21
  at commit `41d347fd` and uploaded to
  `gs://fme-team-bucket/data/teacher_v1/conf_bins.json`.
- [ ] Select T* by highest seed-averaged validation agreement; break ties
  toward lower T. Apply §10.7 if Soft loss becomes NaN or diverges, or if
  every T has validation A below Base validation A minus 0.05. If triggered,
  keep Text primary and report Soft as attempted.
- [ ] Report low- and high-confidence Soft(T*) minus Text effects and their
  low-minus-high interaction on test B_pos and A.
- [ ] Because Soft targets keep the teacher's tie mass (about 6% of Text
  targets are TIE), report B_cond (B_pos excluding ties), tie rate and
  decisive-pair coverage next to B_pos for Soft vs Text, overall and per bin.

## B. SwapFilter, controls, and H3

- [x] Build SwapFilter on the real E1 Text pool using saved one-hot targets
  (built before the teacher train scores arrived; the scores' constrained
  verdicts match these targets on all 16,000 rows, so the set is unchanged).
  Convert both constrained verdicts
  to content and retain only pairs where both choose the same X or Y.
  Preserve the original one-hot targets and tau=1. Check that training-label
  B_pos and F_flip are exactly zero. Expected size from the E1 Text table:
  4,717 of 8,000 pairs (59%). SwapFilter is deterministic, so all three seeds
  train on the same set; only the training seed differs. State this in the
  report.
  *Status:* `experiments/kc-e3/subsets.py` (`swap_consistent_pair_ids`) and
  `training_table.py` (`load_text_pool`, `restrict_to_pairs`), checked by
  `02_build_hard_tables.py`. Result: 4,717 pairs; label B_pos, F_flip and tie
  rate 0; label A 0.736 (Text pool 0.614); targets identical to E1 Text. The
  pool's label metrics equal E1's `train_config.json` exactly, confirming the
  pool matches what E1 trained on.
- [x] Implement the size-matched control. Uniformly sample the same number of
  pairs without replacement from the full pool. Use a fresh selection
  generator built exactly as §9.4 (`sel = sha1(f"select|{seed}") % 2**32`),
  as §9.6 and §9.7 specify, separate from training randomness. Both controls
  start from the same `sel` but draw differently (one uniform draw vs per-stratum
  draws), which does not bias either, so no deviation needs logging. Check
  both orders, exact size, and reproducibility.
  *Status:* `experiments/kc-e3/subsets.py` (`random_subset_pair_ids`), checked
  by `02_build_hard_tables.py`. Jaccard overlap with SwapFilter 0.42 for s0–s2;
  label B_pos 0.202–0.216, close to the full Text pool's 0.211.
- [ ] Record epochs per run (S × E / table rows: 1.0 for Text, about 1.7 for
  the filtered tables) in `train_config.json`, and note in the report that
  repeated exposure is a confound shared by SwapFilter and both controls.
- [x] Implement the difficulty-matched control directly on the frozen teacher
  train scores, with a small known-answer fixture in
  `selfcheck.py` for the stratified sampling. Form train-set teacher
  confidence quintiles crossed with terciles of absolute response character
  length difference. Sample from each full stratum to match its SwapFilter
  count. Verify all counts and record Jaccard overlap with SwapFilter.
  *Status:* `experiments/kc-e3/subsets.py` (`difficulty_strata`,
  `stratified_subset_pair_ids`), fixture `check_stratified` in `selfcheck.py`,
  checked by `04_build_strat_tables.py`. Cut points fit on the 8,000-pair pool:
  confidence quintiles 0.514 / 0.715 / 0.968 / 0.999, length-difference
  terciles 233 / 681 characters. All 15 stratum counts equal SwapFilter's for
  s0–s2. **Jaccard with SwapFilter 0.878 / 0.879 / 0.877** (4,411 / 4,414 /
  4,409 of 4,717 pairs shared; rand-swapsize ≈ 0.42); label B_pos ≈ 0.023.
  Teacher confidence nearly determines swap consistency (SwapFilter keeps 0.7% of
  the lowest confidence quintile and 99.6% of the highest; 1,230 pairs sit in
  strata it keeps whole), so this control can barely separate consistency from
  difficulty. Raise with the team; log any resulting decision in `decisions.md`.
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
  uninterrupted run. Keep each condition/seed checkpoint isolated. Known gaps
  in the E1 trainer to close:
  - `load_checkpoint` never reloads the saved adapter weights, so a resumed
    run starts from a fresh LoRA;
  - the CUDA RNG state is not saved (LoRA dropout);
  - a checkpoint can be written mid-accumulation, so on resume the partial
    gradients are lost and those micro-batches are skipped. Save only at
    optimizer-step boundaries;
  - `train_log.jsonl` is opened in append mode, so a resume duplicates steps.
    Truncate it to the resumed step.

  None of these affected E1: its logs have exactly 500 steps, so no run resumed.
- [ ] Adapt the E1 vLLM evaluator to E3 run paths. Evaluate val, test, and
  MT-Bench OOD using a separate process from training and the shared prompt
  and verdict definitions.
- [ ] When GPU work is authorized, smoke-test one soft and one hard recipe
  through training, adapter loading, evaluation, and artifact generation.
  Confirm finite loss and complete §4.3 outputs before the sweep.
- [ ] Compute plan: each E1 Text run took about 1.9 GPU-h (6,705 s), so 18 E3
  runs are about 34 GPU-h of training, plus about 6 GPU-h of val/test/OOD
  evaluation. That is above the abstract's ~30 GPU-h line for E3. Split the
  sweep across teammates' VMs and record GPU-hours in every config.

## E5 OOD setup and handoff

- [ ] Give the E3 evaluator an evaluation-only CLI that accepts a condition,
  seed, and split, including `--split ood`. Load the final adapter from the
  existing run folder and fail with its path if it is missing. Document the
  single-run command and how to run it across all six recipes and three seeds.
- [ ] Read the frozen MT-Bench pairs from `data/pairs_v1.parquet` using
  `split == "ood"` (910 pairs, both orders). Use the same vLLM scoring path,
  prompt, verdict tokens and decoding as Arena evaluation (greedy primary,
  constrained sensitivity). T is a training temperature only: never rescale
  logits at evaluation. Evaluate all six recipes on OOD. For the Soft row of
  the E5 table, use the Soft(T*) runs, where T* is the value already chosen on
  Arena validation. Never choose or change T*, filters or any setting on OOD.
- [ ] MT-Bench labels include human ties (majority TIE or no majority). Use
  the same `posbias.metrics` handling as E1 (ties are excluded from A's
  denominator) and report the number of decisive OOD pairs with every OOD
  table, because OOD CIs will be wide.
- [ ] Save each result to the source run's `eval/ood/` using the §4.3 contract.
  Reference existing E1 Text and teacher OOD outputs directly. Document the
  required inputs and how to rerun a missing split independently. On the GPU
  smoke run, verify a saved adapter can be evaluated by itself and that its
  OOD pair IDs and orders match the frozen split and E1 baseline.
- [ ] Let the E3 report collector accept `--split test` or `--split ood` so
  E5 can reproduce the E3 recipe contrasts with the same paired statistics.
  Hand off the OOD artifacts and collector command for the E5 sign-agreement
  table. Compare each effect's sign with the Arena test result and report
  whether the OOD confidence interval excludes zero. OOD bootstrap clusters
  are MT-Bench questions (`prompt_id = mtb-q<id>`); there are only about 80,
  so say so next to the intervals.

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
- [ ] Generalize the paired bootstrap beyond B_pos. The only paired version
  is in `experiments/kw-e1/05_collect_e1.py` and covers B_pos at 95%;
  `posbias.metrics.bootstrap_ci` is unpaired. E3 needs A, F_flip, B_cond,
  coverage, per-confidence-bin metrics, and the 90% interval for §12.5.
  Promote it into `src/posbias/metrics.py` with tests, coordinated with the
  analysis owner.
- [ ] Frontier analysis (§12.6, the abstract's headline): plot A against
  |B_pos| for every recipe, Text and the teacher. For each recipe, report the
  matched-to-teacher verdict and whether |B_pos| is lower than the teacher's
  with a paired CI excluding 0, using the coverage rule decided above. E1
  sets the bar: teacher B_pos +0.221, Text +0.288.
- [ ] Report test B_pos, F_flip, and A with verdict rates, invalid rate,
  and decisive-pair coverage. Use greedy as primary and constrained as
  sensitivity. Preserve label metrics for the unified figure and hand off
  OOD evaluations to E5.
- [ ] Share run artifacts through the team bucket and keep only code and
  aggregate reports in Git. Keep raw data, teacher scores, adapters,
  checkpoints, and `.env` out of Git.

E3 is done when a teammate can reproduce the recipe table and H2/H3 results
from the 18 verified run folders and the referenced E1 artifacts.
