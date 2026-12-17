# Decisions

Source of truth: the project abstract. Tags: **(abstract)** = stated in the abstract;
**(staff)** = added to answer the course staff's comments; **(impl)** = implementation choice the
abstract leaves open. Full rules: BUILD_GUIDE.md §3; metric definitions: writeup/METRICS.md.

## Frozen definitions (change only with team agreement + a log line)
- **Models (abstract):** teacher Qwen2.5-7B-Instruct, frozen, served with vLLM; student
  Qwen2.5-1.5B-Instruct trained with LoRA from one fixed checkpoint under a matched update budget.
- **Data (abstract):** Chatbot Arena Human Preference 55k, deduplicated, split by prompt into
  train/val/in-distribution test; MT-Bench Human Judgments (turn 1) held out as OOD.
  (impl) single-turn Arena pairs with a decisive human vote; 70/10/20 split; drop (never truncate)
  pairs over the token limit in either order; MT-Bench votes by majority; Arena prompts overlapping
  MT-Bench removed; MT-Bench pair IDs include the unordered model pair to distinguish repeated
  response text across different comparisons.
- **Presentations (abstract):** every pair is judged in both orders, in training and evaluation.
- **Verdict (impl):** forced assistant prefix `[[`; next token A=FIRST, B=SECOND, C=TIE. A greedy token
  outside {A,B,C} = INVALID (primary). Argmax over {A,B,C} = constrained (sensitivity; also the Text label).
- **Metrics (abstract):** primary B_pos (first minus second selection rate, ties zero); secondary
  F_flip (choice reversal); reported throughout: human agreement A, A/B/Tie rates, invalid rate,
  decisive-pair coverage. (staff) A counts ties and invalid outputs as failures on decisive human
  labels. (impl) A_half scores a TIE verdict 1/2 and is the agreement score for model comparisons.
  Exact formulas: `src/posbias/metrics.py`.
- **E2 corruption (staff):** unit of q = fraction of decisive train *pairs*; one permutation per seed;
  treated = first round(q*|D|) pairs (nested across q); directional = FIRST in both orders;
  noise = alternate FIRST/SECOND along the permutation; same treated pairs in both conditions, so both
  flip exactly one of the two presentations of every treated pair (equal disagreement with gold).
  Training-label B_pos = q (directional) and ~0 (noise). q=0 is the Gold condition.
- **Text vs logit (abstract + staff):** teacher probabilities = vLLM log-probs of A/B/C after `[[`,
  per order (never order-averaged for training); Soft(T) target = softmax(logprobs / T) over A/B/C,
  T in {1, 2, 4}; loss = T^2 * KL at the verdict position only; Text = same loss with the one-hot
  argmax target. Same pairs, prompt, LoRA, optimizer, steps, batch, seeds for every condition.
  T* chosen by validation A. Low-confidence = bottom tercile of order-averaged teacher max probability
  (cut points fit on val).
- **Bias-aware recipe (abstract + staff):** Text on teacher swap-consistent decisive pairs vs a
  size-matched random subset (abstract) and a difficulty-matched subset sampled within teacher-confidence
  x length-gap strata (staff); a within-order confidence control (impl, below).
- **Statistics (abstract + staff):** bootstrap CIs clustered by prompt (paired when comparing runs on
  the same pairs); a condition's value is its mean over training seeds.
- **Matched agreement (impl):** treated a vs reference b on A_half; matched if the 90% paired CI of
  (A_half_a - A_half_b) lies above -0.02 and coverage_a >= coverage_b - 0.03; inferior if it lies
  below -0.02; otherwise inconclusive (`posbias.metrics.matched_agreement`). "Below the teacher" =
  matched to the teacher and the 95% CI of the |B_pos| difference below 0.
- **Selection (abstract):** temperatures and filters chosen on validation only.

## Implementation parameters
| ID | Parameter | Value |
|---|---|---|
| D2 | Max prompt tokens | 2048 |
| D4 | Train pairs N / steps / effective batch | 8000 / 500 / 32 |
| D11 | Learning rate | 1e-4 |
| D12 | Arena scope | single-turn, decisive human votes only |

## Log (newest first; one line each: date - decision - why)
- 2026-12-17 - Final submission layout - readable for graders, reproducible without the team bucket:
  - experiment folders renamed (kw-data-freeze -> data_freeze, kw-pilot -> pilot, kw-e1 -> e1_transmission,
    nw-e2-corruption -> e2_label_corruption, kw-logit-decomp -> e2_logit_decomposition, kc-e3 ->
    e3_training_tables, xf-e3-pipeline -> e3_train_eval, js-e3-analysis -> e3_analysis,
    xf-e3-within-results -> e3_within_order_control, xf-e4-efficiency -> e4_efficiency, kw-final-runs ->
    final_runs); paths in older log lines now use the new names. Team branches kept as archive/* tags.
  - Frozen data and saved runs (no adapters, no logs) published as v1.0-submission release assets;
    scripts/download_artifacts.sh and scripts/reproduce_cpu.sh recompute every reported number on CPU.
  - Code changes for reproduction only, no change to any result: E3 analysis reads a local mirror
    (collect_results --local-root now feeds Steps 2-4; step4 --check ignores line endings, as git stores
    LF); run_formal.py --any-commit; run_group.sh NO_UPLOAD=1.
  - Removed internal planning and team-process docs (report/presentation guides, E3 build plan, team setup,
    quickstart, privacy checklist, agent instructions, pre-results slide deck); still in git history.
- 2026-12-03 - Outcome of the 18 final runs (reports/final_runs.md; all at b9ac4bf, 500 steps, no fallbacks):
  - SwapAvg: the 2026-12-02 rule is met for both formats on test, and also on val and OOD. Soft vs
    Soft-T1: matched, d|B_pos| -0.234, dF_flip -0.238. Hard vs Text: matched, -0.247, -0.265. SwapAvg and
    SwapFilter are not separated at seed level on val and test (OOD: SwapAvg-hard A_half 0.010 lower, seed-t
    [-0.019, -0.001]); agreement with the teacher is inconclusive on OOD.
  - New doses vs the logged predictions (test): B_pos 12.5% +0.216 (predicted +0.195) and 37.5% +0.871
    (predicted +0.748, outside the seed-t interval [+0.805, +0.936]: under-predicted). Position log-odds
    +0.318 and +0.884 (predicted +0.347 and +0.944, inside). Claim used: the position log-odds rise
    approximately linearly below saturation; greedy B_pos accelerates and then saturates.
  - Post-hoc exact-tie check (final_runs.md, Diagnostics): ties (greedy says FIRST) raise the observed B_pos
    of the dir students by 0.04-0.06 below q = 50% and SwapAvg-soft's by 0.03; no verdict changes. The
    student's ~2x greedy B_pos at low dose is mostly argmax on uncertain pairs, not over-learning.
  - collect_e2.py and decompose.py keep the four frozen doses, so H1's slope and verdict are unchanged.
  - H2 wording is "no difference detected", not "tight null": the same-seed t interval of Soft-T4 - Text
    B_pos on test is [-0.139, +0.120].
- 2026-12-02 - Final additions, 18 runs (experiments/final_runs/), written BEFORE any of them was trained:
  - E3 `swapavg-soft` and `swapavg-hard`, s0-s2 (new conditions; Soft(T) itself stays per-order, never
    averaged): the teacher's T = 1 A/B/C probabilities averaged over the two orders by response, then
    given back in each presentation's slots. Same 8,000 pairs, row order, tau and budget as Soft-T1 /
    Text. hard = one-hot argmax in content space; an exact x = y draw (2 pairs) becomes TIE. Why: H2 (label
    format) and H3 (removing position-driven labels) become one format x averaging design.
  - Rule, on test, for each format (soft: vs Soft-T1; hard: vs Text): averaging "reduces position bias at
    matched agreement" if the matched-agreement rule says matched and the 95% paired CIs of both
    d|B_pos| and dF_flip lie below 0. Both formats are reported whatever the outcome; seed SDs are shown
    next to every interval. Comparisons with SwapFilter and the Teacher are secondary; val and OOD are
    reported with the same rule.
  - E2 `dir-q12.5` and `dir-q37.5`, s0-s5, directional only: 0/12.5/25/37.5/50% is an even grid below the
    ceiling. Reverses 2026-12-01 "not run". Without noise runs there is no E_pos at these doses; H1's
    frozen criteria and verdict are unchanged. Prediction from Gold (analyze.py, nothing fitted to E2),
    test: B_pos +0.195 and +0.748; mean position log-odds +0.347 and +0.944. Report observed next to
    predicted with seed SDs. Allowed claim if it fits: "rises with the dose and is approximately linear
    before saturation". Not allowed: "proved linear" or "better than a straight line" (2q differs from the
    prediction by at most 0.055, about two seed-level standard errors at best).
  - Post-hoc CPU analyses of saved runs: Offset and TwoPass baselines, the E2 prediction at the four old
    doses. Labelled exploratory. "Below its teacher" is worded as "the single-pass teacher", because
    the TwoPass teacher has higher agreement (test A_half 0.673 vs SwapFilter 0.642).
  - Seed counts: E3 stays at three per recipe; not extended to six (main E3 effects exceed seed noise).
- 2026-12-01 - E3 within-order confidence control (`strat-within-swapsize`, s0-s2, val/test/OOD;
  reports/e3_within_confidence_three_seed.md) is part of E3: on test it behaves like the random
  subset (A 0.609, B_pos 0.256, F_flip 0.361); SwapFilter is matched to it on val, test and OOD
  (test dF_flip -0.219, dB_pos -0.211) - the SwapFilter gain is attributed to removing
  position-driven labels, not to easier pairs. Runs: gs://fme-team-bucket/runs/e3/strat-within-swapsize__s*.
- 2026-12-01 - E2 denser low-dose grid (q = 12.5/37.5%) not run; reported as future work - H1 needs
  monotonicity, which the four doses and the log-odds decomposition already establish.
- 2026-11-29 - E1 verdict with six Gold seeds and three Text seeds: amplified, moderate evidence.
  T = +0.074; test-noise CI [+0.060, +0.088] and the seed-aware normal interval [+0.007, +0.141]
  exclude 0; leave-one-Gold-seed-out T is positive 6 of 6 and 15 of 18 Text x Gold pairings are
  positive; the small-sample t interval [-0.010, +0.158] is reported as sensitivity; MT-Bench
  T = -0.025 (transmitted).
- 2026-11-28 - Verdict log-odds decomposition (posbias.metrics.logit_table / logit_decomposition;
  experiments/e2_logit_decomposition/decompose.py) for E1 and E2, an exploratory secondary analysis: position
  component = mean of (m_XY + m_YX)/2 with m = lp_a - lp_b, content component = (m_XY - m_YX)/2 scored
  as AUC against the human label, std_shift = position shift / content SD; the dir position-shift slope
  uses q <= 0.75 (q = 1 labels are fit perfectly, so its logits are unbounded) - greedy B_pos saturates
  from q = 0.5; B_pos and E_pos remain the primary results.
- 2026-11-27 - E2 has six seeds for every condition (s0-s5 for q = 0.25-1.0, both modes; q = 0 is
  Gold s0-s5) - every run is reported. E1 Text and the E3 recipes use three seeds (Text seed SD 0.014).
- 2026-11-25 - E1 Gold has six seeds (s0-s5); Base and Teacher are deterministic greedy evaluations -
  Gold's seed SD dominates the seed-aware uncertainty of T; unequal seed counts are valid because each
  condition enters as its own seed mean.
- 2026-11-25 - Exact A=B verdict log-prob ties (greedy resolves them to FIRST) are reported as a
  bounded limitation, not corrected - the artifact only moves verdicts toward FIRST and is bounded by
  each condition's exact-tie rate, so Text - Gold, T and E2's E_pos are conservative, while Gold's and
  Base's small positive B_pos are not claimed as real.
- 2026-11-24 - E3 within-order confidence control `strat-within-swapsize`: confidence = mean of the
  two per-order maximum T=1 restricted-slot probabilities; full pool (including ties), 5x3 stratified
  sampling matched to SwapFilter's counts, hard labels and the same training budget. The H2 confidence
  definition is unchanged.
- 2026-11-22 - Gold retrain reproduces the original runs (s1/s2 within 0.007 B_pos and 0.001 A; 98%
  identical verdicts) - E1 uses the retrained Gold.
- 2026-11-21 - Trainer: posbias.train with GRAD_SCALING="mean", micro_batch=2 for Gold, E2 and E3
  (identical to the original E1 trainer at d8d9050) - one gradient rule across experiments.
- 2026-11-21 - All Gold seeds trained with posbias.train (experiments/e1_transmission/06_retrain_gold.py) into
  runs/e1/gold__s*; E1 text__s{0,1,2} (500 steps each, no resume) are E1 Text and the E3 Text baseline.
- 2026-11-14 - MT-Bench pair IDs include the unordered model pair because identical response text can
  occur in distinct judged comparisons - preserve unique evaluation pairs.
- 2026-11-13 - Difficulty-matched control added to E3 next to the size-matched one - staff comment.
- 2026-11-13 - q = 0 is shared by both E2 modes and equals E1 Gold - staff comment on compute.
- 2026-11-13 - All VMs g2-standard-4 (1x L4, ~$0.71/h, us-central1, as in the abstract); image
  common-cu129-ubuntu-2204-nvidia-580 (CUDA 13 wheels need driver 580).
