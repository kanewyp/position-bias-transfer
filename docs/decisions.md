# Decisions

Source of truth: the project abstract. Tags: **(abstract)** = stated in the abstract;
**(staff)** = added to answer the course staff's comments; **(impl)** = implementation choice the
abstract leaves open. Full rules: BUILD_GUIDE.md §3.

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
  labels. Exact formulas: `src/posbias/metrics.py`.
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
  x length-gap strata (staff).
- **Statistics (abstract + staff):** three seeds per key condition; bootstrap CIs clustered by prompt
  (paired when comparing runs on the same pairs). Matched agreement: lower 90% paired bound of
  (A_a - A_b) > -0.02 and decisive-pair coverage within 3 points.
- **Selection (abstract):** temperatures and filters chosen on validation only.

## Open implementation choices (owner, decide by)
| ID | Question | Default | Owner | By |
|---|---|---|---|---|
| D2 | Max prompt tokens | 2048 | 1 person | Nov 15 |
| D4 | Train pairs N / steps / effective batch | 8000 / 500 / 32 (pilot sets) | 1 person | Nov 15 pilot |
| D11 | Learning rate | 1e-4 (pilot grid 5e-5, 1e-4, 2e-4 on Text, val A) | 1 person | Nov 16 |
| D12 | Arena scope | single-turn, decisive human votes only | 1 person | Nov 15 |

## Log (newest first; one line each: date - decision - why)
- 2026-11-29 - Final E1 verdict with six Gold seeds (s0-s5) and three Text seeds: amplified, moderate evidence. T = +0.074; test-noise CI [+0.060, +0.088] (official 12.4 rule) and the collector's seed-aware normal interval [+0.007, +0.141] both exclude 0; leave-one-Gold-seed-out T is positive for 6 of 6 and 15 of 18 Text x Gold pairings are positive. A small-sample t interval [-0.010, +0.158] is reported as sensitivity, and the MT-Bench point estimate (T = -0.025) does not show amplification. Supersedes the 2026-11-22 "transmitted" wording, which rested on three Gold seeds - the added seeds were decided before their results existed; final write-up in final_report/E1.md.
- 2026-11-28 - Exploratory secondary analysis, added after seeing the E2 results: verdict log-odds decomposition (posbias.metrics.logit_table / logit_decomposition; experiments/kw-logit-decomp/decompose.py) for E1 and E2 on test and OOD - position component = mean of (m_XY + m_YX)/2 with m = lp_a - lp_b, content component = (m_XY - m_YX)/2 scored as AUC against the human label, std_shift = position shift / content SD for comparing models with different logit scales; the dir position-shift slope uses q <= 0.75 (q = 1 labels are fit perfectly, so its logits are unbounded) - greedy B_pos is capped at 1 and saturates from q = 0.5, which hides whether the student's position preference keeps growing and whether it still uses content; B_pos and E_pos remain the primary results.
- 2026-11-27 - E2 extended to six seeds for every condition: s3-s5 added for q = 0.5, 0.75 and 1.0, both modes (18 runs; run_extra_seeds.sh with QS="0.5 0.75 1.0", all from commit a001fb3), so every E2 cell, including q = 0 (Gold), has seeds 0-5 - settles the question left open on 2026-11-25; decided before any of these 18 runs existed, and every run is reported. E1 Text and the E3 conditions stay at three seeds (Text seed SD 0.014 adds little uncertainty).
- 2026-11-25 - Extra seeds, decided before anyone on the team saw any E1 s3-s5 or E2 result: E1 Gold gets s3-s5 (six seeds; experiments/kw-e1/06_retrain_gold.py) and E2 adds s3-s5 for dir-q25 and noise-q25 (six runs; train_e2.py); E2 uses all six Gold seeds as q = 0. Text stays at s0-s2; Base and Teacher are deterministic greedy evaluations and need no seeds. Whether to add s3-s5 for the other 18 E2 runs (q = 50/75/100, both modes) is decided and logged before anyone looks at E2 results, and every run that exists is reported - Gold's seed SD (0.053) is about four times Text's and dominates the seed-aware uncertainty of T and of E2's q = 0; the lowest dose is where E2's dose effect is smallest relative to seed noise; unequal seed counts are valid because each condition enters as its own seed mean.
- 2026-11-25 - Exact A=B verdict log-prob ties (greedy resolves them to FIRST) and the coverage confound of the 12.5 matched-agreement rule are reported as limitations with next steps, not corrected - no time to validate a tie-breaking rule; the artifact only moves verdicts toward FIRST and is bounded by each condition's exact-tie rate, so Text - Gold, T and E2's E_pos are conservative, while Gold's and Base's small positive B_pos are not claimed as real.
- 2026-11-24 - User requested an additive E3 sensitivity control `strat-within-swapsize`: use mean per-order maximum T=1 restricted-slot probability for confidence, keeping the original full pool (including ties), 5x3 stratified sampling, hard labels and training budget. Preserve the original control and H2 confidence definition; this post-results addition is exploratory, not a replacement for the frozen confirmatory design. Code implementation only; no training authorized or launched.
- 2026-11-22 - Gold retrain passed the reproducibility check (new vs original s1/s2 within 0.007 B_pos and 0.001 A; 98% identical verdicts) - E1 now uses the retrained Gold; T is reported as "transmitted" because the rule's amplified/attenuated label flips with Gold seed noise (reports/e1.md §3).
- 2026-11-21 - The original E1 runs were trained with experiments/kw-e1/03_train.py at d8d9050 (true batch-mean gradients, micro_batch 2); the file at 59135da rescales gradients by micro_batch and does not compile - posbias.train with GRAD_SCALING="mean", micro_batch=2 is the trainer for E1 reruns, E2 and E3; never rerun 03_train.py.
- 2026-11-21 - Original E1 gold__s0 invalid: resumed at step 266 from a micro_batch-4 checkpoint without restoring LoRA weights (old resume bug) - all three Gold seeds retrained with posbias.train (experiments/kw-e1/06_retrain_gold.py) into the canonical runs/e1/gold__s*; originals archived at runs/e1/_superseded/gold__s* (s1/s2 are the reproducibility check).
- 2026-11-21 - Original E1 text__s{0,1,2} valid (no resume, 500 logged steps each) - kept as E1 Text and reused as the E3 Text baseline.
- 2026-11-14 - MT-Bench pair IDs include the unordered model pair because identical response text can occur in distinct judged comparisons - preserve unique evaluation pairs.
- 2026-11-13 - Abstract is the source of truth; planning-note deviations reverted (teacher is
  Qwen2.5-7B-Instruct, one VM type, abstract metric hierarchy and timeline) - team decision.
- 2026-11-13 - Difficulty-matched control added to E3 next to the size-matched one - staff comment.
- 2026-11-13 - E2 is 27 runs, not 30: q=0 is identical for both modes and equals E1 Gold - staff
  comment on compute.
- 2026-11-13 - Lean repo (core + one reference script) instead of a full skeleton - delivery speed.
- 2026-11-13 - All VMs g2-standard-4 (1x L4, ~$0.71/h, us-central1, as in the abstract); image
  common-cu129-ubuntu-2204-nvidia-580 (CUDA 13 wheels need driver 580). g2-standard-8 only if the
  7B teacher fails to load with 16 GB RAM.

## Midpoint office-hour questions (2026-11-16)

Context: data preparation and the tested evaluation skeleton are ready, but no model experiments
have been run. These are questions for guidance, not changes to the frozen plan.

1. **What should be our main contribution, and what should we prioritize?**
   We have bias transmission (E1), controlled corruption (E2), training recipes (E3), efficiency
   (E4), and OOD evaluation (E5). Given the remaining time, which evidence would make the strongest
   coherent project, and what should remain supporting work if compute is tight?

2. **Does our E2 control isolate position bias well enough?**
   Directional and noise conditions change equally many labels on the same pairs. However,
   both make treated pairs order-inconsistent, while directional labels also make FIRST more common.
   Is this sufficient to study learning position preference, and where should we stop short of
   claiming it explains bias transfer from a real teacher?

3. **Is verdict-only distillation the right scope for our research claim?**
   Both recipes train only the A/B/C verdict: Text uses a one-hot target; Soft uses teacher
   probabilities over those three tokens, not rationales or full-vocabulary targets. Is this a
   meaningful hard-vs-soft distillation comparison for LLM judges, and how should we frame its limits?

4. **Are the filtering controls convincing enough?**
   Swap filtering keeps consistent teacher decisions, which may also select easier or different
   examples. We control subset size, teacher confidence, and response-length gap. What important
   alternative explanation could remain if filtering improves bias and human agreement?

5. **How should we interpret weak or negative findings?**
   A teacher may have little net first-position preference, or opposite preferences may cancel
   across questions even when swap reversals are common. With B_pos primary and F_flip secondary,
   what evidence would justify a useful conclusion rather than a claim that the judge is unbiased?
