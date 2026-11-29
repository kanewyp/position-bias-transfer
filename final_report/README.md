# Final report material

This folder holds the final, checked conclusions for every experiment and everything needed to write
the project report. One file per experiment; each was added on its own branch (`final/e1` …
`final/e5`, stacked in that order) and the stack is merged into `main` at the end.

| File | Experiment | Answers | Status | Headline |
|---|---|---|---|---|
| [E1.md](E1.md) | Bias decomposition: Base / Gold / Text / Teacher | descriptive | **final** | The student inherits all of the teacher's position bias and amplifies it in distribution (T = +0.074; moderate evidence; not seen OOD) |
| [E2.md](E2.md) | Label-corruption dose–response (directional vs noise) | H1 | **final** | H1 supported: directional label bias is amplified about 2× (E_pos > 0 at every dose; slope +1.09); greedy B_pos saturates from q = 50%, but the log-odds position component keeps rising while content ranking is preserved |
| [E3.md](E3.md) | Distillation recipes: Text, Soft(T), SwapFilter, controls | H2, H3 | **final** (one supplementary control incomplete) | H3 supported: SwapFilter is matched in agreement to Text and to a size-matched random subset and cuts F_flip by 0.26 and 0.23 (B_pos 0.046 vs 0.288); H2 not supported (Soft − Text ≈ 0.01); student bias tracks training-label bias; no student can be matched to the teacher under the frozen rule (teacher ties), but SwapFilter matches it once ties are neutralised |
| [E4.md](E4.md) | Throughput and cost | practicality | **final** | Distilled 1.5B judges are 3.5× faster and 71% cheaper per judgment than the 7B teacher on one L4 (112 s vs 390 s for 2,000 judgments); the recipe does not change serving cost, so SwapFilter's bias reduction is free at inference; training-inclusive break-even is about 33–41k pairs |
| E5.md | MT-Bench (OOD) replication | robustness | pending (`final/e5`) | |

## Project in one paragraph

We study whether position bias, a judge preferring whichever response is shown first, passes from
an LLM teacher judge (Qwen2.5-7B-Instruct) to a smaller student judge (Qwen2.5-1.5B-Instruct, LoRA)
during verdict distillation on Chatbot Arena pairs, and which training recipes prevent it. Every pair
is judged in both orders. The primary metric is B_pos (first-slot minus second-slot rate); F_flip,
human agreement A, tie/invalid rates and decisive-pair coverage are reported throughout.

Hypotheses (docs/PROJECT_GUIDE.md):
- **H1:** more first-position preference in the training labels → monotonically more in the
  student (E2).
- **H2:** text and logit distillation produce different position-bias and agreement outcomes,
  particularly on low-confidence teacher judgments (E3).
- **H3:** swap-consistency filtering reduces order inconsistency versus unfiltered training, at
  matched agreement (E3).

## Conventions used in every file

- **Splits.** Arena val (3,251 pairs) is used only for selection. Arena test (6,781 pairs, 6,217
  prompts) is the primary evaluation. MT-Bench turn 1 (910 pairs) is OOD.
- **Verdicts.** Greedy verdict after the forced prefix `[[` (A = first, B = second, C = tie).
- **Point estimates.** A condition's value is the mean over its training seeds.
- **Bootstrap CIs.** 95% paired, prompt-clustered bootstrap (2,000 replicates). These CIs cover
  test-sample noise only, so they are always shown next to seed SDs or a seed-aware interval.
- **Primary vs post-hoc.** Analyses added after seeing results are labelled post-hoc or exploratory.
  The frozen rules remain the primary verdicts.

## Cross-cutting limitations (cite once in the report)

- **Exact verdict ties.** In bf16, lp_A sometimes equals lp_B exactly and greedy decoding resolves it
  to FIRST. The effect is bounded by each condition's exact-tie rate (E1 §7) and only moves verdicts
  toward FIRST.
- **Coverage confound with the teacher.**
  - *Cause:* the teacher answers tie on about 6.5% of presentations (coverage 0.886), while
    students rarely do.
  - *Consequence:* the frozen matched-agreement rule (§12.5: |coverage gap| ≤ 0.03) therefore
    cannot match any student to the teacher.
  - *Mitigation:* E3 adds coverage-robust sensitivity checks.
- **Single setup.** One teacher, one student family, one prompt, 8,000 training pairs and
  verdict-only distillation. Human votes are a noisy reference.

## Where the underlying artefacts live

- **Code:** `experiments/<owner>-<topic>/`; shared library code in `src/posbias/` (tests in `tests/`).
- **Machine-readable results:** `reports/*.json`. Each experiment file names its exact sources.
- **Runs:** `gs://fme-team-bucket/runs/<e1|e2|e3|…>/`. Never commit runs, adapters or data.
- **Decision history:** `docs/decisions.md`, newest first.
