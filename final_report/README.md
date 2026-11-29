# Final report material

This folder holds the final, checked conclusions for every experiment and everything needed to write
the project report. There is one file per experiment. Each was added on its own branch (`final/e1`
… `final/e5`, stacked in that order), and the stack is merged into `main` at the end (see the last
section).

| File | Experiment | Answers | Status | Headline |
|---|---|---|---|---|
| [E1.md](E1.md) | Bias decomposition: Base / Gold / Text / Teacher | descriptive | **final** | The student inherits all of the teacher's position bias and amplifies it in distribution (T = +0.074; moderate evidence); out of distribution it is transmitted, not amplified |
| [E2.md](E2.md) | Label-corruption dose–response (directional vs noise) | H1 | **final** | H1 supported: directional label bias is amplified about 2× (E_pos > 0 at every dose; slope +1.09). Greedy B_pos saturates from q = 50%, but the log-odds position component keeps rising while content ranking is preserved |
| [E3.md](E3.md) | Distillation recipes: Text, Soft(T), SwapFilter, controls | H2, H3 | **final** (one supplementary control incomplete) | H3 supported: SwapFilter is matched in agreement to Text and to a size-matched random subset and cuts F_flip by 0.26 and 0.23 (B_pos 0.046 vs 0.288). H2 not supported (Soft − Text ≈ 0.01). Student bias tracks training-label bias |
| [E4.md](E4.md) | Throughput and cost | practicality | **final** | Distilled 1.5B judges are 3.5× faster and 71% cheaper per judgment than the 7B teacher on one L4. The recipe does not change serving cost, so SwapFilter's bias reduction is free at inference. Training-inclusive break-even is about 33–41k pairs |
| [E5.md](E5.md) | MT-Bench (OOD) replication | robustness | **final** | Transmission, E2's causal dose–response and mechanism, the H2 null and SwapFilter's effect sizes all replicate. Amplification, the formal matched verdicts and "as good as the teacher" do not |

## Project in one paragraph

We study whether position bias passes from an LLM teacher judge (Qwen2.5-7B-Instruct) to a smaller
student judge (Qwen2.5-1.5B-Instruct, LoRA) during verdict distillation on Chatbot Arena pairs, and
which training recipes prevent it. Position bias here means a judge preferring whichever response
is shown first. Every pair is judged in both orders. The primary metric is B_pos, the first-slot
minus second-slot rate. F_flip, human agreement A, tie and invalid rates, and decisive-pair coverage
are reported throughout.

## Answers to the research questions

| Question | Answer | Evidence | Strength |
|---|---|---|---|
| **E1:** is the teacher's bias transmitted, amplified or attenuated? | **Transmitted fully; amplified in distribution.** | Text − Gold = +0.295 (133% of the teacher's +0.221), T = +0.074 [+0.060, +0.088], seed-aware [+0.007, +0.141]. OOD: T = −0.025 [−0.078, +0.027] | transmission: strong; amplification: moderate, in distribution only |
| **H1:** does more label bias give monotonically more student bias? | **Yes.** | E_pos > 0 at every dose (seed-level CIs exclude 0), slope +1.086 [+1.080, +1.092]. The greedy curve saturates at q = 50%, but the logit position component rises monotonically (+2.64 logits per unit q) | strong; replicates OOD |
| **H2:** do text and soft distillation differ, especially on low-confidence judgments? | **No (null).** | Soft-T4 − Text: B_pos −0.010, A +0.004, smaller than seed spread; no low-confidence interaction | strong null; replicates OOD |
| **H3:** does swap-consistency filtering reduce order inconsistency at matched agreement? | **Yes.** | vs Text: F_flip −0.258, B_pos −0.242, A +0.038, frozen match passes; vs random subset: F_flip −0.226 | strong on test. OOD effect replicates, but the formal match fails because SwapFilter never abstains |
| **E4:** is the student practical? | **Yes.** | 3.5× throughput, −71% cost per judgment; recipe-independent | single setup (L4, vLLM) |
| **E5:** do findings hold OOD? | **Mostly.** | See the E5 scorecard | — |

## How the findings fit together (story for the report)

1. **The problem (E1).** Distilling a position-biased teacher gives a student that is at least as
   biased. Training on human labels instead gives an unbiased and more accurate student, so the bias
   comes from the teacher's labels, not from the student model or the training procedure.
2. **The mechanism (E2).** Directional label bias causes student bias, while matched random label
   noise does not. A small student absorbs a content-free "pick first" shortcut very efficiently,
   about 2× at low contamination. The log-odds decomposition shows how. Biased labels add a position
   offset that grows with the bias, and the student's content judgement stays largely intact.
   Greedy accuracy collapses once the offset exceeds the content margins.
3. **The fix (E3).**
   - *Soft targets do not help.* They carry the teacher's order-dependent probabilities and
     therefore the same bias.
   - *Removing the biased labels does help.* Keeping only pairs the teacher judges consistently in
     both orders removes almost all student bias and raises agreement. Across recipes, student bias
     follows training-label bias, which is the same relationship E2 established causally.
4. **Practicality (E4).** The debiased student costs exactly as much to serve as any other
   distilled student, which is 3.5× cheaper than the teacher.
5. **Robustness (E5).** The causal and recipe-level conclusions survive the shift to MT-Bench. The
   claims that depend on small margins against the teacher (amplification; "as accurate as the
   teacher") do not.

## Material for writing the report

**Results paragraphs.** Each experiment file has a ready-to-adapt "suggested results paragraph"
(E1 §9, E2 §11, E3 §11, E4 §7). E5 §4 says which claims need an OOD caveat.

**Tables:**
- E1 §3 (four-judge decomposition) and §4 (T and robustness).
- E2 §3 (dose–response) and §4 (E_pos and H1 criteria).
- E3 §3 (recipes) and §5 (H3 matched verdicts).
- E4 §3 (timing and cost).
- E5 §2 (replication scorecard).

**Figures:**
- *Already rendered for E3:* `experiments/js-e3-analysis/step5_outputs/fig1…fig6`.
- *To draw:*
  - E1 decomposition bars with seed dots (E1 §9);
  - E2 three-panel dose–response: B_pos with ceiling, position shift, content AUC (E2 §11);
  - E4 cost bars with a B_pos inset;
  - a cross-experiment scatter of training-label B_pos vs student B_pos, combining E2's directional
    points and E3's recipes (E3 §6).

**Limitations section.** Use "Cross-cutting limitations" below plus the per-experiment lists.

**Future work:**
- a denser low-dose E2 grid ("Fix 2", E2 §9);
- the within-order confidence control with all seeds, and a decisive-only variant (E3 §7);
- tie-breaking or forced-choice evaluation of the teacher;
- merged-LoRA serving (E4);
- difficulty-targeted rather than random label corruption (E2 §10).

## Conventions used in every file

- **Splits.** Arena val (3,251 pairs) is used only for selection. Arena test (6,781 pairs, 6,217
  prompts) is the primary evaluation. MT-Bench turn 1 (910 pairs, 80 prompts, 32% human ties) is
  OOD.
- **Verdicts.** Greedy verdict after the forced prefix `[[` (A = first, B = second, C = tie).
- **Point estimates.** A condition's value is the mean over its training seeds: E1 Gold 6, Text 3;
  E2 6 per cell; E3 3 per recipe.
- **Bootstrap CIs.** 95% paired, prompt-clustered bootstrap (2,000 replicates). These CIs cover
  sample noise only, so they are always shown next to seed SDs or a seed-aware interval.
- **Primary vs post-hoc.** Analyses added after seeing results are labelled post-hoc or exploratory;
  the frozen rules remain the primary verdicts. Post-hoc additions:
  - E1: seed-aware t interval;
  - E2: the log-odds decomposition (Fix 1), the non-decreasing flag and seed-level t intervals;
  - E3: the teacher-matching sensitivity variants and the within-order confidence control.

## Cross-cutting limitations (cite once in the report)

- **Exact verdict ties.** In bf16, lp_A sometimes equals lp_B exactly, and greedy decoding resolves
  it to FIRST.
  - *Bound:* the effect is limited by each condition's exact-tie rate and only moves verdicts toward
    FIRST (E1 §7).
  - *Direction:* it makes E1's T conservative. It does not affect the log-odds decomposition.
- **Coverage confound with the teacher.**
  - *Cause:* the teacher answers tie on about 6.5% of test presentations (coverage 0.886; 0.857 on
    OOD), while students rarely do.
  - *Consequence:* the frozen matched-agreement rule (|coverage gap| ≤ 0.03) cannot match any
    student to the teacher.
  - *Mitigation:* E3 reports coverage-robust sensitivity checks.
  - *Side effect:* the same rule also blocks SwapFilter's formal match on OOD, because it is more
    decisive than its references.
- **Seeds.** Three seeds per E3 recipe and one teacher run. Gold's seed variance dominates E1's
  uncertainty, so the verdict changed between three and six Gold seeds.
- **Single setup.** One teacher, one student family, one prompt, 8,000 training pairs and
  verdict-only distillation. Human votes are a noisy reference.

## Where the underlying artefacts live

- **Code:** `experiments/<owner>-<topic>/`. Shared library code is in `src/posbias/`, with tests in
  `tests/` (`make test`).
- **Machine-readable results:** `reports/*.json` and `reports/e4_summary.*`. Each experiment file
  names its exact sources and reproduce commands.
- **Runs:** `gs://fme-team-bucket/runs/{e1,e2,e3,e4_formal_20261125}/`. Never commit runs, adapters
  or data.
- **Decision history:** `docs/decisions.md`, newest first.
- **Superseded reports (kept for history):** `reports/e1.md` (three Gold seeds) and `reports/e2.md`
  (three seeds). The E3 team report is
  `experiments/js-e3-analysis/step5_outputs/e3_results_report.md`.

## Merging into main

The five branches are stacked: `main` → `final/e1` → `final/e2` → `final/e3` → `final/e4` →
`final/e5`. Each adds one experiment's code, results and final file. Because `final/e1` starts at
the current `main`, the whole stack merges without conflicts:

1. Push all five branches.
2. Open one pull request `final/e5 → main`, or five stacked PRs if the team wants to review per
   experiment.
3. Merge.

The working branches (`kw/*`, `nw/*`, `kc/*`, `xf/*`, `js/*`) and the older PRs are superseded by
this stack. Their history is kept on those branches.
