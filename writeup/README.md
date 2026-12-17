# writeup — checked results per experiment

Checked conclusions for every experiment (one file each, all with the same nine sections: purpose,
hypothesis and decision rule, design, results, interpretation, robustness, conclusion, limitations,
sources) and one metric reference. The final report is built from these files.

| File | Content | Headline |
|---|---|---|
| [METRICS.md](METRICS.md) | Definitions of B_pos, F_flip, A / A½, coverage, T and the matched-agreement rule | how each metric isolates what it measures, and how the metrics cover each other's blind spots |
| [E1.md](E1.md) | Bias decomposition: Base / Gold / Text / Teacher | the student inherits all of the teacher's position bias and amplifies it in distribution (T = +0.074, moderate evidence) |
| [E2.md](E2.md) | Label-corruption dose–response (H1) | directional label bias causes student bias (greedy B_pos ≈ 2× the label bias at low dose); matched noise does not; below saturation the position log-odds rise approximately linearly |
| [E3.md](E3.md) | Distillation recipes (H2, H3, frontier) | no benefit detected from soft targets; removing the position signal does help, by dropping pairs (SwapFilter) or averaging labels (SwapAvg), at agreement matched to the single-pass teacher in distribution |
| [E4.md](E4.md) | Throughput and cost | distilled judges are 3.5× faster and 71% cheaper; the recipe is free at inference |
| [E5.md](E5.md) | MT-Bench (OOD) replication | causal and recipe-level findings transfer; claims resting on small margins against the teacher do not |

## Project in one paragraph

We study whether position bias passes from an LLM teacher judge (Qwen2.5-7B-Instruct) to a smaller
student judge (Qwen2.5-1.5B-Instruct, LoRA) during verdict distillation on Chatbot Arena pairs, and
which training recipe prevents it. Position bias is a judge preferring whichever response is shown
first. Every pair is judged in both orders, which lets the metrics separate slot preference from
content preference exactly (METRICS §2).

## Answers to the research questions

| Question | Answer | Key evidence | Strength |
|---|---|---|---|
| **E1:** is the teacher's bias transmitted, amplified or attenuated? | **Transmitted fully; amplified in distribution** | Text − Gold = +0.295, 133% of the teacher's +0.221; T = +0.074 [+0.060, +0.088]; OOD T = −0.025 | transmission strong; amplification moderate, test only |
| **H1:** does more label bias give monotonically more student bias? | **Yes** | E_pos > 0 at every dose; slope +1.086; position component rises +2.64 logits per unit q past the greedy ceiling; the added doses 12.5% / 37.5% give B_pos +0.216 / +0.871 | strong; replicates OOD |
| **H2:** do text and soft distillation differ, especially on low-confidence judgments? | **No difference detected** | Soft-T4 − Text: B_pos −0.010, A +0.004; no confidence interaction. Averaged over orders, soft and hard labels also do about equally well | same on OOD; 3 seeds do not exclude a moderate effect |
| **H3:** does swap-consistency filtering reduce order inconsistency at matched agreement? | **Yes** | matched to Text, Random and Within-order controls; F_flip −0.258 / −0.226 / −0.219 | strong; matched on test, val and OOD |
| **SwapAvg** (added 2026-12-02): does averaging the teacher over both orders reduce bias at matched agreement? | **Yes, soft and hard** | matched; F_flip −0.238 (vs Soft-T1) and −0.265 (vs Text); same 8,000 pairs | rule logged before training; met on test, val and OOD |
| **Frontier:** can a student sit below its teacher at matched agreement? | **Yes, in distribution** | SwapFilter (ΔA½ +0.003) and SwapAvg (+0.004 hard, +0.007 soft) matched to the single-pass teacher with \|B_pos\| about 0.18 lower; Text is inferior. A two-pass teacher has higher agreement (A½ 0.673) | test and val; OOD inconclusive |
| **E4:** is the student practical? | **Yes** | 3.5× throughput, −71% cost per judgment; recipe-independent | one hardware setup |
| **E5:** do findings hold OOD? | **Mostly** | see the E5 scorecard | — |

## How the findings fit together

1. **The problem (E1).** Distilling a position-biased teacher gives a student that is at least as
   biased. Training the same student on human labels gives an unbiased and more accurate judge, so
   the bias comes from the teacher's labels, not from the model or the training procedure.
2. **The mechanism (E2).** Directional label bias is sufficient to cause student bias; equally many random label
   errors do not. At low doses the student's greedy B_pos is about twice the label's. Most of that comes from the
   argmax on uncertain pairs, not from learning the bias twice over (E2 §5.2).
   The log-odds decomposition shows how: biased labels add a position offset that grows with the
   dose, while the student's content judgement stays largely intact. Greedy verdicts collapse to
   "first" once the offset exceeds the content margins.
3. **The fix (E3).**
   - *No benefit detected from soft targets:* they carry the teacher's order-dependent probabilities,
     i.e. the same bias.
   - *Removing the position signal does help, in two ways:* keeping only pairs the teacher judges
     consistently in both orders (SwapFilter), or averaging the teacher over both orders and keeping
     every pair (SwapAvg). Both remove most of the student's bias and raise agreement.
   - *The format is not what matters:* SwapAvg works about equally well with soft and hard labels.
   - *Not "less data", and difficulty is not the main driver:* a random subset and a confidence-matched
     subset recover little of it, and SwapAvg drops no pairs at all.
   - *Against the single-pass teacher:* the de-biased students match its agreement while being far
     less position-biased.
4. **Practicality (E4).** The debiased student costs exactly as much to serve as any other student,
   i.e. 3.5× less than the teacher.
5. **Robustness (E5).** The causal and recipe-level conclusions survive the shift to MT-Bench. The
   claims that depend on small margins against the teacher (amplification; matching its agreement)
   do not resolve there.

## Conventions used in every file

- **Splits.** Arena val (3,251 pairs) for selection only; Arena test (6,781 pairs, 6,217 prompts)
  is the primary evaluation; MT-Bench turn 1 (910 pairs, 80 prompts, 32% human ties) is OOD.
- **Verdicts.** Greedy token after the forced prefix `[[` (A = first, B = second, C = tie).
- **Point estimates.** A condition's value is its mean over training seeds: E1 Gold 6, Text 3; E2 6
  per cell (including the added doses); E3 3 per recipe. Base and Teacher are single deterministic runs.
- **Intervals.** 95% paired, prompt-clustered bootstrap (2,000 replicates). They cover sample noise
  only, so seed SDs or seed-aware intervals are shown next to them.
- **Comparing two models** on agreement always uses the matched-agreement rule on A½ (METRICS §8),
  with verdicts matched / inferior / inconclusive / abstains_more.
- **Exploratory analyses** are labelled as such: the E2 log-odds decomposition, the E2 prediction from
  Gold, the Offset and TwoPass baselines and the E1 seed-aware interval.

## Cross-cutting limitations

- **Exact verdict ties.** In bf16, lp_A sometimes equals lp_B exactly, and greedy decoding
  resolves the tie to FIRST.
  - *Bound:* each condition's exact-tie rate; it moves verdicts only toward FIRST.
  - *Effect:* E1's T is conservative, E2's E_pos is not inflated, SwapAvg's B_pos is slightly
    overstated (E3 §5.6); the log-odds decomposition is unaffected.
- **The teacher abstains.** It answers tie on 6.5% of test presentations (9.3% OOD), while the
  students rarely do. Agreement comparisons therefore use A½, where a tie is neutral. B_pos counts
  a tie as 0, which slightly favours the teacher (and slightly raises E1's T; +0.062 with ties excluded).
- **Seeds.** Three seeds per E3 recipe and one teacher run. Gold's seed variance dominates E1's
  uncertainty.
- **Single setup.** One teacher, one student family, one prompt, 8,000 training pairs and
  verdict-only distillation. Human votes are a noisy reference.

## Where the underlying artefacts live

- **Code.** `experiments/<step>/` (index: `experiments/README.md`); shared library in `src/posbias/` (metrics and the
  matched-agreement rule in `posbias.metrics`), tests in `tests/` (`make test`).
- **Machine-readable results.** `reports/*.json` (the 18 final runs: `reports/final_runs.json` and
  `reports/final_runs_per_run.csv`), `reports/e4_summary.*` and
  `experiments/e3_analysis/outputs/`. Each experiment file names its exact sources and commands.
- **Runs.** `runs/{e1,e2,e3,e4_formal_20261125}/`, published as assets of the `v1.0-submission`
  GitHub release (`bash scripts/download_artifacts.sh`). Adapters are not published.
- **Design decisions.** `docs/decisions.md`.
