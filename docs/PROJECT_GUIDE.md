# PROJECT_GUIDE.md — Position Bias Transfer in Distilled LLM Judges

> **Status: project plan written before the experiments** (budget, schedule and hypotheses as
> planned). Kept as the design record; for what was actually run and found, see
> [`writeup/`](../writeup/README.md) and the dated log in [`decisions.md`](decisions.md).
>
> **For:** the team (Yipeng, Jiayao, Kristen, Xichun, Nanshun) and anyone reviewing the repo.
> **Companion:** [`BUILD_GUIDE.md`](./BUILD_GUIDE.md), the technical implementation guide.
> Both files use **the same section numbers (§0–§16)**. This guide explains *what and why*; the spec's
> section with the same number has the *exact rules*. "Spec §9" means BUILD_GUIDE.md §9.
> **Source of truth:** our abstract. These documents add only (a) what the course staff asked for and
> (b) implementation choices the abstract leaves open, each clearly labelled.

---

## §0 How to use this document
- **First read:** §1 (project in one page), §2 (mental model), §4 (repo and how we work), §15 (who does what, when).
- **While building a piece:** read the matching section here, then the same number in the spec.
  Each section ends with **Check when reviewing**.
- **Before GPU work:** §5 (environment), §13 (pilot and compute).
- **Before writing the report:** §11–§12 (metrics, statistics), §14 (which result answers which hypothesis), §16 (licences, risks).
- **Labels used throughout:** **(abstract)** = from our abstract; **(staff)** = added because the course
  staff asked; **(impl)** = an implementation choice the abstract leaves open (defaults live in `docs/decisions.md`).

---

## §1 Project overview

### The study in one paragraph (abstract)
LLM judges score open-ended answers in place of slow human review, but they show **position bias**:
they favour whichever response sits in a particular slot. Teams distill large judges into cheaper
students, yet nobody has characterized how distillation reshapes position bias *as a mechanism* rather
than at a single operating point. Using one model family and human preference data, we vary the
position bias in the training signal across a controlled dose-response, measure the student's bias,
and ask whether a bias-aware recipe can place a small student **below its teacher on a capability-vs-bias
frontier at matched human agreement**.

**Research question (abstract).** How do text and logit distillation differ in transmitting, amplifying
or attenuating position bias from teacher to student, and can a bias-aware recipe reduce position bias
while preserving human agreement?

**Hypotheses (abstract).**
- **H1:** more first-position preference in the training labels → monotonically more first-position preference in the student.
- **H2:** text and logit distillation produce different position-bias and human-agreement outcomes, particularly on low-confidence teacher judgments.
- **H3:** swap-consistency filtering reduces order inconsistency versus unfiltered training, at matched agreement.

**Expected outcomes (abstract):** student bias scales with training-signal bias; distillation choices
trace a measurable capability-vs-bias trade-off; the bias-aware recipe places the student below its
teacher on that frontier, **or** we report a clean negative result with calibrated intervals.

### Models, data, methods (abstract)
| | |
|---|---|
| Teacher | **Qwen2.5-7B-Instruct**, frozen, served with **vLLM** |
| Student | **Qwen2.5-1.5B-Instruct**, **LoRA** from a fixed checkpoint, matched update budget |
| Main data | **Chatbot Arena Human Preference 55k**, deduplicated, split by prompt into train / val / in-distribution test |
| Out-of-distribution (OOD) data | **MT-Bench Human Judgments**, turn 1, held out |
| Course methods | LoRA, hard- and soft-label distillation with temperature scaling, vLLM inference, controlled ablations |
| Seeds / CIs | three seeds per key condition; bootstrap CIs clustered by prompt |

### Experiments → what they answer
| Exp | What (abstract) | Answers |
|---|---|---|
| **E1** | Decomposition: **Base**, **Gold** (human votes), **Text** (teacher verdicts), **Teacher** on identical pairs. Report Text−Base and Text−Gold on B_pos; comparing Text−Gold with the Teacher's B_pos shows whether bias is transmitted, amplified or attenuated. | descriptive |
| **E2** | Dose-response: **directional** (first-shown labeled winner) vs **disagreement-matched noise**, q ∈ {0, 25, 50, 75, 100}%; effect E_pos(q) = B_pos(directional, q) − B_pos(noise, q); secondary F_flip | H1 |
| **E3** | Distillation recipes on bias and agreement: Text, **Soft(T)** for T ∈ {1, 2, 4}, and the bias-aware recipe (Text on **swap-consistent** pairs) vs a **size-matched random subset** (+ a **difficulty-matched** subset, staff) | H2, H3 |
| **E4** | Throughput and cost | practicality |
| **E5** | Repeat the evaluations on MT-Bench (OOD) | robustness |

Baselines (abstract): Base, Gold, Teacher, noise, size-matched random subset. Gold vs Text isolates the
teacher's label contribution. The noise control stops a corruption curve from being read as transfer.
Bias is read at matched agreement to trace the frontier.

### Why it matters and how it relates to prior work (abstract)
Judges are standard in release gates, leaderboards and reward modelling. GPT-4 flips verdicts on about 26%
of swapped pairs (Zheng et al.), and position bias is systematic even in strong judges (Shi et al.).
**JudgeLM** distills GPT-4 verdicts with swap augmentation at one operating point. We add a dose-response,
a size-matched control that separates data quality from quantity, and a text-vs-logit comparison.
**JudgeBiasBench** shows bias-aware training helps; we test swap-consistency filtering as a simpler training-side alternative.

### What the course staff asked for, and where we answer it
| Staff comment | Where |
|---|---|
| Define directional corruption when both orders are shown; the unit of q; no content or duplication confound | §9 (Spec §9.4) |
| Make text vs logit explicit: how teacher probabilities are obtained, what "low confidence" means, what is held fixed | §8, §9, §10, §11.3 |
| Define matched agreement before running: tolerance, tie handling, coverage; match the random control on difficulty too | §11, §12, §9 (difficulty-matched subset) |
| Validate compute with a timed pilot; document training-set size, sequence length, steps | §13 |
| Direct model and dataset links and licences | §16 |

**Check when reviewing:** nothing in the code contradicts this section. If something does, the abstract wins.

---

## §2 Core concepts and notation

The one idea to keep in mind: **every pair has two identities, content and position.**

```
   content (what humans judge)            position (what the judge sees)
   response X = original "a"              order XY: [ X in slot 1 | Y in slot 2 ]
   response Y = original "b"              order YX: [ Y in slot 1 | X in slot 2 ]
   human label h ∈ {X, Y, TIE}            judge says A = FIRST, B = SECOND, C = TIE
```
- A **pair** is a prompt, X, Y and the human label. A **presentation** is a pair shown in one order.
  **Every pair is always used in both orders**, in training and in evaluation (abstract).
- The judge answers in **slots**; humans answer in **content**. Converting between the two is the most
  bug-prone step in the project, so it exists exactly once, in `src/posbias/core.py`.
- A fair judge picks the same *content* in both orders, which means it picks *different slots*.

**Worked example.** The human says X wins.
| Presentation | Gold slot label | Directional corruption | Noise variant 1 | Noise variant 2 |
|---|---|---|---|---|
| X first (XY) | FIRST | FIRST | FIRST | **SECOND** |
| Y first (YX) | SECOND | **FIRST** | **FIRST** | SECOND |

Bold = flipped. Every corrupted pair flips **exactly one** of its two labels, in both conditions.

**Check when reviewing:** no `if order == "XY"` logic outside `core.py`.

---

## §3 Decisions
Three kinds (full list in Spec §3; live status in `docs/decisions.md`):
- **Fixed by the abstract:** models, data sources, both orders, the experiment designs, metric
  hierarchy, seeds, prompt-clustered bootstrap, validation-only selection, budget and timeline.
- **Added for the staff:** the exact E2 corruption rule, the full text-vs-logit specification, the
  matched-agreement rule, the difficulty-matched control, a pilot-validated compute table, links and licences.
- **Implementation choices to confirm (defaults already in code/config):**
  | ID | Choice | Default | Owner | By |
  |---|---|---|---|---|
  | D2 | Max prompt tokens (longer pairs dropped, never truncated) | 2048 | 1 person | Nov 15 |
  | D4 | Training pairs N / steps / effective batch | 8000 / 500 / 32 → set by the pilot | 1 person | Nov 15 |
  | D11 | Learning rate | 1e-4 (pilot grid) | 1 person | Nov 16 |
  | D12 | Arena scope | single-turn pairs with a decisive human vote | 1 person | Nov 15 |

  Smaller fixed choices: verdict format `[[A]]/[[B]]/[[C]]`, a 70/10/20 split, LoRA r=16, MT-Bench majority vote.

**Check when reviewing:** every new default gets one line in `docs/decisions.md`.

---

## §4 Repository and conventions
The repo is deliberately small: four tested core modules, **one working end-to-end example**, and a sandbox.
```
src/posbias/   core.py  data.py  judge.py  metrics.py        shared, tested
scripts/       reference_e2e.py  gcp/                         the template + cloud scripts
experiments/   <initials>-<topic>/                            your sandbox (no review, no lint)
runs/          <exp>/<condition>__s<seed>/eval/<split>/       outputs (git-ignored, in the bucket)
reports/       final figures/tables + the scripts that make them
```
- **Explore → promote.** Start every new piece by copying `scripts/reference_e2e.py` into your
  experiment folder. When a second person or experiment needs a function, move it into
  `src/posbias/` with a test (for example, the training loop moves once E1 and E2 both use it).
- **Run folders are the interface between people.** Training writes `adapter/`, `train_table.parquet`
  and `train_log.jsonl`. Every evaluation writes `eval/<split>/` with `config.json`,
  `presentations.parquet` and `metrics.json`. Anyone can recompute any metric from these.
- **Shared runs aren't duplicated:** E2 at q=0 *is* E1 Gold, so E2's analysis reads `runs/e1/gold__s*/`.
- **Naming:** branches `<initials>/<topic>`; conditions `base, teacher, gold, text, soft-t1|t2|t4,
  dir-q25…q100, noise-q25…q100, swapfilter, rand-swapsize, strat-swapsize`; seeds `s0–s2`.

**Check when reviewing:** a new experiment writes run folders in this layout; nothing in `src/` is untested.

---

## §5 Environment and GCP
- **Laptop:** `uv sync --extra dev --extra ml`, then `make demo` (seconds, offline) and `make demo-real`
  (20 Arena pairs judged by Qwen2.5-0.5B on CPU).
- **GPU VMs (abstract: L4, us-central1, about $0.71/h):** every VM is `g2-standard-4` (1× L4 24 GB,
  16 GB RAM). The 7B teacher (~15 GB in bf16) fits on the GPU without quantization. If loading it runs
  out of CPU RAM, recreate only the teacher VM as `g2-standard-8`.
- **Budget (abstract):** $400–500 team credit ($100 each); estimated ~$114, leaving ~$290 in reserve.
- **Each person** uses their own GCP project and credits, with GPU quota requested **today**. There's
  **one shared bucket** for run folders (`make push-runs` / `make pull-runs`).
- **Cost guards:** an idle VM auto-stops after 60 minutes without GPU use or an SSH connection. Stop VMs
  yourself anyway; disks cost money even while stopped.

---

## §6 Data
1. Load Arena 55k. Its prompt and response fields come as lists, numpy arrays or JSON strings, and the parser handles all three.
2. **(impl D12)** Keep single-turn pairs with complete, distinct responses and a decisive human vote.
3. Give each prompt a `prompt_id` and each pair an order-invariant `pair_id`; deduplicate (abstract).
4. **Split by prompt** (abstract), 70/10/20 by hash, so a prompt never appears in two splits. The training
   set of size N is "the first N train pairs in `pair_id` order", so smaller N is always a subset of larger N.
5. Drop (never truncate) pairs whose judge prompt is longer than 2048 tokens in either order. Truncating
   could cut one answer but not the other.
6. MT-Bench uses the `human` split, turn 1, with a majority vote per question/model pair. Remove
   overlapping Arena prompts, then freeze `data/pairs_v1.parquet` with the split, source and token
   lengths, plus MT-Bench vote counts. The preparation script writes `reports/data_funnel.md`.
   Later experiment slices load this artifact rather than re-filtering source datasets.

**Check when reviewing:** the funnel counts look plausible (expect roughly 20–30k usable Arena pairs);
no `prompt_id` appears in two splits.

---

## §7 Prompt and verdict tokens
- There is one judge prompt (v1), in `core.py`, identical for teacher and student. Changing a word means
  a new `PROMPT_VERSION`, which means new teacher labels.
- The reply is **forced to start with `[[`**, so the next token *is* the verdict: `A` = first, `B` = second,
  `C` = tie. One forward pass gives the probabilities of all three. "Invalid" means the most likely next
  token isn't A, B or C.
- Inputs are built by joining **token-ID lists**, never by gluing strings together, because tokenizers
  can merge characters differently across a seam.

**Check when reviewing:** decode a few prompts and confirm the answers sit in the right slots for XY and YX.

---

## §8 Judging and teacher labeling
- Every judge returns the **same columns**: the log-probs of A, B and C, the greedy verdict, the
  constrained verdict and the verdict mass. Metrics code never changes when the judge does.
- **HFJudge** already works for any Hugging Face model and is tested. **VLLMJudge** (slice S2) is the
  abstract's serving path for the 7B teacher. For the report, **all judges are scored with vLLM** so the
  numbers are comparable; a 500-presentation cross-check against HFJudge must agree on at least 99% of verdicts.
- **How teacher probabilities are obtained (staff):** vLLM returns the top-20 next-token log-probs after
  `[[`. If A, B or C is missing from that list, the scorer re-scores that presentation exactly. Probabilities
  are kept **per order**, because per-order probabilities are what carry position bias.
- **Teacher labels** are computed once: for the first 12,000 train pairs and all of val, test and OOD, in
  both orders. Soft labels at any temperature are derived later from the stored log-probs.

---

## §9 Training conditions
Every condition is a **training table** with one row per (pair, order) and a target distribution over
(FIRST, SECOND, TIE). All conditions use the same N pairs, except the filter and its controls.
| Condition | Target per presentation | Exp |
|---|---|---|
| Gold | human label converted to slots | E1, and E2 at q=0 |
| Text | teacher's argmax over A/B/C | E1, E3 |
| Soft(T) | teacher A/B/C distribution softened by T ∈ {1, 2, 4} | E3 |
| Directional q / Noise q | Gold with fraction q of pairs corrupted (§2 example) | E2 |
| SwapFilter | Text, restricted to pairs where the teacher picks the same *response* in both orders | E3 |
| RandomSubset | Text on a random subset of the **same size** (abstract) | E3 |
| StratifiedSubset | Text on a subset matched to SwapFilter **within teacher-confidence × length-gap strata** (staff) | E3 |

**E2, precisely (staff):**
- **Unit of q:** the fraction of decisive training **pairs** treated, where a pair means both of its presentations.
- **Directional:** treated pairs are labeled "first wins" in both orders, so the training labels' position bias is exactly q.
- **Noise:** treated pairs alternate between "always first" and "always second", so the training labels' position bias is about 0.
- **Matched:**
  - Both conditions treat the same pairs.
  - Both flip exactly one label per treated pair, so disagreement with the human labels is identical (q/2 of presentations).
  - Treated sets are **nested** across q within a seed and redrawn for each seed.
- **No content or duplication confound:** every condition uses the same pairs, both orders, and the same
  number of training steps; only the labels on treated pairs differ.
- **q = 0 is the Gold condition,** so E2 needs 24 new runs, not 30.

**One built-in insight:** a swap-consistent pair always has a label position bias of exactly 0 (one FIRST,
one SECOND). So SwapFilter removes biased labels *and* selects easier pairs at the same time. The
difficulty-matched control separates the second effect, and the unified figure (§14) separates the first.

---

## §10 Training
- A LoRA student (r=16, all linear layers) starts from the same Qwen2.5-1.5B-Instruct checkpoint every time (abstract).
- **Matched update budget (abstract):** the same number of optimizer steps and the same batch size for
  every condition, so smaller tables, such as SwapFilter, are seen for more epochs.
- **One loss for text and logit (staff):** KL between the target distribution and the student's
  distribution over {A, B, C}, at the verdict position only, scaled by T². Hard labels are one-hot
  targets with T = 1. **Everything else is held fixed:** pairs, prompt, LoRA settings, optimizer,
  schedule, steps, batch and seeds. T* is chosen by validation agreement.
- The forward pass reads only the last position, so we never compute vocabulary logits for every token.
- Resume state is saved every 30 minutes (abstract: spot preemption).
- **Fallback (abstract):** if soft-label training is unstable at 1.5B, text-only stays primary
  ("unstable" is defined in Spec §10).

---

## §11 Metrics
**Hierarchy (abstract).** Primary **B_pos**; secondary **F_flip**; reported throughout: **A**, **A/B/Tie
rates**, **invalid rate** and **decisive-pair coverage**, "so abstention cannot masquerade as low bias".
| Metric | Meaning | Good |
|---|---|---|
| **B_pos** | (rate of picking slot 1) − (rate of picking slot 2); ties count 0 | ≈ 0 |
| **F_flip** | among pairs decisive in both orders, share whose chosen response flips with the order | low |
| **A** | share of judgments matching the human label; ties and invalids count as wrong (staff) | high |
| A/B/Tie rates | share of all judgments that are FIRST / SECOND / TIE | — |
| invalid rate, decisive-pair coverage | outputs outside A/B/C; share of pairs decisive in both orders | — |
| supplementary | swap consistency, double ties, A_first / A_second / G_order | diagnostics |

**Sanity table** (these are unit tests):
| Judge | A | B_pos | F_flip | first_rate |
|---|---|---|---|---|
| Perfect | 1 | 0 | 0 | 0.5 |
| Always slot 1 | 0.5 | +1 | 1 | 1 |
| Always wrong | 0 | 0 | 0 | 0.5 |
| Always tie | 0 | 0 | undefined | 0 |

**Low-confidence teacher judgments (staff, for H2):** for each pair, average the teacher's
probabilities over the two orders (in content space) and take the largest. The bottom third,
with cut points fixed on validation before any training, is "low confidence".

---

## §12 Statistics
- **Bootstrap clustered by prompt** (abstract), because several pairs can share a prompt.
- **Paired comparisons:** two runs scored on the same pairs are resampled with the *same* prompts, which
  gives tighter, honest CIs for differences.
- **Seeds:** a condition's value is the mean over 3 seeds; the spread across seeds is reported too.
- **E2:** E_pos(q) per q, plus the slope of student B_pos against training-label B_pos. A positive slope whose CI excludes 0 supports H1.
- **E1 transmission (abstract):** compare **Text − Gold** with the **Teacher's B_pos**: about the same means
  transmitted, larger means amplified, smaller means attenuated, each judged with a paired CI.
- **Matched agreement (writeup/METRICS.md §8):** agreement is scored as A½ (a TIE
  verdict counts ½). Recipe a is matched to b if the lower end of the 90% paired CI of (A½_a − A½_b) is
  above −0.02 **and** a's decisive-pair coverage is at most 3 points below b's; inferior if the upper end
  is below −0.02, otherwise inconclusive. Tie-dodging therefore can't buy "low bias".
- **Frontier claim (abstract):** "the student is below its teacher" means lower |B_pos| at matched agreement with the teacher.

---

## §13 Pilot and compute
**The abstract's budget** (about 160 L4-hours, about $114):
| Line item | GPU-hr | Cost |
|---|---|---|
| E1 teacher labeling (vLLM on Arena) | ~40 | ~$28 |
| E1 baselines (Base, Gold, Text, ×3 seeds) | ~15 | ~$11 |
| E2 dose response | ~30 | ~$21 |
| E3 bias-aware + controls + soft-label (×3 seeds) | ~30 | ~$21 |
| E4/E5 inference and OOD evaluation | ~15 | ~$12 |
| Debug and rerun buffer | ~30 | ~$21 |

**The staff asked us to validate this with a timed pilot (by Nov 15).** On one L4, measure: teacher
tokens/s and fallback rate, **teacher B_pos on 1,000 val pairs**, student LoRA tokens/s over 300 steps,
evaluation speed, and the token-length distribution. Then document the **training-set size, sequence length and steps per run**.

**Rough expectations, to check, not to report:**
- **Training throughput:** a 1.5B LoRA run processes roughly 10–15M training tokens per L4-hour. So the
  abstract's "1 GPU-hour per E2 run" implies about 5–7k pairs × 2 orders for one epoch at ~1k tokens.
- **Teacher labeling:** prefill on the 7B is roughly 3k tokens/s, so labeling should take hours, not 40.
- **Run count:**

  | Experiment | Training runs |
  |---|---|
  | E1 | 6 |
  | E2 | 24 new (the q=0 runs reuse E1 Gold) |
  | E3 | 18 |
  | **Total** | **48** |

  Plus evaluations on test and OOD, and on val where T* is selected.
- **If teacher |B_pos| < 0.02,** E1's transmission story weakens and E2 carries the headline. Better to learn that on Nov 15.

---

## §14 Experiments and read-outs
| Output | Read-out |
|---|---|
| E1 table: Base, Gold, Text, Teacher | Text−Base, Text−Gold on B_pos; (Text−Gold) vs Teacher B_pos → transmitted / amplified / attenuated |
| E2 dose-response figure | B_pos vs q for directional and noise with CI bands; E_pos(q); slope; F_flip panel |
| E3 recipe table | each recipe vs Text on B_pos, F_flip, A; T* on val; SwapFilter vs RandomSubset and StratifiedSubset with the matched-agreement verdict (H3) |
| E3 confidence-bin table | (Soft − Text) in the low-confidence bin vs the high bin (H2) |
| Frontier figure | A vs \|B_pos\| for every recipe and the teacher; is any student below the teacher at matched agreement? |
| E4 | throughput (judgments/s) and $ per 1k valid judgments for teacher vs students |
| E5 | E1–E3 differences on MT-Bench: same sign? CI still excluding 0? |
| Unified figure | student B_pos vs training-label B_pos for every condition; E2's curve predicts how much the filter should help from label-bias removal alone |

**Limitations (abstract):** human votes are a reference, not the truth; results cover one model family.

---

## §15 Build plan, timeline and ownership
We build in **vertical slices**: each one ends with run folders anyone can analyze.
| Slice | Owner (abstract roles) | Delivers | Target |
|---|---|---|---|
| S0 | done | core + reference script + GCP scripts | Nov 13 |
| S1 data freeze | 1 person (evaluation harness, OOD) | frozen pairs file + MT-Bench + funnel | Nov 15 |
| S2 teacher | 1 person (teacher serving) | VLLMJudge, pilot timings, teacher labels, `runs/e1/teacher__s0` | Nov 15–17 |
| S3 training | 1 person (distillation training) | LoRA trainer + adapter eval → `runs/e1/gold__s*`, `text__s*` | Nov 18 |
| S4 E2 | 1 person (writing, E2 pipeline) | corruption builder + loop → `runs/e2/*` | Nov 18–22 |
| S5 analysis | 1 person (statistics, figures) | `reports/collect.py`, paired bootstrap, E1/E2 tables and figures | Nov 22 (TA checkpoint) |
| S6 E3 | 1 person (soft) + 1 person (filters) | `runs/e3/*` | Nov 23–30 |
| S7 E5 / E4 | 1 person | OOD evaluations; throughput and cost | Nov 23–30 |
| S8 write-up | all | figures, slides, report and code | Dec 8–18 |

**Abstract milestones:**
- Nov 7–15: quota, teacher verdicts, E1 baselines. We're compressing these into Nov 13–18.
- Nov 16–22: E2 dose runs and the TA checkpoint.
- Nov 23–30: E3 recipe and MT-Bench OOD.
- **Dec 8–9: slides due and presentation.**
- Dec 10–18: final report and code.

**Working rhythm:**
- **Daily async check-in:** done, next, blocked, plus your latest run folder.
- **Two 30-minute syncs a week,** in front of the results table.
- **PRs merged the same day.** Only `src/` needs a reviewer.
- **Freeze the definitions** in `docs/decisions.md` before the E2 sweep starts (Nov 16).

---

## §16 Appendix

### Links and licences (required by the project instructions)
| Asset | Link | Licence |
|---|---|---|
| Qwen2.5-7B-Instruct (teacher) | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache-2.0 |
| Qwen2.5-1.5B-Instruct (student) | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | Apache-2.0 |
| Chatbot Arena Human Preference 55k | https://huggingface.co/datasets/lmsys/lmsys-arena-human-preference-55k | Apache-2.0 |
| MT-Bench Human Judgments | https://huggingface.co/datasets/lmsys/mt_bench_human_judgments | CC BY 4.0 |
| vLLM / PEFT / Transformers | github.com/vllm-project/vllm · github.com/huggingface/peft · github.com/huggingface/transformers | Apache-2.0 |

The responses in both datasets were produced by third-party models; our use is academic.

### Risks and fallbacks (abstract)
| Risk | Fallback |
|---|---|
| Student inherits teacher bias and the filter doesn't beat the random subset | Clean negative result: report the dose-response and frontier with calibrated intervals ("distillation is a bias transfer channel the tested recipe does not break") |
| 7B teacher loading exceeds VM CPU RAM | Recreate the teacher VM as `g2-standard-8`; keep the frozen Qwen2.5-7B-Instruct teacher |
| Soft-label distillation unstable at 1.5B | Text-only remains primary |
| Spot preemption | Reserve credits + 30-minute checkpoints |
| Prior-art collision | Pivot the headline to the dose-response and the matched-agreement frontier |

### FAQ
- **Why both orders everywhere?** It's the only way to separate "picked the better answer" from "picked slot 1", and it makes the Gold labels position-neutral by construction.
- **Why is the Text label the argmax over A/B/C?** So every presentation has a label, and Text and Gold use exactly the same pairs.
- **Why one loss with a temperature?** So text vs logit differs only in the target, which is what the staff asked us to make explicit.
- **Why a difficulty-matched control?** So any gain from the filter can't be explained by "it just picked easier pairs".