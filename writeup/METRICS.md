# METRICS — how we measure position bias

A quick reference for every result file (E1–E5). All metrics are implemented once, in
`src/posbias/metrics.py`, and pinned by `tests/test_metrics.py`. E2-only statistics (E_pos and the
log-odds decomposition) are explained in E2 §3.

## 0. Setup in one table

| Term | Meaning |
|---|---|
| **Pair** | one prompt with two responses, *x* and *y*, plus the human vote (*x*, *y* or tie) |
| **Order 1 / Order 2** | the judge sees (*x*, *y*), then the same pair as (*y*, *x*) |
| **Verdict** | FIRST, SECOND, TIE or INVALID |
| **Decisive** | the verdict is FIRST or SECOND |
| **Pattern** | a pair's two verdicts, e.g. **FF** = "first" in both orders |

**The key idea.** Swapping the order moves each response to the other slot. A judge that reads
the content therefore picks the same *response* twice, which shows up as **FS** or **SF**. A judge
that follows the slot shows up as **FF** (prefers first) or **SS** (prefers second).

| Pattern | What the judge did |
|---|---|
| FS / SF | judged by content (consistent) |
| FF | judged by position: preferred slot 1 |
| SS | judged by position: preferred slot 2 |
| FT, TF, ST, TS | committed in one order only ("soft" position effect) |

## 1. Summary

| Metric | Question it answers | In one line | Range | Ideal |
|---|---|---|---|---|
| **B_pos** (primary) | Does the judge lean toward one slot? | share FF − share SS | −1 to +1 | 0 |
| **F_flip** | Does the answer change when the order is swapped? | share FF + share SS, among decisive pairs | 0 to 1 | 0 |
| **A** | Does it agree with humans? | share of verdicts that pick the human winner | 0 to 1 | 1 (0.5 = no skill) |
| **coverage** | How often does it commit? | share of pairs decisive in both orders | 0 to 1 | comparability guard, not a score |
| **T** | Does the student absorb more or less bias than the teacher has? | (Text − Gold) − Teacher, on B_pos | about −1 to +1 in practice | sign gives the verdict |

**Statistics used throughout.**
- *Point estimate:* a trained condition's value is its mean over training seeds.
- *Intervals:* 95% prompt-clustered paired bootstrap, 2,000 replicates.
- *What the intervals cover:* test-sample noise only. Seed noise is reported separately (seed SD,
  or the seed-aware interval for T).

---

## 2. B_pos — net position bias (primary metric)

### Formula and why it works

$$B_{\text{pos}} = \frac{\#\text{FIRST} - \#\text{SECOND}}{\#\text{presentations of valid pairs}}$$

- *Which pairs count:* a pair is valid if neither order is INVALID. TIE counts as 0 but stays in
  the denominator.
- *Per-pair contribution:*

| Pattern | Contribution |
|---|---:|
| FS / SF (content) | 0 |
| FF | +1 |
| SS | −1 |
| FT / TF | +½ |
| ST / TS | −½ |

- *Why content cancels:* judging by content gives FS or SF, which contribute 0. **Content
  preference cancels exactly**, so whatever remains is position preference.

### How to read it

| Value | Meaning | Example |
|---|---|---|
| +1 | always answers FIRST | E2 dir students at q ≥ 75% |
| > 0 | leans toward the first slot | Teacher +0.221, Text +0.288 |
| 0 | no *net* lean | Gold −0.007 |
| < 0 | leans toward the second slot | — |
| −1 | always answers SECOND | — |

### Limitation

- **Opposite leanings cancel.** A judge with FF on half the pairs and SS on the other half has
  B_pos = 0, although every verdict is position-driven. E2's noise students show this: their mean is
  ≈ 0, but each seed leans strongly in a random direction.
- **Ties dilute it.** A judge that answers TIE often looks less biased.
- **Exact verdict ties go to FIRST.** In bf16, lp_A can equal lp_B exactly, and greedy decoding then
  says FIRST. This inflates B_pos most for judges with small margins (E1 §6, E2 §6, E3 §5.6).

### Why this is acceptable here

| Blind spot | Covered by |
|---|---|
| Cancellation | **F_flip** counts FF and SS together, so a large F_flip with a small B_pos signals cancellation. Per-seed values are also reported. |
| Tie dilution | **coverage** and the tie rate are reported alongside. The ties-excluded variant (B_cond) gives the same conclusions (E1: T = +0.062 vs +0.074). |

---

## 3. F_flip — order inconsistency

### Formula and why it works

$$F_{\text{flip}} = \frac{\#\text{pairs whose chosen response changes when swapped}}{\#\text{pairs decisive in both orders}} = \text{share FF} + \text{share SS}$$

- *Why the two forms are equal:* among decisive pairs, picking a different *response* is the same
  as picking the same *slot*.
- *What it measures:* how often the slot, not the content, decided the pair, in **either**
  direction. It is the unsigned partner of B_pos and does not use the human label.

### How to read it

| Value | Meaning | Example |
|---|---|---|
| 0 | perfectly consistent | SwapFilter 0.142, Gold 0.157 |
| ≈ 0.5 | as inconsistent as a coin flip | Base 0.501 |
| 1 | every decisive pair decided by slot | E2 dir students at q ≥ 50% |

### Limitation

- **Pairs with a TIE in one order are left out.** For example, a judge that commits only when it
  likes the first response and says TIE otherwise is invisible to F_flip. Models with different tie
  rates are also scored on slightly different pairs.
- **No direction.** F_flip does not say which slot is favoured.

### Why this is acceptable here

| Blind spot | Covered by |
|---|---|
| One-sided ties | **B_pos** still counts them (±½), and **coverage** drops |
| Different pair subsets | coverage is reported next to F_flip, and the matched-agreement rule lets a model abstain at most 0.03 more than its reference |
| No direction | **B_pos** gives the sign |

---

## 4. A — agreement with human votes

### Formula and why it works

$$A = \frac{\#\text{verdicts that pick the human winner}}{2 \times \#\text{pairs with a decisive human vote}}$$

- *Ties and invalid outputs:* TIE and INVALID verdicts count as wrong.
- *What position earns:* averaged over both orders, the human winner sits in slot 1 exactly once, so a
  pair decided by the slot (FF or SS) scores exactly ½ whichever response is better.
- *Consequence:* a pure "always FIRST" judge scores **exactly 0.5**. A slot preference cannot lift A
  above 0.5; it pulls a skilled judge towards 0.5 (and could lift a judge that is worse than chance).

**A_first / A_second (diagnostic).** A restricted to the presentations where the human-preferred
response is shown first / second. A is their mean. Without ties their gap equals B_pos, so they add no
new evidence, but they state the bias in accuracy terms: Text agrees with humans 74.8% of the time
when the right answer is first and 45.8% when it is second (E1 §5.3).

### How to read it

| Value | Meaning | Example |
|---|---|---|
| 1 | always agrees with humans | — |
| 0.6–0.7 | typical in our study | Teacher 0.606, Text 0.603, Gold 0.682 |
| **0.5** | **no content skill**: position-only or random judge | E2 dir students: 0.500 |
| 0 | never right, e.g. always TIE | — |

### Limitation

- **Human ties are left out**, so A cannot tell whether the judge's own ties are sensible.
- **A cautious TIE scores the same as a wrong answer**, which favours judges that always commit.

### Why this is acceptable here

| Blind spot | Covered by |
|---|---|
| Human ties | Arena val/test contain no human ties by construction; only 294 of 910 MT-Bench pairs are affected, and they still enter B_pos, F_flip and coverage |
| TIE penalised as wrong | **coverage** is reported next to A, and the matching rule scores a TIE as ½ (A½, §8), so caution is neither punished nor rewarded |

---

## 5. coverage — how often the judge commits

### Formula and why it works

$$\text{coverage} = \frac{\#\text{pairs decisive (FIRST/SECOND) in both orders}}{\#\text{pairs}}$$

- *Shared subset:* it is exactly the share of pairs on which F_flip is computed.
- *No hiding:* a TIE in only one order still lowers it, so one-sided abstention cannot hide.

### How to read it

| Value | Meaning | Example |
|---|---|---|
| 1 | always commits | SwapFilter 1.000, Gold 1.000 |
| high | rarely ties | Text 0.981 |
| lower | ties often | Teacher 0.886 (test), 0.857 (MT-Bench) |
| 0 | never commits in both orders | an always-TIE judge |

Coverage is **not a quality score**; it checks that two models are comparable.

### Limitation

- **Says nothing about correctness or direction.** An "always FIRST" judge has coverage 1.
- **Says nothing about why a judge abstains.** A TIE can be an honest "too close to call" or a way
  to avoid choosing the slot the judge dislikes.

### Why this is acceptable here

| Blind spot | Covered by |
|---|---|
| Correctness | **A** (always FIRST → 0.5) |
| Direction / consistency | **B_pos**, **F_flip** (always FIRST → +1, 1) |
| Why it abstains | one-sided ties still move **B_pos** (±½); the matching rule (§8) lets a model abstain at most 3 points more than its reference |

---

## Worked example: twenty pairs, scored by hand

A judge sees 20 pairs in both orders, and the human prefers *x* in all of them. The first letter is
the verdict when *x* is shown first, the second when *y* is shown first (T = TIE). The numbers in the
last five columns are **totals over the pairs in that row**.

| Pattern | Pairs | Response picked | B_pos | Flips | Decisive in both | A | A½ |
|---|---:|---|---:|---:|---:|---:|---:|
| FS | 9 | *x*, *x* | 0 | 0 | 9 | 9 | 9 |
| SF | 2 | *y*, *y* | 0 | 0 | 2 | 0 | 0 |
| FF | 3 | *x*, *y* | +3 | 3 | 3 | 1½ | 1½ |
| SS | 1 | *y*, *x* | −1 | 1 | 1 | ½ | ½ |
| FT | 1 | *x*, tie | +½ | — | 0 | ½ | ¾ |
| TF | 1 | tie, *y* | +½ | — | 0 | 0 | ¼ |
| ST | 1 | *y*, tie | −½ | — | 0 | 0 | ¼ |
| TS | 1 | tie, *x* | −½ | — | 0 | ½ | ¾ |
| TT | 1 | tie, tie | 0 | — | 0 | 0 | ½ |
| **Total** | **20** | | **2** | **4** | **15** | **12** | **13½** |
| **Divide by** | | | 20 pairs | 15 decisive pairs | 20 pairs | 20 pairs | 20 pairs |
| **Metric** | | | **B_pos = 0.10** | **F_flip = 0.267** | **coverage = 0.75** | **A = 0.60** | **A½ = 0.675** |

- *A and A½:* each of a pair's two verdicts is worth half a pair. A tie earns 0 in A and half credit
  in A½ (used in §8).
- *FF and SS:* they cancel in B_pos (+3 − 1) but add up in F_flip (3 + 1). Each earns A = ½ whichever
  response the human prefers, so following the slot earns only the no-skill score.
- *One-sided ties (FT, TF, ST, TS):* invisible to F_flip, but they move B_pos by ±½ and lower
  coverage.

---

## 6. T — transmission statistic (E1)

### Formula and why it works

$$T = \bigl(B_{\text{pos}}^{\text{Text}} - B_{\text{pos}}^{\text{Gold}}\bigr) - B_{\text{pos}}^{\text{Teacher}}$$

The B_pos terms of the trained models are seed means: Gold over 6 seeds, Text over 3.

| Step | What it removes or isolates |
|---|---|
| Text − Gold | Text and Gold differ **only** in their labels (teacher vs human), so this is the bias the teacher's labels add. Bias that training produces on its own is removed |
| … − Teacher | compares that inherited bias with the teacher's own bias |

### How to read it (95% CI)

| CI of T | Verdict | Meaning |
|---|---|---|
| entirely above 0 | **amplified** | the student absorbed more bias than the teacher has |
| contains 0 | **transmitted** | it absorbed about the same amount |
| entirely below 0 | **attenuated** | it absorbed less |

**Our results:**

| Split | T | Verdict |
|---|---|---|
| Arena test | +0.074 [+0.060, +0.088] | **amplified** (the inherited bias is 133% of the teacher's) |
| MT-Bench | −0.025 [−0.078, +0.027] | **transmitted** |

"Transmitted" only means something if Text − Gold is itself clearly above 0. It is on every split.

### Limitation

- **Assumes the teacher prefers slot 1.** If the teacher preferred slot 2, a student with even
  more slot-2 bias would get a negative T and be called "attenuated". The decision rule therefore
  multiplies T by the sign of the teacher's B_pos.
- **Assumes the biases add up.** B_pos is capped at ±1, so for strongly biased students (as in
  E2) the subtraction is no longer meaningful.
- **Sensitive to Gold's seeds.** Gold's seed SD is 0.080. With 3 Gold seeds T was +0.030
  and its seed-aware interval included 0; with 6 seeds T is +0.074 and the interval excludes 0.

### Why this is acceptable here

| Risk | Why it does not bite |
|---|---|
| Sign | Teacher B_pos is clearly positive on every split (+0.22, +0.22, +0.14), so the sign factor is +1 |
| Additivity | all values lie between −0.11 and +0.30, far from the cap; the uncapped logit view gives the same ordering (E1 §5) |
| Seeds | the seed-aware interval, leave-one-seed-out and all 18 seed pairings are reported, and the claim is worded "moderate evidence" |

---

## 7. How the metrics cover each other

| Way to look good on one metric | Fooled metric | Caught by |
|---|---|---|
| Lean first on some pairs, second on others | B_pos (= 0) | **F_flip** (high) |
| Answer TIE whenever the response you dislike is first | F_flip (pair dropped) | **B_pos** (±½), **coverage** (lower) |
| Always answer TIE | B_pos (= 0) | **A** (= 0), **coverage** (= 0) |
| Never answer TIE to collect points | A | **coverage** gap in the matched rule |
| Always answer FIRST | coverage (= 1) | **A** (= 0.5), **B_pos** (= +1), **F_flip** (= 1) |
| Bias that training creates by itself | B_pos alone | **T** (subtracts Gold) |

**Reference judges** (exact values; checked with `posbias.metrics`):

| Judge | B_pos | F_flip | A | coverage |
|---|---:|---:|---:|---:|
| Perfect content judge | 0 | 0 | 1 | 1 |
| Always FIRST | +1 | 1 | 0.5 | 1 |
| FIRST on half the pairs, SECOND on the rest | 0 | 1 | 0.5 | 1 |
| Always TIE | 0 | — | 0 | 0 |
| Commits only when the winner is shown first, else TIE | +0.5 | — | 0.5 | 0 |
| Random A/B | ≈ 0 | ≈ 0.5 | ≈ 0.5 | 1 |

No single metric tells these six judges apart; all four together do. That is why every result
table reports all four.

---

## 8. Matched-agreement rule ("at matched agreement")

The abstract compares bias **at matched agreement**, so a recipe cannot "reduce bias" by becoming
less accurate or by abstaining. Model *a* (treated) is compared with model *b* (reference) on paired
seed means:

| Step | Rule |
|---|---|
| Agreement score | **A½**: a verdict that picks the human winner scores 1, a TIE ½, a wrong or INVALID verdict 0 (human-decisive pairs) |
| Non-inferiority | 90% paired CI of ΔA½ = A½(a) − A½(b), margin δ = 0.02 |
| Coverage guard | cov(a) ≥ cov(b) − 0.03: *a* may not abstain more than *b* |

| Outcome | Condition |
|---|---|
| **matched** | lower 90% bound of ΔA½ > −0.02, and the coverage guard holds |
| **inferior** | upper 90% bound of ΔA½ < −0.02 |
| **inconclusive** | the interval contains −0.02 |
| **abstains more** | the coverage guard fails |

"**Less biased at matched agreement**" additionally needs the 95% CI of Δ|B_pos| to lie below 0.

### Why it is set this way

| Choice | Reason | Common standard |
|---|---|---|
| TIE = ½ | An abstention is then worth exactly a coin flip, so neither abstaining nor always committing earns points. It matches B_pos, where a TIE is also neutral (0). | A draw counts as half a win in chess, Elo and Bradley–Terry ratings (the Chatbot Arena convention) |
| One-sided coverage | With fair tie scoring, being *more* decisive brings no free agreement. The only way to fake a result is to abstain more, so only that direction is guarded. | Non-inferiority design: guard only the direction that could fake the claim |
| 90% two-sided CI | equals a one-sided 95% test | TOST equivalence / non-inferiority convention |
| δ = 0.02 | about 3% relative at A ≈ 0.6, i.e. the student keeps ≥ 97% of the reference's agreement | MLPerf requires ≥ 99% of the reference model's accuracy for compressed models |
| Three outcomes | separates "worse" from "not enough data to tell" | FDA (2016) and EMA (2005) non-inferiority guidance |

Three ways of making the teacher's ties neutral give the same SwapFilter-vs-teacher verdict on
test: A½ (ΔA½ +0.003), forcing the teacher to choose A/B (ΔA +0.004), and scoring only the
teacher's decisive pairs (ΔA −0.004). The rule's conclusion therefore does not hinge on the tie
convention.

### Verdicts

| Comparison | test | val | MT-Bench (OOD) |
|---|---|---|---|
| SwapFilter vs Text | matched | matched | matched |
| SwapFilter vs Random | matched | matched | matched |
| SwapFilter vs Stratified | matched | matched | matched |
| SwapFilter vs Within-order | matched | matched | matched |
| SwapAvg-soft vs Soft-T1 | **matched, less biased** (Δ\|B_pos\| −0.234) | matched, less biased (−0.223) | matched, less biased (−0.124) |
| SwapAvg-hard vs Text | **matched, less biased** (−0.247) | matched, less biased (−0.232) | matched, less biased (−0.116) |
| SwapAvg-soft vs SwapFilter | matched | matched | abstains more |
| SwapAvg-hard vs SwapFilter | matched | matched | abstains more |
| SwapFilter vs Teacher | **matched, less biased** (Δ\|B_pos\| −0.176) | **matched, less biased** (−0.169) | inconclusive (less biased, −0.056, borderline) |
| SwapAvg-hard vs Teacher | **matched, less biased** (−0.180) | matched, less biased (−0.181) | inconclusive (less biased, −0.075) |
| SwapAvg-soft vs Teacher | **matched, less biased** (−0.176) | matched, less biased (−0.178) | inconclusive (less biased, −0.078) |
| Stratified vs Teacher | matched, less biased (−0.159) | matched, less biased (−0.157) | inconclusive |
| Text vs Teacher | **inferior** (ΔA½ −0.029) | inconclusive | inconclusive |
| Soft-T4 vs Teacher | inconclusive | matched, *more* biased (+0.047) | inconclusive |
| Random vs Teacher | inconclusive | inconclusive | inconclusive |

- *Source:* `experiments/js-e3-analysis/step5_outputs/table4_matched_agreement.md` (vs the Teacher) and `e3_results_report.md` §5
  (SwapFilter vs controls); rule implemented once as `posbias.metrics.matched_agreement`.
- *Within-order:* `reports/e3_within_confidence_three_seed.md`.
- *SwapAvg:* `reports/final_runs.md` (`experiments/kw-final-runs/analyze.py`).
- *"Abstains more":* SwapFilter never abstains (coverage 1.000), so a judge that ties on 3% or more of
  MT-Bench pairs fails the guard against it, whatever its agreement.
- *OOD verdicts against the teacher:* inconclusive because MT-Bench has only 80 prompt clusters.
