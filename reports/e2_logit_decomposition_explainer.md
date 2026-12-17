# E2 explained: the dir / noise design and the log-odds decomposition (Fix 1)

> **Status: final numbers (2026-11-29), exploratory analysis.** The full E2 conclusions are in [`writeup/E2.md`](../writeup/E2.md).
> - The decomposition is a secondary analysis added after seeing the E2 results (docs/decisions.md 2026-11-28). The main E2 conclusions still rest on B_pos and E_pos; see [`reports/e2.md`](e2.md).
> - Numbers below are on Arena test, each condition averaged over 6 seeds (s0–s5), from `reports/logit_decomposition_test.json`.
> - The CIs below reflect only test-sample noise, not variation between seeds.

## 1. The purpose of E2: why there are two conditions, dir and noise

E2 uses a single model: every student is Qwen2.5-1.5B, LoRA-trained from the same starting point with identical training settings.
- **dir** and **noise** are two ways of corrupting the training labels, not two models.
- One student is trained per corruption mode × dose q (the share of pairs corrupted) × seed.

**Hypothesis under test (H1):** the **direction** of label errors (towards the first slot) makes the student learn position bias — not merely "more wrong labels make a worse student".

**Changing labels to "first wins" alone is not enough**, because a student could become biased for three reasons:
- there are more wrong labels;
- the two orders of the same pair now have inconsistent labels;
- all errors point to the first slot.

We want to test only the third. noise is the control that rules out the first two.

Here is one corrupted pair, where the human prefers x:

| | XY order (x first) | YX order (x second) |
|---|---|---|
| Gold (correct labels) | FIRST | SECOND |
| **dir** | FIRST | **FIRST** (changed) |
| **noise** (half of the pairs) | FIRST | **FIRST** (changed) |
| **noise** (the other half) | **SECOND** (changed) | SECOND |

The two conditions are identical in every respect below:
- the same pairs are corrupted;
- exactly one order of each pair is changed;
- label accuracy is the same, 1 − q/2;
- a corrupted pair no longer carries information about which response is better.

**The only difference is the direction of the errors:** all of dir's errors point to the first slot; half of noise's point to the first and half to the second, so they have no net direction.

So **E_pos = B_pos(dir) − B_pos(noise)** isolates the effect of error direction itself. This is E2's main effect.

## 2. Why greedy B_pos plateaus at q = 0.5

- B_pos is bounded above by 1.
- The student amplifies the label bias about 2×: at q = 0.25 the label B_pos is 0.25 and the student's is about 0.51.
- At that rate it must hit 1 around q ≈ 0.5.

So this is a **ceiling of the metric**, not a sign that the model's behaviour stops changing. Seeing what happens beyond q ≥ 0.5 requires an unbounded quantity, which is Fix 1.

## 3. First, m: it is a log-odds, not a probability

- For each judgment the model gives **log-probabilities** for A and B: `lp_A` = ln P(A), ranging from −∞ to 0.
- Define **m = lp_A − lp_B = ln( P(A) / P(B) )**: how strongly the model favours the response shown first.
- m ranges from −∞ to +∞, not 0 to 1:

| m | P(A) / P(B) | Meaning |
|---:|---:|---|
| 0 | 1 | A and B equally likely |
| +1 | about 2.7 | leans to A |
| +2 | about 7.4 | clearly prefers A |
| −2 | about 1/7.4 | clearly prefers B |

For example, with P(A) = 0.8 and P(B) = 0.1, m = −0.22 − (−2.30) = 2.08.

Greedy decoding only looks at the sign of m: if m > 0 it picks A.

## 4. Splitting m into a position component and a content component

Assume m is the sum of two parts:
- **p (position preference):** a preference for the first slot, regardless of which response is in it.
- **c (content preference):** a preference for response x over response y, regardless of slot. c > 0 means x is preferred.

m measures "how much the model favours the response in slot A": the position preference plus "how much better the response in slot A is than the one in slot B":
- **XY order:** slot A holds x and slot B holds y, so the content part is +c and **m_XY = p + c**.
- **YX order:** slot A holds y and slot B holds x, so the content part is −c and **m_YX = p − c**.

Two equations, two unknowns:
- **Position component p = (m_XY + m_YX) / 2:** c cancels in the sum.
- **Content component c = (m_XY − m_YX) / 2:** p cancels in the difference.

**Analogy:** a referee gives whoever speaks first a bonus of p points, and also thinks x argues better than y by c points.
- When x speaks first, x leads by p + c.
- When y speaks first, the first speaker (y) leads by p − c.

**This split is possible because every pair is judged in both orders**, a design rule of the project from the start.

**Approximation:** the model's position preference may be stronger on hard pairs, so p is not exactly the same for every pair. Its average over all pairs is still meaningful.

## 5. How the split works in practice: a real example

Pair `0060fff290ca7eb7` in the test set; the human prefers x. Each run stores two rows per pair (XY and YX) with `lp_a` and `lp_b`.

**Step 1: compute m for each row.** Results for the dir-q50 s0 student:

| Order | lp_A | lp_B | P(A) / P(B) | m | Greedy picks |
|---|---:|---:|---|---:|---|
| XY | −0.143 | −2.018 | 0.87 / 0.13 | **1.875** | A (x, correct) |
| YX | −0.430 | −1.055 | 0.65 / 0.35 | **0.625** | A (y, wrong) |

**Step 2: compute p and c for each pair.**
- p = (1.875 + 0.625) / 2 = **1.25**: a clear preference for the first slot.
- c = (1.875 − 0.625) / 2 = **0.625**: still prefers x, in agreement with the human.

Judged by greedy verdicts alone, this student "picked A both times" and got the YX presentation wrong. The split shows that it still believes x is better; its position preference simply outweighs its content preference.

On the same pair, the Gold s0 student gives m_XY = 0.375 and m_YX = −1.375, so p = −0.5 and c = 0.875. It picked x both times.

**Step 3: aggregate the 6,781 pairs into a few numbers per run.**
- **Position shift** = the mean of p over all pairs, in logits, unbounded.
- **Content SD** = the standard deviation of c, the scale of content margins.
- **std_shift** = position shift ÷ content SD. Logit scales differ a lot between models, so use this number when comparing the Teacher with students.
- **Content AUC** = ranking skill of c against the human labels; see Section 7.

**Step 4: average each condition over seeds, then compare conditions.**

## 6. The roles of dir and noise in Fix 1

| Role | Condition | Expectation |
|---|---|---|
| Treatment | dir | position component grows with q |
| Control | noise | position component stays near 0 |
| Baseline | Gold (q = 0) | starting point of both components |

Results (test, 6 seeds):

| q | greedy B_pos dir | **position shift dir** | **position shift noise** | **content AUC dir** | **content AUC noise** |
|---|---:|---:|---:|---:|---:|
| 0 (Gold) | −0.01 | −0.04 | −0.04 | 0.762 | 0.762 |
| 0.25 | +0.51 | +0.60 | −0.05 | 0.750 | 0.749 |
| 0.50 | +1.00 | +1.17 | −0.06 | 0.735 | 0.726 |
| 0.75 | +1.00 | +1.97 | −0.05 | 0.712 | 0.683 |
| 1.00 | +1.00 | +22.0* | −0.03 | 0.557 | 0.509 |

\* At q = 1 the labels can be fitted perfectly (training loss goes to 0) and the logits are unbounded, so this point is excluded from the linear trend.

**How to read the table:**
- **Position component:** dir rises with q (slope about 2.64 logits between 0 and 0.75), while noise stays near 0. The position preference therefore comes from the direction of the errors, consistent with the H1 mechanism.
- **Content AUC:** by design both conditions lose the same amount of content information, and at low doses they indeed do (0.750 vs. 0.749). So dir's higher B_pos is not because it understands content worse than noise.
- **For q ≥ 0.5 the student is not "blindly picking A":** at q = 0.5 and 0.75, content AUC is still close to Gold's; the position shift simply exceeds the content margins (content SD about 0.61 at q = 0.5), so greedy picks A every time. Only at q = 1 does the student truly stop using content.
- **noise's "random-direction bias" is explained too:** noise training compresses content margins strongly (content SD only 0.12 at q = 0.75, vs. 1.32 for Gold), so a small random position shift decides the greedy choice, and the sign of B_pos differs between seeds.

## 7. Why the content component is measured with AUC

**Definition:** draw one pair where the human chose x and one where the human chose y; AUC is the probability that the model gives the former a higher c than the latter.
- 0.5 means no content skill; 1 means perfect ranking.
- Pairs the human judged a tie (MT-Bench only) are excluded from AUC but included in the position shift.

**A small example** with four pairs:

| Pair | Human chose | c |
|---|---|---:|
| 1 | x | +0.9 |
| 2 | x | +0.1 |
| 3 | y | −0.6 |
| 4 | y | +0.3 |

There are four "x-group vs. y-group" combinations; in three of them — (1,3), (1,4), (2,3) — the x-group pair has the larger c. AUC = 3/4 = 0.75.

**Why AUC:**
1. **Scale-free:** content SD ranges from 1.32 (Gold) to 0.12 (noise-q75), and is 7.3 for the Teacher, so raw c values are not comparable. AUC only looks at the ranking and answers "can it still tell which response is better?".
2. **Unaffected by position preference:** human agreement A comes from greedy choices and is contaminated by position preference. dir-q50 has A of only 0.50, but its content AUC is 0.735. AUC uses c, from which the position effect has been removed.
3. **Compares dir and noise at equal label accuracy:** it directly tests the design premise that "both conditions lose the same amount of content".

## 8. What E2 + Fix 1 support, and what they do not

**Supported:**
- **H1 holds.** The primary metric E_pos is positive at every dose, for every seed, on test and on OOD. Fix 1 gives the same answer mechanistically: dir and noise lose similar content, and differ only in the position component.
- **The claim "for q ≥ 0.5 the student blindly picks A" must be corrected.** Saturation of the greedy metric does not mean the student has abandoned content.
- **noise's per-seed bias has varying direction because content margins are compressed.**
- **Fix 1 is unaffected by the exact-tie issue:** when lp_A equals lp_B exactly, m = 0, which does not push the result towards the first slot.

**To be stated carefully:**
- **"Linear" depends on the scale.** In raw logits, dir's position shift is approximately linear for q ≤ 0.75; but content margins shrink at the same time, so on the std_shift scale it grows faster (0.69 → 1.92 → 4.86). Also, q = 1 was excluded after seeing the results, leaving only 4 points.
- **"Equal content loss" holds only at low doses.** At q = 0.75, dir's AUC (0.712) exceeds noise's (0.683). A possible reason is that dir's errors can be explained by a single rule ("pick the first"), whereas noise's errors have no pattern and force the model to compress all its judgments. This is a hypothesis, not tested. It does not weaken H1: noise understands less content, yet its mean position shift is still 0.
- **m = p + c is an approximation.**
- **E2's errors are artificially constructed ("random pairs, always pick first"), the easiest possible shortcut to learn**, so E2 measures an **upper bound** on how much label bias a student absorbs and does not transfer directly to a real Teacher (see [`e2.md`](e2.md) §4).
- **Scope:** one model family, one prompt, 8,000 training pairs.
- **Fix 1 cannot pin down the exact shape of the curve between 0 and 0.5**; that needed intermediate doses, which were later run at q = 12.5% and 37.5% (see [`final_runs.md`](final_runs.md)).

## 9. Code and reproduction

- `posbias.metrics.logit_table`: Steps 1–2, giving p and c for each pair.
- `posbias.metrics.logit_decomposition`: Step 3, outputs position_shift, content_sd, std_shift and content_auc. Accepts bootstrap weights.
- `experiments/e2_logit_decomposition/decompose.py`: Step 4, aggregates all E1 and E2 runs with a paired, prompt-clustered bootstrap (2,000 replicates). Writes `reports/logit_decomposition_{test,ood}.json`.

Reproduce (CPU, from the repository root, with the saved runs in `runs/`):

```bash
uv run python experiments/e2_logit_decomposition/decompose.py --split test
uv run python experiments/e2_logit_decomposition/decompose.py --split ood
```

If some runs are not downloaded, add `--allow-missing` to compute partial results; missing runs are listed under `missing_runs` in the JSON.
