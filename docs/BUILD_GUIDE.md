# BUILD_GUIDE.md — Technical Implementation Guide
**Position Bias Transfer in Distilled LLM Judges**

> **Status: design specification written before the experiments.** Kept because code and
> `docs/decisions.md` cite its section numbers. Where the two differ, `docs/decisions.md` (dated
> log) and the final report win; for results see [`writeup/`](../writeup/README.md). Folder names
> here predate the final layout — see [`experiments/README.md`](../experiments/README.md).
>
> **For:** whoever writes code: the coding agent or a teammate.
> **Companion:** [`PROJECT_GUIDE.md`](./PROJECT_GUIDE.md), with **the same section numbers (§0–§16)**.
> "Guide §N" holds the rationale for the rules in §N here.
> **Source of truth:** the project abstract. Tags: **(abstract)** stated in the abstract;
> **(staff)** added to answer the course staff's comments; **(impl)** implementation choice with a
> default the team may change (log it in `docs/decisions.md`). On any conflict the abstract wins.
> **Starting point:** the repo created by `bootstrap_skeleton.py`. `core.py`, `data.py`, `judge.py`,
> `metrics.py` and `scripts/reference_e2e.py` already work and are tested (`make test`).

---

## §0 How to use this document (rules for the implementer)
1. Build in **vertical slices** (§15). A slice is done when it writes run folders (§4.3) that `posbias.metrics` can read.
2. Never re-implement content↔slot conversion, the prompt, verdict tokens or metrics. Import them from `posbias.core` and `posbias.metrics`.
3. New code starts in `experiments/<initials>-<topic>/`. Promote it to `src/posbias/` (with a test) only when a second slice needs it.
4. **No premature abstraction.** No config frameworks, registries, CLIs or orchestration layers. A sweep is a for-loop over conditions × seeds that writes run folders.
5. vLLM, transformers and PEFT APIs drift. Check the installed version's signatures, and record package versions in every `config.json`.
6. Never commit data, adapters, weights or `.env`. Don't launch long GPU jobs unless asked.
7. Any deviation from this document: one dated line in `docs/decisions.md`.

---

## §1 Project overview
- **Research question (abstract):** how do text and logit distillation differ in transmitting, amplifying or
  attenuating position bias from teacher to student, and can a bias-aware recipe reduce position bias
  while preserving human agreement?
- **H1–H3 (abstract):** Guide §1.
- **Assets:**
  | Role | Asset | Notes |
  |---|---|---|
  | Teacher (abstract) | `Qwen/Qwen2.5-7B-Instruct`, frozen, vLLM | ~15 GB bf16; fits one L4 (24 GB) unquantized |
  | Student (abstract) | `Qwen/Qwen2.5-1.5B-Instruct` + LoRA | same fixed checkpoint for every condition |
  | Main data (abstract) | `lmsys/lmsys-arena-human-preference-55k` | ~57.5k rows; `prompt`, `response_a`, `response_b` are lists, numpy arrays or JSON strings; `winner_model_a/b`, `winner_tie` |
  | OOD (abstract) | `lmsys/mt_bench_human_judgments`, split `human`, `turn == 1` | columns `question_id, model_a, model_b, winner, judge, conversation_a, conversation_b, turn` |
  | Demos/tests only | `Qwen/Qwen2.5-0.5B-Instruct`; tiny random Qwen2 built in `tests/test_hf_judge.py` | never used for results |
- **Experiments:**
  | Exp | Conditions | Seeds | Eval splits |
  |---|---|---|---|
  | E1 | base, teacher (no training); gold, text (trained) | trained: s0–s2 | val, test, ood |
  | E2 | dir-q25…q100, noise-q25…q100; q0 = E1 gold | s0–s2 | test, ood |
  | E3 | text (from E1), soft-t1/t2/t4, swapfilter, rand-swapsize, strat-swapsize | s0–s2 | val, test, ood |
  | E4 | teacher, base, best E1/E3 students | — | test (throughput, cost) |
  | E5 | all of the above | — | ood |

---

## §2 Core concepts and notation (implemented in `core.py`)
- **Pair:** prompt + responses X (= original `response_a`) and Y (= original `response_b`) + `human_label ∈ {X, Y, TIE}`.
  **`prompt_id`** identifies the normalized prompt (it is the bootstrap cluster and the split unit).
- **Order** `XY` | `YX`. A **presentation** is (pair, order). **Every pair is used in both orders** (abstract).
- **Slot** (judge output): FIRST | SECOND | TIE | INVALID. **Content**: X | Y | TIE | INVALID.
- **Mapping** (`core.to_content`, `core.to_slot`):
  FIRST/XY→X, SECOND/XY→Y, FIRST/YX→Y, SECOND/YX→X, TIE→TIE, INVALID→INVALID; `to_slot` is the inverse (INVALID raises).
- Worked example: Guide §2 (also a test fixture in spirit: one flip per treated pair).

---

## §3 Decisions

### 3.1 Fixed by the abstract
1. Teacher Qwen2.5-7B-Instruct frozen, served with vLLM; student Qwen2.5-1.5B-Instruct, LoRA, fixed checkpoint, matched update budget.
2. Arena 55k deduplicated and split by prompt (train / val / in-distribution test); MT-Bench turn 1 held out as OOD.
3. Every pair judged in both orders.
4. E1 decomposition Base/Gold/Text/Teacher on identical pairs; E2 directional vs disagreement-matched noise at q ∈ {0, .25, .5, .75, 1}; E3 recipe comparison including swap-consistency filtering vs a size-matched random subset and soft-label distillation at T ∈ {1, 2, 4}; E4 throughput and cost; E5 OOD.
5. Metric hierarchy: primary B_pos (first − second selection rate, ties zero); secondary F_flip; reported throughout: A, A/B/Tie rates, invalid rate, decisive-pair coverage.
6. Three seeds per key condition; bootstrap CIs clustered by prompt.
7. All temperatures and filters selected on validation only.
8. Hardware: NVIDIA L4 in us-central1 (~$0.71/h); 30-minute checkpoints against preemption.

### 3.2 Added for the course staff
- **S1** E2 corruption rule (§9.4).
- **S2** text-vs-logit specification: teacher probabilities (§8.3), soft targets and loss (§9.3, §10.3), low-confidence definition (§11.3), held-fixed settings (§10.4).
- **S3** matched-agreement rule (§12.5).
- **S4** difficulty-matched subset control (§9.7).
- **S5** pilot-validated compute with documented N, sequence length and steps (§13).
- **S6** links and licences (§16).
- **Consequence:** E2 has 27 runs, of which q=0 is shared with E1 Gold.

### 3.3 Implementation choices (defaults; owner may change with a log line)
| ID | Choice | Default |
|---|---|---|
| D2 | max judge-prompt tokens (either order); longer pairs dropped | 2048 |
| D3 | split ratios by prompt hash, salt `v1` | 0.7 / 0.1 / 0.2 |
| D4 | training pairs N / optimizer steps S / effective batch E | 8000 / 500 / 32 (set by the pilot) |
| D11 | learning rate | 1e-4 (pilot grid {5e-5, 1e-4, 2e-4} on Text, val A) |
| D12 | Arena scope | single-turn, complete, distinct responses, decisive human vote |
| — | verdict format | forced prefix `[[`; A/B/C; greedy primary, constrained sensitivity |
| — | Text label | constrained argmax over A/B/C (so every presentation is labeled) |
| — | loss support | restricted to the 3 verdict tokens |
| — | LoRA | r=16, alpha=32, dropout 0.05, targets q,k,v,o,gate,up,down |
| — | teacher train labels | first 12,000 train pairs in `pair_id` order |
| — | MT-Bench labels | majority vote per unordered (question, model pair); ties excluded from A |

---

## §4 Repository and conventions

### 4.1 Layout
```
src/posbias/{core,data,judge,metrics}.py     tested core (grow by promotion)
scripts/reference_e2e.py                      template for every experiment
scripts/gcp/{create_vm,startup,vm_bootstrap,bucket_setup}.sh
experiments/<initials>-<topic>/               sandbox (ruff-excluded, no review)
runs/                                          git-ignored; synced to gs://<bucket>/runs
reports/                                       committed figures/tables + generating scripts
tests/                                         tests for src/ only (CPU, < 1 min)
docs/{PROJECT_GUIDE,BUILD_GUIDE,decisions,VM_RUNBOOK}.md
```

### 4.2 Promotion rule
A function moves into `src/posbias/` when a second slice needs it, together with a test, in a reviewed PR.
Expected promotions: the training loop and conditions (after S3 and S4), the paired bootstrap (S5),
and VLLMJudge (S2, immediately, because several slices use it).

### 4.3 Run-folder contract
```
runs/<experiment>/<condition>__s<seed>/
  adapter/                 PEFT save_pretrained (trained runs only)
  train_table.parquet      §9.1 columns (trained runs only)
  train_log.jsonl          step, loss, lr, tokens/s, peak memory (trained runs only)
  train_config.json        all training settings + label metrics (§9.8) + versions + git SHA
  eval/<split>/            written by reference_e2e.py-style code
    config.json            args, judge id, adapter path, prompt_version, n_pairs, versions, seconds, GPU
    presentations.parquet  pair columns + order + lp_a, lp_b, lp_c, greedy_slot, constrained_slot, verdict_mass
    metrics.json           {"greedy": {...}, "constrained": {...}, "greedy_ci95": {...}}
```
- Pseudo-runs: `runs/e1/base__s0/` and `runs/e1/teacher__s0/` have only `eval/`. The teacher is frozen, so it has a single seed.
- Shared runs are referenced, not copied: E2 q=0 reads `runs/e1/gold__s*`, and E3 Text reads `runs/e1/text__s*`.

### 4.4 Naming
- Conditions: `base, teacher, gold, text, soft-t1, soft-t2, soft-t4, dir-q25, dir-q50, dir-q75, dir-q100,
  noise-q25 … noise-q100, swapfilter, rand-swapsize, strat-swapsize`.
- Seeds: `s0, s1, s2`. Splits: `train, val, test, ood`.

---

## §5 Environment and GCP
- Python 3.11 via uv. Extras: `ml` (torch, transformers, peft, accelerate), `vllm` (Linux only), `dev` (pytest, ruff).
  - Laptop: `uv sync --extra dev --extra ml`
  - VM: `uv sync --all-extras`
  - CI: `--extra dev` only. CI never downloads models; `tests/test_hf_judge.py` skips without torch.
- Add dependencies with `uv add` and commit `uv.lock`.
- VMs: `scripts/gcp/create_vm.sh <name>` creates a `g2-standard-4` VM (1× L4, 16 GB RAM, 100 GB pd-balanced)
  from image family `common-cu129-ubuntu-2204-nvidia-580` (CUDA 13 wheels need driver 580). It tries
  zones a, b and c, and the startup script installs a 60-minute idle auto-shutdown. Use `g2-standard-8`
  only if the 7B teacher fails to load with 16 GB RAM.
- Bucket: `scripts/gcp/bucket_setup.sh <bucket> <project> user:<email>… serviceAccount:<sa>…`; `make push-runs` / `make pull-runs` (they need `POSBIAS_GCS_BUCKET` in `.env`).
- Budget (abstract): $400–500 total; plan ~$114; record GPU-hours in each `config.json` (`seconds`, `gpu`).

---

## §6 Data
- **6.1 Arena loading (implemented, `data.load_arena`).** `parse_turns` accepts list, tuple, numpy array or JSON string.
  - **Filters (D12):** one turn; prompt and both responses non-empty strings; `norm_text(a) != norm_text(b)`; `winner_tie == 0`; exactly one winner.
  - **Labels:** X = `response_a`, `human_label` = X if `winner_model_a == 1` else Y.
- **6.2 IDs and dedup (implemented).** `norm_text` = NFKC → collapse whitespace → strip → lowercase (hashing only).
  `prompt_id = sha1(norm(prompt))[:16]`; `pair_id = sha1(prompt_id + "|" + sorted(sha1(norm(x)), sha1(norm(y))))[:16]`
  (order-invariant) for Arena. For duplicate Arena rows, align labels to the first row's response order;
  drop groups whose aligned labels conflict, then sort by `pair_id`. MT-Bench IDs also include the
  unordered model pair so repeated response text from distinct model comparisons remains unique.
- **6.3 Split (implemented, `split_by_prompt`).** `u = int(sha1(prompt_id + "|" + salt), 16) % 10000 / 10000`;
  train if u < 0.7, val if u < 0.8, else test. **Training subset of size N** = the first N train pairs in `pair_id` order (nested across N).
- **6.4 MT-Bench (implemented, `data.prepare_mtbench` / `data.load_mtbench`).**
  - Load split `human`, keep `turn == 1`, and take the first user message and first assistant message from each conversation.
  - X = the alphabetically first model of the pair; majority vote per unordered (question_id, model pair); ties or no majority → TIE.
  - `prompt_id = "mtb-q{question_id}"`; keep `n_votes`.
- **6.5 Overlap exclusion (implemented, `data.exclude_arena_overlaps`).** Remove Arena pairs whose prompt matches any MT-Bench turn-1 question: exact `norm_text`
  match, or character 5-gram Jaccard ≥ 0.6, or containment ≥ 0.8 (brute force over 80 questions).
- **6.6 Length filter (implemented, `data.add_token_lengths` / `data.freeze_pairs`).** Keep a pair iff
  `max(len(prompt_ids(XY)), len(prompt_ids(YX))) ≤ D2`, using the student tokenizer. Assert that teacher and
  student tokenizers produce identical IDs on 50 samples (Qwen2.5 shares one tokenizer).
- **6.7 Frozen artifact (implemented by `experiments/data_freeze/freeze_pairs.py`).**
  `data/pairs_v1.parquet` (`PAIR_COLUMNS` + `split` + `source` + `n_tokens_xy/yx` + `n_votes`),
  uploaded with `--upload` to the shared bucket, plus `reports/data_funnel.md` with counts after every filter.
  All later slices load this file. Generate it with
  `uv run --extra ml python experiments/data_freeze/freeze_pairs.py`; outputs are never overwritten
  unless `--overwrite` is supplied.

---

## §7 Prompt and verdict tokens
- The v1 template (system + user), `ASSISTANT_PREFIX = "[["` and `VERDICT_TO_SLOT` are in `core.py`.
  Changing any text requires bumping `PROMPT_VERSION` and relabeling the teacher.
- Always pass an explicit system message: Qwen's chat template otherwise inserts its default one.
- **Token IDs** = `tokenizer(apply_chat_template(messages, tokenize=False, add_generation_prompt=True), add_special_tokens=False).input_ids`
  plus `tokenizer.encode("[[", add_special_tokens=False)`. Never tokenize a string with the verdict appended.
  Training inputs are exactly these IDs: the verdict is predicted at the last position (§10.2).
- `A`, `B` and `C` must each be one token (`HFJudge.__init__` asserts this). The verdict IDs are identical for teacher and student.

---

## §8 Judging and teacher labeling
- **8.1 Output contract (`judge.py`).** `score(presentations) -> presentations + [lp_a, lp_b, lp_c, greedy_slot, constrained_slot, verdict_mass]`.
  - `lp_*` are log-probs under the **full vocabulary** (not renormalized).
  - `greedy_slot` is the top-1 token's slot, or INVALID if it isn't A/B/C.
  - `constrained_slot` is the argmax over (lp_a, lp_b, lp_c).
  - Restricted probabilities at temperature T are derived later as `softmax([lp_a, lp_b, lp_c] / T)`; the normalizer cancels.
- **8.2 HFJudge (implemented).** Right padding, decoder hidden state gathered at `lengths − 1`, `lm_head` at
  that single position, `log_softmax`. It is verified against a plain full forward pass in `tests/test_hf_judge.py`.
  To evaluate a LoRA run, wrap the model with `peft.PeftModel.from_pretrained(base, adapter_dir)` before constructing `HFJudge`.
- **8.3 VLLMJudge (S2; teacher probabilities, staff).** Same columns.
  - Engine: `model`, `dtype="bfloat16"`, `max_model_len = D2 + 16`, `gpu_memory_utilization = 0.9`,
    `enable_prefix_caching = True`, `max_logprobs ≥ 20`; for students also `enable_lora = True` and `max_lora_rank ≥ 16`.
  - Prompts are passed as token IDs built by the same routine as `HFJudge.prompt_ids` (HF tokenizer).
    Sampling: `max_tokens = 1`, `temperature = 0`, `logprobs = 20`. Read the first position's top-20 → `lp_*`, top-1.
  - **Exact fallback:** if A, B or C is missing from the top-20, submit `prompt_ids + [tok]` for each of the three with
    `prompt_logprobs` enabled and read the last token's log-prob (prefix caching makes this cheap). Add a
    `scoring_method` column (`topk` or `exact`) and report the fallback rate.
  - Students use one `LoRARequest` per adapter in a single engine process. Never mix vLLM and training in one process.
- **8.4 Teacher labeling (S2).** Score both orders for the first 12,000 train pairs, all of val and test, and ood.
  - Train labels go to `data/teacher_v1/train.parquet`, used by §9.
  - val/test/ood results go to `runs/e1/teacher__s0/eval/<split>/`.
  - Write in shards of 2,000 presentations and skip finished keys on restart.
- **8.5 Scorer for reported numbers.** All final metrics (base, teacher, students) come from VLLMJudge.
  Cross-check: HFJudge vs VLLMJudge on 500 val presentations with the base student; constrained-verdict agreement must be ≥ 99%.

---

## §9 Training conditions
- **9.1 Training table:** `pair_id, prompt_id, order, target_probs (list[3] over FIRST, SECOND, TIE), tau, treated (bool)`.
  Both orders are present for every included pair. Hard conditions use one-hot `target_probs` and `tau = 1`.
- **9.2 Gold / Text.** Gold: one-hot of `to_slot(human_label, order)`. Text: one-hot of the teacher's `constrained_slot` for that presentation.
- **9.3 Soft(T) (staff).** `target_probs = softmax([lp_a, lp_b, lp_c] / T)` per presentation, from the teacher's per-order log-probs; `tau = T`, with T ∈ {1, 2, 4}.
- **9.4 E2 corruption (staff), exact algorithm.**
```
  D       = sorted(pair_ids of the N train pairs with human_label in {X, Y})
  sel     = int(sha1(f"select|{seed}").hexdigest(), 16) % 2**32        # separate from the training seed
  perm    = numpy.random.default_rng(sel).permutation(D)
  k       = round(q * len(D))
  treated = perm[:k]                                                   # nested across q for a seed
  side[j] = FIRST if j % 2 == 0 else SECOND                            # j = position in perm
  directional: treated pair -> target FIRST in both orders
  noise:       treated pair -> target side[j] in both orders
  untreated pairs (and any human-tie pairs) keep Gold targets
```
  **Invariants (tests):**
  - identical treated sets for directional and noise at the same (q, seed);
  - treated(q1) ⊂ treated(q2) for q1 < q2;
  - exactly one flipped presentation per treated pair in both modes, so k flipped presentations each;
  - directional training-label B_pos = k / N;
  - noise |training-label B_pos| ≤ 1 / N;
  - q = 0 gives exactly the Gold table.
- **9.5 SwapFilter.** Keep pair i iff `to_content(teacher_constrained_XY, XY) == to_content(teacher_constrained_YX, YX) ∈ {X, Y}`.
  Targets are Text. Its training-label B_pos is exactly 0; record that.
- **9.6 RandomSubset (abstract).** m = the SwapFilter kept count for the same N. Sample m of the N pairs with `rng(sel)`; Text targets.
- **9.7 StratifiedSubset (staff).**
  - Strata = (teacher-confidence quintile, §11.3, computed on train) × (tercile of `|len(response_x) − len(response_y)|` in characters).
  - In each stratum s, sample `m_s` = SwapFilter's kept count in s, uniformly from all N pairs in s, with `rng(sel)`; Text targets.
  - Record the Jaccard overlap with the SwapFilter set.
- **9.8 Label metrics.** For each table, compute `metrics.compute_metrics` with the argmax target as the verdict
  (B_pos, A against human, F_flip) and, for soft targets, the expected B_pos = mean(p_FIRST − p_SECOND).
  Store these in `train_config.json`; they feed the unified figure (§14).

---

## §10 Training
- **10.1 Model.** Student in bf16, `attn_implementation = "sdpa"`, gradient checkpointing with
  `enable_input_require_grads()`. Set the seed **before** wrapping with PEFT. LoRA per §3.3. Right padding; pad = tokenizer pad.
- **10.2 Forward at the verdict.** `h = model.get_decoder()(input_ids, attention_mask).last_hidden_state`;
  `h_last = h[range(B), lengths − 1]`; `z = h_last @ lm_head.weight[[id_A, id_B, id_C]].T` gives (B, 3).
  Never compute full-sequence logits. Reuse the gather code from `HFJudge` and promote it into a shared helper.
- **10.3 Loss (staff).** `loss = τ² · Σ_k p_k · (log p_k − log_softmax(z / τ)_k)`, averaged over examples, using `xlogy` where p_k = 0.
  Hard labels: τ = 1, which is cross-entropy. There is no hard/soft mixing.
- **10.4 Held fixed across all conditions (abstract matched budget + staff).**
  - Same N pairs (except §9.5–9.7), prompt v1, LoRA settings and base checkpoint.
  - AdamW (lr D11, betas 0.9/0.999, weight decay 0), 3% warmup then cosine to 10% of lr, grad clip 1.0.
  - Effective batch E examples, **S optimizer steps** (smaller tables run more epochs), seeds s0–s2, final-step checkpoint.
- **10.5 Batching.** Each epoch: permute with `rng(seed)`, chunk into groups of 64 × micro-batch, sort each chunk by length,
  split into micro-batches, then shuffle the micro-batch order. Continue across epochs until S × E examples have been consumed.
- **10.6 Checkpoints (abstract).** Save resume state (adapter, optimizer, scheduler, sampler position, RNG) every 30 minutes
  and resume automatically. Save the final adapter to `adapter/`; snapshots at 25/50/75/100% are optional, for the frontier.
- **10.7 Soft-label fallback (abstract).** Count soft-label training as "unstable" if the loss becomes NaN or diverges, or if
  val A < Base val A − 0.05 for every T. Then Text remains primary and Soft is reported as attempted.

---

## §11 Metrics (implemented, `metrics.py`)
- **11.1 Definitions.** With P = pairs, D = {h ≠ TIE}, V = {both presentations not INVALID}, R = {i ∈ V : both decisive}:
  | Tier | Metric | Formula |
  |---|---|---|
  | primary (abstract) | B_pos | (#FIRST − #SECOND over presentations of V) / (2·\|V\|) |
  | secondary (abstract) | F_flip | \|{i ∈ R : c_XY ≠ c_YX}\| / \|R\| |
  | reported (abstract) | A | Σ_{i∈D} Σ_o 1[c_{i,o} = h_i] / (2·\|D\|); ties and invalids count as failures (staff) |
  | reported (abstract) | first_rate, second_rate, tie_rate | #FIRST, #SECOND, #TIE / (2·\|P\|) |
  | reported (abstract) | invalid_rate; decisive_pair_coverage | #INVALID / (2·\|P\|); \|R\| / \|P\| |
  | supplementary | SwapCons, DoubleTie, A_first, A_second, G_order, valid_pair_coverage | see `metrics.py` |

  Empty denominators give NaN.
- **11.2 Identities (tests).**

  | Judge | A | B_pos | F_flip | first_rate | invalid_rate |
  |---|---|---|---|---|---|
  | Perfect | 1 | 0 | 0 | 0.5 | 0 |
  | Always FIRST | 0.5 | +1 | 1 | 1 | 0 |
  | Always wrong | 0 | 0 | 0 | 0.5 | 0 |
  | Always TIE | 0 | 0 | NaN | 0 | 0 |
  | Always INVALID | 0 | NaN | NaN | 0 | 1 |

  The four choice rates always sum to 1.
- **11.3 Teacher confidence (staff, H2).** With T = 1 restricted probabilities from the teacher's per-order log-probs:
  `pX = ½[p_XY(FIRST) + p_YX(SECOND)]`, `pY = ½[p_XY(SECOND) + p_YX(FIRST)]`, `pT = ½[p_XY(TIE) + p_YX(TIE)]`; `conf = max(pX, pY, pT)`.
  - **Low / mid / high** = terciles with cut points fit on **val** teacher labels, saved to `data/teacher_v1/conf_bins.json`.
  - Extra stratum: `teacher_swap_inconsistent`. Every §11.1 metric can be computed per bin.

---

## §12 Statistics
- **12.1 Cluster bootstrap (implemented, unpaired).** Resample `prompt_id` clusters with replacement, recompute on the pair
  table, take percentile CIs. Default B = 1000; use 2000 for final tables.
- **12.2 Paired (S5).** Precompute cluster→rows for the shared pair set, draw one set of cluster indices per replicate, and apply
  it to every run being compared. Assert identical pair sets first.
- **12.3 Seeds.** A condition's replicate value = the mean of its seeds' metrics under the same resample. Report the across-seed SD as well.
- **12.4 Effects.**
  - **E2 (abstract):** E_pos(q) = B_pos(dir, q) − B_pos(noise, q), with a paired CI; slope of student B_pos on
    training-label B_pos (OLS, bootstrap CI); Spearman ρ; monotonic flag (all successive differences > 0).
  - **E1 transmission (abstract):** T = (B_pos(Text) − B_pos(Gold)) − B_pos(Teacher), with a paired CI on test.
    Amplified if sign(B_Teacher)·T > 0 and the CI excludes 0; attenuated if < 0 and excludes 0; otherwise transmitted.
  - **H2 (staff):** the interaction [(Soft(T*) − Text) in the low bin] − [(Soft(T*) − Text) in the high bin] on B_pos and A.
- **12.5 Matched agreement.** Agreement is A½: per presentation on human-decisive pairs, 1 if the picked
  response is the human winner, ½ if TIE, 0 otherwise. a is matched to b iff the lower bound of the 90% paired CI of
  (A½_a − A½_b) > −0.02 and decisive_pair_coverage_a ≥ decisive_pair_coverage_b − 0.03; `inferior` if the upper bound
  < −0.02 (coverage permitting), `inconclusive` otherwise, `abstains_more` if the coverage condition fails. Output the
  verdict with the numbers (`posbias.metrics.matched_agreement`; E3: `experiments/e3_analysis/step4_sensitivity.py`).
- **12.6 Frontier (abstract).** A student is "below its teacher" iff it is matched to the teacher (12.5, with b = teacher) and
  its |B_pos| is lower with a paired CI excluding 0. Optional: interpolate B_pos at the teacher's A along the snapshot curve.

---

## §13 Pilot and compute (staff)
- **13.1 Pilot (Nov 15, one L4, ≤ 5 GPU-h).**
  1. Token-length percentiles for the frozen pairs.
  2. Top-10 next tokens after `[[` for teacher and base student on 200 val presentations.
  3. Teacher on 1,000 val pairs: prompts/s, prefill tokens/s, fallback rate, A, **B_pos**, F_flip.
  4. Student LoRA (Text or Gold), 300 steps: s/step, tokens/s, peak memory.
  5. vLLM evaluation speed for one adapter on 2,000 presentations.
  6. HF↔vLLM cross-check (§8.5).
  7. Optional LR grid (D11).

  Write `reports/pilot.md`.
- **13.2 Compute table.** Replace the abstract's estimates with measured values:
  `GPU-h per training run = S × E × mean_tokens / train_tokens_per_s / 3600`;
  `labeling GPU-h = Σ presentations × mean_tokens / teacher_tokens_per_s / 3600`;
  `eval GPU-h = presentations × mean_tokens / eval_tokens_per_s / 3600`; add 25% overhead.
  Document N, the max sequence length, mean and p95 tokens, S and E. If needed, choose N and S so a run takes about 1 GPU-hour (abstract E2: 30 runs ≈ 30 GPU-h).
- **13.3 Run counts.** E1 6 + E2 24 (+3 shared) + E3 18 = **48 training runs**. Evaluations: every trained run on test and ood, plus val for E1 and E3.

---

## §14 Experiments and read-outs
- Every table and figure is produced by a script in `reports/` from run folders, via `posbias.metrics` and the paired bootstrap.
  One colour per condition everywhere; 95% CIs; seed-averaged values.
- **E1:** table Base/Gold/Text/Teacher × {B_pos, F_flip, A, A/B/Tie rates, invalid, coverage}; Text−Base, Text−Gold, and T (§12.4) with verdict.
- **E2:** dose-response figure (B_pos vs q, directional and noise, CI bands; second panel F_flip; third panel A); E_pos(q) table; slope, ρ, monotonic flag.
- **E3:** recipes vs Text (paired), with T* = the argmax of val A over T (ties → smaller T), reported on test.
  Then the H2 bin table, and SwapFilter vs RandomSubset and vs StratifiedSubset on F_flip, B_pos and A with §12.5 verdicts.
- **Frontier:** A vs |B_pos| for all recipes and the teacher, with the §12.6 verdict.
- **E4 (abstract):** with identical vLLM settings, throughput (valid judgments/s) on 2,000 test presentations for teacher, base and best
  students, and `$ per 1k valid judgments = 0.71 × wall_hours / n_valid × 1000`. Also report labeling and training GPU-hours from `config.json`.
- **E5:** E1–E3 tables on ood; a sign-agreement table (same sign? CI excludes 0?).
- **Unified figure:** student test B_pos vs training-label B_pos (§9.8) for every trained condition.

---

## §15 Build plan (vertical slices, acceptance criteria)
| Slice | Owner | Deliverable | Done when | Target |
|---|---|---|---|---|
| S0 | — | skeleton (core, data, judge, metrics, reference, GCP) | `make test` green, `make demo` runs | done |
| S1 | 1 person | §6.4–6.7 frozen data + funnel | `pairs_v1.parquet` in bucket; funnel report; MT-Bench pairs; tests for new data functions | Nov 15 |
| S2 | 1 person | VLLMJudge (§8.3), pilot (§13.1), teacher labels (§8.4) | `runs/e1/teacher__s0/eval/{val,test,ood}`; `teacher_v1/train.parquet`; `reports/pilot.md`; cross-check ≥ 99% | Nov 15–17 |
| S3 | 1 person | trainer (§10) + adapter evaluation | `runs/e1/{gold,text}__s{0,1,2}` with `adapter/` and `eval/`; a resumed run equals an uninterrupted one on a tiny model | Nov 18 |
| S4 | 1 person | §9.4 corruption + E2 loop | `runs/e2/{dir,noise}-q*__s*`; §9.4 invariant tests pass | Nov 18–22 |
| S5 | 1 person | `reports/collect.py`, paired bootstrap (§12), E1/E2 figures | tables in `reports/`; paired-CI tests | Nov 22 |
| S6 | 2 persons | §9.3, §9.5–9.7 + E3 runs | `runs/e3/*`; H2 and H3 tables | Nov 23–30 |
| S7 | 1 person | E5 ood evaluations / E4 throughput and cost | E5 OOD tables by Nov 30 | Nov 23–30 |
| S8 | all | slides (Dec 8–9), report and code (Dec 10–18) | — | Dec 8–18 |

---

## §16 Appendix
- **Licences:** Guide §16 (also in README).
- **Risks and fallbacks (abstract):** Guide §16.
- **Pitfalls (re-read before each slice):**
  1. Content↔slot conversion only through `posbias.core`.
  2. Concatenate token IDs; never re-tokenize text that includes the prefix or verdict.
  3. Always pass an explicit system message.
  4. Selection seed ≠ training seed (§9.4).
  5. Bootstrap clusters are `prompt_id`, not `pair_id`.
  6. Ties count 0 in B_pos, fail in A, and are excluded from F_flip's set R.
  7. Never select T, filters or LR on test.
  8. Report numbers from VLLMJudge for every judge (§8.5).
  9. One vLLM engine per process; `max_lora_rank` ≥ LoRA r.
  10. Never compute full-sequence logits in training.
  11. NaN, not 0, for undefined metrics.
  12. Don't overwrite another person's run folder.