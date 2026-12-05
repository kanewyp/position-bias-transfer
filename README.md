# Position Bias Transfer in Distilled LLM Judges

COMS 4995 group project (Idea 20 + Idea 12 extension). Using one model family and human preference
data, we measure how distilling a frozen Qwen2.5-7B-Instruct judge into a Qwen2.5-1.5B-Instruct LoRA
student transmits, amplifies or attenuates **position bias**, and whether a bias-aware recipe
(swap-consistency filtering) places the student below its teacher on a capability-vs-bias frontier
at matched human agreement.

**Results:** [writeup/README.md](writeup/README.md) (answers, one file per experiment, limitations).

## Start here (10 minutes)
```bash
uv sync --extra dev --extra ml     # laptop (CPU torch is fine)
make demo                          # offline end-to-end run in seconds (toy data, fake judge)
make demo-real                     # 20 Arena pairs judged by Qwen2.5-0.5B (downloads ~1 GB)
make test
```
| Doc | What it is |
|---|---|
| [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) | project guide: what we build and why (read first) |
| [docs/BUILD_GUIDE.md](docs/BUILD_GUIDE.md) | technical implementation guide: exact rules (same section numbers) |
| [docs/decisions.md](docs/decisions.md) | frozen definitions, open choices, decision log |
| [docs/TEAM_SETUP.md](docs/TEAM_SETUP.md) | laptop + GCP + GPU VM setup |
| [docs/EXPERIMENT_QUICKSTART.md](docs/EXPERIMENT_QUICKSTART.md) | copyable commands for starting experiments with the shared code |
| [docs/PRIVACY_REVIEW.md](docs/PRIVACY_REVIEW.md) | privacy and artifact checklist before pushing or opening a PR |

The project abstract is the source of truth; the guides add only the refinements the course staff
asked for, plus clearly labelled implementation choices.

## Layout
```
src/posbias/        shared, tested code - small on purpose
  core.py           orders, slots, content<->slot mapping, judge prompt, verdict tokens
  data.py           Arena loading, IDs, prompt-grouped split, both-order expansion, toy pairs
  judge.py          HFJudge (verdict log-probs after the "[[" prefix) + FakeJudge
  metrics.py        B_pos, F_flip, A, A/B/Tie rates, validity, diagnostics + prompt-clustered bootstrap
scripts/
  reference_e2e.py  THE template: data -> presentations -> judge -> metrics -> runs/<dir>/
  gcp/              VM, bucket, idle-shutdown, VM bootstrap
experiments/        your sandbox: experiments/<initials>-<topic>/ (no review, no lint)
runs/               outputs (git-ignored, synced to the bucket)
reports/            final figures/tables for the paper (committed, small files only)
tests/              tests for src/ only
```

## Team contract (read once, follow always)
1. **Everything goes through `core.py`.** Content<->slot conversion, the prompt and verdict
   letters are defined once. Re-implementing them inline is the #1 way to get silent wrong results.
2. **Both orders, always.** Every pair is judged and trained as XY and YX.
3. **Explore freely, promote deliberately.** Work in `experiments/<initials>-<topic>/` (scripts or
   notebooks, anything goes). When a second person or a second experiment needs your code,
   move it into `src/posbias/` *with a test* in the same PR.
4. **One run = one folder.** `runs/<experiment>/<condition>__s<seed>/`. Every evaluation writes
   `eval/<split>/` inside it with `config.json`, `presentations.parquet`, `metrics.json` (exactly what
   `scripts/reference_e2e.py` writes); training runs also keep `adapter/`, `train_table.parquet`,
   `train_log.jsonl`. Never overwrite someone else's run; push with `make push-runs`.
5. **Numbers in the paper come from saved runs**, recomputed with `posbias.metrics`, never from a
   notebook cell's memory.
6. **Small PRs into `main`, merged the same day.** One reviewer for changes to `src/`;
   `experiments/` needs no review. CI must be green.
7. **Decisions are one line in `docs/decisions.md`** (date, what, why). Definitions in its
   "Frozen" section change only with team agreement. If anything disagrees with the abstract,
   the abstract wins.

## Naming
- Branches `<initials>/<topic>` (e.g. `yw/e2-corruption`). Experiment folders `<initials>-<topic>`.
- Experiments `e1`..`e5`. Conditions: `base`, `teacher`, `gold`, `text`, `soft-t1|t2|t4`,
  `dir-q12.5|q25|q37.5|q50|q75|q100`, `noise-q25|q50|q75|q100`, `swapfilter`, `rand-swapsize`,
  `strat-swapsize`, `strat-within-swapsize`, `swapavg-soft`, `swapavg-hard`.
  Seeds `s0`, `s1`, `s2` (E1 Gold and E2 up to `s5`). Splits `train`, `val`, `test`, `ood`.
- Columns: `pair_id`, `prompt_id`, `order` (XY/YX), `human_label` (X/Y/TIE),
  `greedy_slot`/`constrained_slot` (FIRST/SECOND/TIE/INVALID), `lp_a`/`lp_b`/`lp_c`.

## Licences
| Asset | Link | Licence |
|---|---|---|
| Qwen2.5-7B-Instruct (teacher) | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache-2.0 |
| Qwen2.5-1.5B-Instruct (student) | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct | Apache-2.0 |
| Qwen2.5-0.5B-Instruct (demos/tests only) | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct | Apache-2.0 |
| Chatbot Arena Human Preference 55k | https://huggingface.co/datasets/lmsys/lmsys-arena-human-preference-55k | Apache-2.0 |
| MT-Bench Human Judgments | https://huggingface.co/datasets/lmsys/mt_bench_human_judgments | CC BY 4.0 |
| vLLM / PEFT / Transformers | github.com/vllm-project/vllm, github.com/huggingface/peft, github.com/huggingface/transformers | Apache-2.0 |
