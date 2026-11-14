# Instructions for coding agents

- Source of truth: the project abstract (summarized in docs/PROJECT_GUIDE.md §1), refined only by the
  course staff's comments. Exact rules are in docs/BUILD_GUIDE.md (technical implementation
  guide); rationale in docs/PROJECT_GUIDE.md under the same section number. If anything disagrees
  with the abstract, the abstract wins - log the conflict in docs/decisions.md.
- Build one vertical slice at a time (BUILD_GUIDE.md §15); every slice ends with run folders in
  the contract of §4.3. Grow code from `scripts/reference_e2e.py`; do NOT create modules, classes or
  config layers ahead of a concrete experiment that needs them.
- Always use `posbias.core` for content<->slot conversion, prompts and verdict tokens, and
  `posbias.metrics` for every metric.
- Every function added to `src/posbias/` gets a test in `tests/`. Keep `make test` under a minute.
- New experiment code starts in `experiments/<initials>-<topic>/`; move it to `src/` only when reused.
- Never commit data, adapters, model weights or `.env`. Do not launch long GPU jobs unless asked.
