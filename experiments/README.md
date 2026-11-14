# experiments/ - the sandbox

One folder per person-topic: `experiments/<initials>-<topic>/` (e.g. `kw-e2-corruption/`).
Scripts, notebooks, scratch - anything goes; no review, no lint, no tests required.

Start by copying `scripts/reference_e2e.py` and changing one step. Write outputs to
`runs/<experiment>/<condition>__s<seed>/eval/<split>/` with the same three files, so anyone can
recompute metrics (contract: README rule 4, AGENT_BUILD_SPEC.md §4.3).

**Promote** a function into `src/posbias/` (with a test, in a reviewed PR) when a second experiment
or a second person needs it. Do not import one experiment folder from another.
