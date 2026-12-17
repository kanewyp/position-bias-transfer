# E3 evaluation inventory

Source: gs://fme-team-bucket.

**54 of 54** E3 evaluation units are complete and valid.

| Status | Units |
| --- | ---: |
| complete | 54 |
| incomplete | 0 |
| missing_files | 0 |
| missing | 0 |
| invalid | 0 |
| inaccessible | 0 |

## Completeness by condition and split

| Condition | Val | Test | OOD |
| --- | ---: | ---: | ---: |
| soft-t1 | 3/3 | 3/3 | 3/3 |
| soft-t2 | 3/3 | 3/3 | 3/3 |
| soft-t4 | 3/3 | 3/3 | 3/3 |
| swapfilter | 3/3 | 3/3 | 3/3 |
| rand-swapsize | 3/3 | 3/3 | 3/3 |
| strat-swapsize | 3/3 | 3/3 | 3/3 |

## Missing, invalid, or inaccessible artifacts

All required E3 artifacts passed checks.

## Pair alignment and evaluation settings

- val uses reference soft-t1__s0. 18 aligned, 0 mismatched, 0 unchecked.
- test uses reference soft-t1__s0. 18 aligned, 0 mismatched, 0 unchecked.
- ood uses reference soft-t1__s0. 18 aligned, 0 mismatched, 0 unchecked.
- E3 settings comparison marked 54 units same.

## E1 Teacher and Text baselines

Teacher s0 is one reference run. E1 uses config, metrics and predictions. Its evaluator predates the E3 completion marker. Baseline alignment compares pair IDs, both orders, prompt IDs and human labels.

| Run | Val | Test | OOD |
| --- | --- | --- | --- |
| teacher s0 | complete / aligned | complete / aligned | complete / aligned |
| text s0 | complete / aligned | complete / aligned | complete / aligned |
| text s1 | complete / aligned | complete / aligned | complete / aligned |
| text s2 | complete / aligned | complete / aligned | complete / aligned |

Legacy metadata leaves these settings unverified: backend, limit_pairs, max_model_len, n_boot, pairs_sha256.

## Protocol notes and Step 2 readiness

- The E1 report and collector summarize test. BUILD_GUIDE and the E1 evaluators specify val, test and OOD artifacts, so all three splits are inventoried independently.
- The formal evaluator saves 1,000-replicate single-run intervals. BUILD_GUIDE §12 specifies 2,000 replicates for final paired inference. This inventory retains only the saved intervals and seed-level points.
- The reports README describes final paper artifacts. This inventory stays in the experiment directory as requested.
- No completeness or pair-alignment blocker was observed. Legacy baseline provenance remains limited to recorded settings.
