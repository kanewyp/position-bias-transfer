"""Render the supplementary report from the saved aggregate VM-log snapshot."""
import csv
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    data = json.loads((root / "e3_within_confidence_seed2_summary.json").read_text())
    rows = data["new_runs"] + data["baseline_runs"]
    assert len(rows) == 15
    assert all(r["seed"] == 2 for r in rows)
    assert len({(r["condition"], r["split"]) for r in rows}) == 15
    fields = ["condition", "seed", "split", "n_pairs", "A", "B_pos", "F_flip",
              "tie_rate", "invalid_rate", "decisive_pair_coverage"]
    with (root / "e3_within_confidence_seed2.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# E3 supplementary experiment: within-order confidence control (seed 2)", "",
        "> Exploratory result; experiment logged 2026-11-25, report compiled 2026-11-29.", "",
        "> Superseded by the [verified full three-seed results](e3_within_confidence_three_seed.md). This file keeps the original seed-2 log snapshot and the verification limits that applied at the time.", "",
        "## Status and sources", "",
        "The new condition is `strat-within-swapsize`, implemented in commit `5e19db6`.",
        "The VM pipeline logs report that training and val/test/OOD evaluation finished for seeds 0/1/2; this archive holds only the seed-2 evaluation summary, so it cannot support three-seed means or SDs.", "",
        "This report is compiled from a saved aggregate snapshot: metrics and selection diagnostics for the new condition come from the VM prepare output and completion logs; the original controls come from the 2026-11-23 summary snapshot.",
        "At the time, the raw metrics-file hashes, per-presentation predictions and adapters of the new runs had not been independently verified, and no paired CIs for method differences had been computed. The aggregate JSON is a transcription of logs, not the output of a re-evaluation.", "",
        "## Design", "",
        "The original confidence maps both orders' probabilities back to content space, averages them, then takes the maximum. The new definition is `C_within = (max(p_XY) + max(p_YX)) / 2`, each max over FIRST, SECOND and TIE, using T=1 restricted probabilities. Two confident but conflicting judgments can also score high.", "",
        "Starting from the same 8,000-pair Text pool (including teacher ties), pairs are stratified by confidence quintile × response character-length-gap tercile, and each stratum is sampled at random to SwapFilter's count. Both the new control and SwapFilter keep 4,717 pairs; overlap is allowed, order consistency is not required, and both orders, the original hard teacher labels and the same training budget are kept.",
        "This condition is a sensitivity experiment added after seeing the original E3 results; it does not replace the original `strat-swapsize` or change the frozen H2 confidence definition.", "",
        "## Selection diagnostics", "",
        "The three-seed numbers below are selection and training-label diagnostics, not evaluations of three students.", "",
        "| Seed | Pairs | Overlap with SwapFilter | Jaccard | Mean C_within | Mean length gap (chars) | Label A | Label B_pos |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["selection_diagnostics"]:
        s = r["selection_diagnostics"]["selected"]
        lines.append(f'| {r["seed"]} | {int(r["n_pairs"])} | {int(r["overlap_with_swapfilter"])} | {r["jaccard_with_swapfilter"]:.4f} | {s["confidence_mean"]:.5f} | {s["len_diff_mean"]:.2f} | {r["label_A"]:.4f} | {r["label_B_pos"]:.4f} |')
    lines += ["", "SwapFilter's mean C_within is 0.94814 and its mean length gap is 645.48 characters.", "",
              "## Student evaluation: seed 2 for every method", "",
              "Greedy primary metrics; higher A is better, lower |B_pos| and F_flip are better. Coverage is the share of pairs with a valid, non-tie verdict in both orders. On OOD, A is computed on human-decisive pairs only. All values are proportions."]
    order = ["text", "rand-swapsize", "strat-swapsize", "strat-within-swapsize", "swapfilter"]
    for split in ["val", "test", "ood"]:
        lines += ["", f"### {split}", "",
                  "| Condition | Pairs | A | B_pos | F_flip | Tie rate | Invalid rate | Coverage |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in order:
            r = next(r for r in rows if r["condition"] == name and r["split"] == split)
            values = " | ".join(f'{r[k]:.6f}' for k in ["A", "B_pos", "F_flip", "tie_rate", "invalid_rate", "decisive_pair_coverage"])
            lines.append(f'| {name} | {int(r["n_pairs"])} | {values} |')
    lines += ["", "## Preliminary interpretation and limits", "",
              "Test, seed 2: the within-order control has A 60.86% and F_flip 36.64%, close to the random same-size control (61.02%, 35.71%); SwapFilter has 64.25% and 14.01%. The within-order control's B_pos is 0.2484, SwapFilter's 0.0239.", "",
              "Matching only single-prediction certainty and length gap does not reproduce the original stratified control's improvement on this seed. This suggests re-examining the order-consistency information contained in the original confidence. A single-seed comparison cannot establish statistical significance, cross-seed stability, or support for H3.", "",
              "The new confidence is a proxy for certainty and does not mean true difficulty is fully controlled. Label correctness, tie share and content composition still differ between groups, so order consistency cannot be established as the only cause.", "",
              "## Archive and reproduction", "",
              "- [Aggregate snapshot and provenance](e3_within_confidence_seed2_summary.json)",
              "- [Seed-2 metrics (CSV)](e3_within_confidence_seed2.csv)",
              "- [Report generator](e3_within_confidence_seed2.py)",
              "- [Run instructions](../experiments/e3_train_eval/RUN_E3.md)", "",
              "Run `python reports/e3_within_confidence_seed2.py` from the repository root to regenerate this report and the CSV from the aggregate snapshot. This reproduces only the presentation, not training or evaluation.", ""]
    (root / "e3_within_confidence_seed2.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
