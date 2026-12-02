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
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# E3 补充实验：新 confidence 对照（seed 2）", "",
        "> 探索性结果；实验记录日期 2026-11-25，报告整理日期 2026-11-29。", "",
        "> 后续更新：[三个 seed 的已核验完整结果](e3_within_confidence_three_seed.md)。本文件保留原 seed 2 日志快照及当时的验证限制。", "",
        "## 状态与来源", "",
        "新条件为 `strat-within-swapsize`，实现位于 `xf/e3-within-confidence` 分支，代码提交 `5e19db6`。",
        "VM pipeline 日志报告 seed 0/1/2 的训练及 val/test/OOD 评测均已完成；当前归档仅包含 seed 2 的评测汇总，不能据此报告三 seed 均值或 SD。", "",
        "本报告从之前结果页面保存的聚合快照整理：新条件指标和抽样诊断来自用户提供的 VM prepare 输出及完成日志；旧对照来自 2026-11-23 汇总快照。",
        "尚未独立核验新实验原始 metrics 文件哈希、逐条预测或 adapter，也未计算方法差异的 paired CI。聚合 JSON 是日志转录快照，不是重新评测的产物。", "",
        "## 实验设计", "",
        "旧 confidence 先将两种顺序的概率映射回内容空间并平均，再取最大值；新定义为 `C_within = (max(p_XY) + max(p_YX)) / 2`，每个 max 覆盖 FIRST、SECOND、TIE，使用 T=1 restricted probabilities。两次自信但相互冲突的判断也可以得高分。", "",
        "从同一 8,000-pair Text 池（含 teacher ties）出发，按 confidence 五分位 × 回答字符长度差三分位分层，每层随机抽取与 SwapFilter 相同数量的 pair。新对照和 SwapFilter 都保留 4,717 pairs；允许重合，不要求顺序一致，保留两个顺序、原始 hard teacher 标签及相同训练预算。",
        "此条件是在查看原 E3 结果后增加的敏感性实验，不替换原 `strat-swapsize`，也不改变冻结的 H2 confidence 定义。", "",
        "## 抽样诊断", "",
        "以下三 seed 数字是抽样和训练标签诊断，不是三个学生的评测结果。", "",
        "| Seed | Pairs | 与 SwapFilter 重合数 | Jaccard | C_within 均值 | 长度差均值（字符） | 标签 A | 标签 B_pos |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["selection_diagnostics"]:
        s = r["selection_diagnostics"]["selected"]
        lines.append(f'| {r["seed"]} | {int(r["n_pairs"])} | {int(r["overlap_with_swapfilter"])} | {r["jaccard_with_swapfilter"]:.4f} | {s["confidence_mean"]:.5f} | {s["len_diff_mean"]:.2f} | {r["label_A"]:.4f} | {r["label_B_pos"]:.4f} |')
    lines += ["", "SwapFilter 的 C_within 均值为 0.94814，长度差均值为 645.48 字符。", "",
              "## 学生评测：各方法均为 seed 2", "",
              "Greedy 主指标；A 越高越好，|B_pos| 和 F_flip 越低越好。Coverage 为两个顺序均给出有效、非 tie 判断的 pair 比例。A 在 OOD 上仅针对人类非平局 pair 计算。数值均为比例。"]
    order = ["text", "rand-swapsize", "strat-swapsize", "strat-within-swapsize", "swapfilter"]
    for split in ["val", "test", "ood"]:
        lines += ["", f"### {split}", "",
                  "| 条件 | Pairs | A | B_pos | F_flip | Tie rate | Invalid rate | Coverage |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name in order:
            r = next(r for r in rows if r["condition"] == name and r["split"] == split)
            values = " | ".join(f'{r[k]:.6f}' for k in ["A", "B_pos", "F_flip", "tie_rate", "invalid_rate", "decisive_pair_coverage"])
            lines.append(f'| {name} | {int(r["n_pairs"])} | {values} |')
    lines += ["", "## 初步解读与边界", "",
              "Test seed 2：新 confidence 对照的 A 为 60.86%、F_flip 为 36.64%，接近随机同规模对照（61.02%、35.71%）；SwapFilter 为 64.25%、14.01%。新对照的 B_pos 为 0.2484，SwapFilter 为 0.0239。", "",
              "仅匹配单次预测确定程度和长度差，没有在这个 seed 上复现旧分层对照的改善。该观察提示重新审视旧 confidence 中包含的顺序一致性信息。单 seed 比较不能证明统计显著、跨 seed 稳定，或 H3 已获支持。", "",
              "新 confidence 是确定程度代理，不能视为真实难度已被完全控制。各组的标签正确性、tie 比例及内容构成仍有差异，不能认定顺序一致性是唯一原因。", "",
              "## 归档与复现", "",
              "- [聚合快照与来源说明](e3_within_confidence_seed2_summary.json)",
              "- [seed 2 指标 CSV](e3_within_confidence_seed2.csv)",
              "- [报告生成脚本](e3_within_confidence_seed2.py)",
              "- [实验运行说明](../experiments/xf-e3-pipeline/RUN_E3.md)", "",
              "在仓库根目录运行 `python reports/e3_within_confidence_seed2.py` 可从聚合快照重新生成本报告和 CSV。这只复现报告呈现，不重新运行训练或评测。", ""]
    (root / "e3_within_confidence_seed2.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
