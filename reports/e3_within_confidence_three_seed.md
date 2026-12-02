# E3 新 confidence 对照：三个 seed 的完整结果

> 由 bucket 中已核验的运行产物（`gs://fme-team-bucket/runs/e3/strat-within-swapsize__s{0,1,2}/`）重新计算；没有重新训练或推理。

## 状态与方法

新条件 `strat-within-swapsize` 的 seed 0/1/2 均已完成 500 步训练及完整 val/test/OOD 评测。核验了 9 组评测的完成标记、配置/指标/原始预测 SHA256、adapter 身份及冻结数据哈希，并由保存的逐条预测重新计算指标。

新 confidence 为 `(max(p_XY) + max(p_YX)) / 2`，每次 max 覆盖 FIRST/SECOND/TIE，使用 T=1 restricted probabilities。从同一 8,000-pair 池（含 teacher ties）按 confidence 五分位 × 长度差三分位匹配 SwapFilter 的分层数量，保留 4,717 pairs、原 hard 标签和两个顺序。其他训练设置为 effective batch 32、micro batch 2、LR 1e-4、LoRA、500 步。

这是与原分层对照并列的补充对照，不改变 H2 confidence 定义。本报告使用已核验的原始评测产物。

## 三 seed 均值 ± seed SD

数值为比例；SD 为三个训练 seed 的样本标准差。A 越高越好；|B_pos|、F_flip 越低越好。Coverage 指两个顺序均输出有效非 tie 判断的 pair 比例。

### val

| 条件 | A | B_pos | F_flip | Coverage |
|---|---:|---:|---:|---:|
| strat-within-swapsize | 0.62709 ± 0.00573 | 0.24039 ± 0.01631 | 0.34815 ± 0.00439 | 0.97426 ± 0.00645 |
| swapfilter | 0.66313 ± 0.00414 | 0.05014 ± 0.03283 | 0.13811 ± 0.00675 | 1.00000 ± 0.00000 |
| rand-swapsize | 0.62745 ± 0.00372 | 0.21173 ± 0.02095 | 0.35573 ± 0.01196 | 0.96914 ± 0.00913 |
| strat-swapsize | 0.65549 ± 0.00373 | 0.06188 ± 0.04836 | 0.15448 ± 0.01556 | 0.97796 ± 0.01025 |

### test

| 条件 | A | B_pos | F_flip | Coverage |
|---|---:|---:|---:|---:|
| strat-within-swapsize | 0.60940 ± 0.00579 | 0.25605 ± 0.01788 | 0.36102 ± 0.00514 | 0.97645 ± 0.00355 |
| swapfilter | 0.64160 ± 0.00270 | 0.04552 ± 0.02990 | 0.14167 ± 0.00407 | 1.00000 ± 0.00000 |
| rand-swapsize | 0.60770 ± 0.00233 | 0.22994 ± 0.01837 | 0.36722 ± 0.01687 | 0.97272 ± 0.01067 |
| strat-swapsize | 0.63651 ± 0.00411 | 0.06203 ± 0.04291 | 0.16527 ± 0.01518 | 0.97783 ± 0.01306 |

### ood

| 条件 | A | B_pos | F_flip | Coverage |
|---|---:|---:|---:|---:|
| strat-within-swapsize | 0.74594 ± 0.00507 | 0.17656 ± 0.02602 | 0.26409 ± 0.01366 | 0.94872 ± 0.00997 |
| swapfilter | 0.78084 ± 0.00532 | 0.08352 ± 0.01816 | 0.15458 ± 0.00353 | 1.00000 ± 0.00000 |
| rand-swapsize | 0.74621 ± 0.00845 | 0.14066 ± 0.01786 | 0.24862 ± 0.01650 | 0.93810 ± 0.02371 |
| strat-swapsize | 0.77435 ± 0.00406 | 0.06245 ± 0.04130 | 0.15910 ± 0.01163 | 0.96190 ± 0.01365 |

## OOD 实际推理完成记录

这里评测的是用新 confidence 选样后训练出的学生模型，不是按 confidence 给 OOD 题目重新分组。三个 adapter 均已通过 vLLM 在 NVIDIA L4 上完成 MT-Bench 的 910 pairs × 两个顺序；每个 seed 为 1,820 次判断，无效输出率均为 0。

| Seed | Pairs | 判断数 | 推理时间（秒） | A | B_pos | F_flip | 无效输出率 | 完成哈希核验 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 910 | 1820 | 45.15 | 0.74188 | 0.20055 | 0.27958 | 0.00000 | True |
| 1 | 910 | 1820 | 45.24 | 0.74432 | 0.18022 | 0.25888 | 0.00000 | True |
| 2 | 910 | 1820 | 45.10 | 0.75162 | 0.14890 | 0.25380 | 0.00000 | True |

## SwapFilter − 新 confidence 对照：配对比较

2,000 次按 prompt 聚类的配对 bootstrap，随机种子 42。同一次抽样用于所有方法及训练 seed，再对三个固定 seed 的指标等权平均。区间反映测试 prompt 抽样误差，不涵盖重新训练的 seed 不确定性；未做多重比较校正。

| Split | ΔA½ [90% CI] | ΔB_pos [95% CI] | ΔF_flip [95% CI] | Coverage 差 | 判定 |
|---|---:|---:|---:|---:|---|
| val | +0.02812 [+0.02130, +0.03476] | -0.19025 [-0.20827, -0.17231] | -0.21003 [-0.22463, -0.19532] | +0.02574 | matched |
| test | +0.02522 [+0.02032, +0.02989] | -0.21053 [-0.22332, -0.19748] | -0.21935 [-0.22967, -0.20902] | +0.02355 | matched |
| ood | +0.02652 [+0.01400, +0.03977] | -0.09304 [-0.13895, -0.04532] | -0.10951 [-0.14348, -0.07569] | +0.05128 | matched |

判定使用 matched-agreement 规则（final_report/METRICS.md §8）：A½ 中 TIE 计 ½；90% 配对 ΔA½ 区间下界 > −0.02 且 SwapFilter 的 coverage 不低于参照组 0.03 以上为 matched，区间上界 < −0.02 为 inferior，其余为 inconclusive。参照组是新 confidence 对照，不是 Teacher。

## 主要观察

Test 三 seed 均值：新 confidence 对照 A=60.94%、B_pos=0.25605、F_flip=36.10%；SwapFilter 为 64.16%、0.04552、14.17%。相对新对照，SwapFilter 的 A 增加 3.22 个百分点、B_pos 降低 21.05 个百分点、F_flip 降低 21.93 个百分点；上述配对 95% 区间均不跨零。三个 seed 分别比较时，SwapFilter 都有更高 A、更低 B_pos 和 F_flip。

新 confidence 对照在 A 和 F_flip 上接近随机同规模对照，未复现旧分层对照的大幅改善。这与旧 confidence 包含顺序一致性信息的担忧一致，但不是对唯一因果机制的证明。

相对新 confidence 对照，SwapFilter 的 matched-agreement 判定：val matched；test matched；ood matched。

## 解释边界

新 confidence 只衡量单次预测确定程度，不保证完全控制真实难度。标签正确性、tie 比例和内容构成仍可能不同；不能将差异全部归因于顺序一致性本身。

## 文件与复现

- [逐 seed 指标 CSV](e3_within_confidence_three_seed_summary.csv)
- [均值、SD、配对区间及逐 seed 指标 JSON](e3_within_confidence_three_seed_summary.json)
- [VM 产物核验清单](e3_within_confidence_verification.json)
- [核验与分析代码](../experiments/xf-e3-within-results/)
- [选样诊断（seed 0–2）](e3_within_confidence_seed2.md)

逐条预测、训练数据和模型权重不提交 GitHub；运行产物在 `gs://fme-team-bucket/runs/e3/strat-within-swapsize__s{0,1,2}/`。复现（仓库根目录，仅 CPU）：

```bash
for s in 0 1 2; do gcloud storage rsync -r gs://fme-team-bucket/runs/e3/strat-within-swapsize__s$s runs/e3/strat-within-swapsize__s$s; done
PYTHONPATH=src uv run python experiments/xf-e3-within-results/collect_vm.py --dest runs/e3_within_verified_20261129/e3-within-results-20261129
PYTHONPATH=src uv run python experiments/xf-e3-within-results/analyze.py
```
