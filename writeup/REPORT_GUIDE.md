# 最终报告写作指南（Final report, due Fri Dec 18, 11:59 PM ET）

> **用途：** 按课程规定的 12 节结构，逐节说明写什么、写多长、引用哪份材料、对应评分标准的哪一项。
> 正文用英文写（NeurIPS LaTeX 模板，6–8 页，不含参考文献和附录）；本指南用中文。
> **材料引用写法：** `E3 §4` = `writeup/E3.md` 第 4 节；`METRICS §8` = `writeup/METRICS.md` 第 8 节；
> `README` = `writeup/README.md`。`E3 §5.3` 表示 E3 第 5 节编号列表里的第 3 点。

## 0. 先读这一节：报告要解决的三件事

1. **一个能被记住的结论。** 课程要求报告“直接回答研究问题”。全文围绕这一句展开：
   > Distilling a position-biased 7B judge into a 1.5B student transmits the bias in full; the bias
   > is caused by the teacher's labels, and removing the position signal from those labels (by filtering
   > or by averaging over both orders) yields a student that matches the single-pass teacher's agreement
   > while being far less position-biased and 3.5× faster to run. We detect no benefit from soft labels alone.
2. **对照摘要阅读。** 课程写明 “The final report is read against the agreed plan”。摘要承诺的
   每一项（E1–E5、H1–H3、frontier）都要有明确的答案，见本指南 §A 的对照表。
3. **评估方法是重头戏。** 评分里 “Evaluation methodology: justification and limits” 占 20%，
   展示环节占 25%。我们的项目本身就是在审计一个评估工具（LLM 裁判），这是最大的加分点：
   把 METRICS 里“指标如何互相兜底”的逻辑讲清楚。

## A. 与摘要计划的对应（写 Introduction 和 Results 时逐条核对）

| 摘要中的承诺 | 结论 | 证据位置 |
|---|---|---|
| E1：偏差被传递、放大还是削弱 | 完全传递；分布内放大（中等证据） | E1 §4, §6, §7 |
| H1：标签偏差越大，学生偏差单调越大 | 支持 | E2 §4, §5, §7 |
| H2：text 与 logit 蒸馏不同，低置信时尤甚 | 不支持（未检测到差异；3 个 seed 不能排除中等效应） | E3 §4 (H2), §5.2 |
| H3：swap-consistency 过滤在匹配一致率下降低顺序不一致 | 支持（test、val、OOD 都匹配） | E3 §4 (H3), §6 |
| SwapAvg（后加，规则在训练前写入 decisions.md） | 软、硬两种格式都满足规则（test、val、OOD） | E3 §4 (SwapAvg), §5.6 |
| Frontier：学生在匹配一致率下低于（单次判断的）老师 | 分布内支持；OOD 证据不足 | E3 §4 (frontier), §6；METRICS §8 |
| E4：吞吐与成本 | 快 3.5×，便宜 71% | E4 §4, §5 |
| E5：MT-Bench 复现 | 因果与方案层结论复现；依赖小差距的结论不复现 | E5 §4, §5 |
| 摘要中的 “clean negative result” 选项 | H2 就是干净的负结果，正面写出来 | E3 §5.2 |

超出原计划的加强项要作为贡献写出：Gold 和 E2 各 6 个 seed、within-order 置信度对照、对数几率分解
（E2 §3）、v2 匹配规则下的三档判定（METRICS §8）、SwapAvg 的“格式 × 平均”设计（E3 §3）、E2 的 12.5% 与
37.5% 剂量及事先记录的预测（E2 §4）。

## B. 页面预算（目标 7.5 页正文）

| 节 | 页数 | 评分标准 |
|---|---:|---|
| 1 Abstract | 0.25 | — |
| 2 Introduction | 0.75 | Motivation & impact 10% |
| 3 Related work | 0.5 | Motivation & impact 10% |
| 4 Method | 1.0 | Technical depth 25% |
| 5 Experimental setup | 0.75 | Technical depth 25% |
| 6 Results | 2.25 | Results & ablations 20% |
| 7 Evaluation methodology | 0.75 | Evaluation methodology 20% |
| 8 Compute and cost | 0.5 | Compute & cost 15% |
| 9 Discussion and limitations | 0.5 | Evaluation methodology 20% |
| 10 Conclusion and future work | 0.25 | — |
| 11–12 Contribution / AI-use | 0.25 | 必需 |

正文只放能“判断工作好坏”的内容（课程原话）；逐 seed 表、稳健性细节、完整 OOD 表放附录。

---

## 逐节规划

### 1. Abstract（≤ 250 词）
- **结构：** 问题（1 句）→ 方法（2 句）→ 4 个数字结论 → 意义（1 句）。
- **必须出现的数字：**
  - T = +0.074 [+0.060, +0.088]（E1 §4）；
  - E2 低剂量时贪心 B_pos 约为标签偏差的 2 倍（E2 §5.2，不要写成“学了两倍”）；
  - SwapFilter 与老师一致率匹配、|B_pos| 低 0.18（E3 §4 frontier 表）；
  - 3.5× 吞吐、71% 成本下降（E4 §5）。
- **素材：** README “Answers to the research questions” 表。

### 2. Introduction
- **段 1 问题与动机：** LLM 裁判被用于发布门禁、排行榜和奖励建模；它们有位置偏差；人们把大裁判蒸馏成
  小裁判以降低成本，但没人系统研究蒸馏如何改变位置偏差（PROJECT_GUIDE §1 “Why it matters”）。
- **段 2 我们做了什么：** 一个模型族、人类偏好数据、四组实验（E1 分解、E2 剂量-反应、E3 配方、E4 成本、
  E5 OOD）。配一张方法图（见 §D Figure 1）。
- **段 3 贡献列表（4–5 条，每条一句、可验证）：**
  1. 偏差分解：学生继承老师 133% 的标签诱导偏差（E1 §5）。
  2. 因果剂量-反应 + 对数几率分解：方向性标签偏差足以导致学生偏差；低剂量时贪心 B_pos 约为标签的 2 倍，主要来自不确定题上的 argmax（E2 §5.2）；贪心饱和掩盖了位置偏移持续增长
     而内容判断基本保留（E2 §5）。
  3. 配方比较：单独换成 soft 标签未检测到好处；去掉位置信号（SwapFilter 过滤或 SwapAvg 平均）在匹配一致率下
     去除大部分偏差，软硬标签都成立，数据量解释不了，难度也不是主因（E3 §5）。
  4. 一个能处理裁判弃权（TIE）的匹配一致率准则和互补指标体系（METRICS §7–§8）。
  5. 成本：蒸馏裁判 3.5× 更快，去偏配方推理零额外成本（E4 §5）。
- **real-world impact：** 谁会用：做模型评测和自动评审的团队；结论可直接操作——“蒸馏前先按顺序一致性过滤
  老师标签”。

### 3. Related work（3–5 篇，与我们的差异写清楚）
摘要里已有的四项（PROJECT_GUIDE §1），引用信息请核对原文：
- **Zheng et al. (2023)，MT-Bench / Chatbot Arena：** GPT-4 裁判在交换顺序后约 26% 改判。我们沿用其数据，
  并把位置偏差作为蒸馏的传递对象来研究。
- **Shi et al.：** 位置偏差在强裁判中系统存在。我们研究它如何经蒸馏进入小模型。
- **JudgeLM：** 用交换增强蒸馏 GPT-4 判决，只在一个工作点。我们增加剂量-反应、规模匹配对照、text vs logit 对比。
- **JudgeBiasBench：** 显示偏差感知训练有效。我们测试更简单的训练侧方案：swap-consistency 过滤。
- 可选补充（需自行核实引用）：知识蒸馏的原始工作（Hinton et al., 2015），用于说明 soft-target 蒸馏。

### 4. Method（约 1 页；“technical depth” 25% 的主要得分点）
- **4.1 判决协议：** 每个 pair 正反两种顺序；强制前缀 `[[` 后取 A/B/C 的 token 概率，贪心判决（E1 §3；
  `src/posbias/core.py`）。一句话说明为什么两种顺序是必须的（METRICS §0 “key idea”）。
- **4.2 老师与学生：** Qwen2.5-7B-Instruct（vLLM，冻结）→ Qwen2.5-1.5B-Instruct + LoRA（r = 16，7 个投影层）。
- **4.3 训练目标：**
  - Text：老师判决的 one-hot；
  - SwapAvg：老师两种顺序的 T = 1 概率按回答平均后作为标签（soft 或 one-hot，E3 §3）；
  - Soft(T)：A/B/C 概率在温度 T 下的分布，损失 T²·KL，只在判决位置（docs/decisions.md “Text vs logit”）。
- **4.4 偏差注入（E2）：** 定向 vs 等量噪声的构造表，直接用 E2 §3 的表。
- **4.5 训练配方（E3）：** E3 §3 的配方表；SwapFilter 的定义；两个难度对照的区别（E3 §3 “Why two difficulty controls”）。
- **4.6 实现说明（一段）：** 共享的 `posbias` 库（core/metrics/train）带测试、一个 run 一个目录、所有数字由保存的
  判决重新计算（根目录 README “Team contract”）。这直接回应 “implementation quality”。

### 5. Experimental setup（约 0.75 页）
- **数据与切分：** Arena 55k → 去重、单轮、决定性人类投票 → 按 prompt 切分；MT-Bench turn 1 作 OOD；排除 41 个与
  MT-Bench 重叠的 Arena prompt（`reports/data_funnel.md`）。给一张小表：val 3,251 / test 6,781 / OOD 910 pairs。
- **基线：** Base、Gold、Teacher、noise、规模匹配随机子集、难度匹配子集（README “Conventions”）。
- **超参数：** 8,000 训练 pair、500 步、有效批量 32、lr 1e-4、LoRA r = 16（E1 §3；decisions “Implementation parameters”）。
- **seed：** Gold 6、Text 3、E2 每格 6、E3 每配方 3；Teacher、Base 为确定性单次运行。
- **硬件：** 单张 NVIDIA L4（g2-standard-4）；vLLM 0.34.0。
- **统计：** prompt 聚类配对 bootstrap，2,000 次；区间只覆盖样本噪声，seed 方差另报（METRICS §1 “Statistics”）。

### 6. Results（约 2.25 页；每个小节先给答案，再给证据）
- **6.1 E1 — 偏差被完整传递。**
  - 表 1 = E1 §4 主表（B_pos、F_flip、A、A½、coverage）。
  - T 及其稳健性：一句正文 + 引用附录（E1 §6 表）。
  - 措辞直接用 E1 §7 的 “Recommended wording”，并遵守 “Do not claim” 列表。
- **6.2 E2 — 标签偏差是原因（H1）。**
  - 图 3（三联图）：(a) 贪心 B_pos vs q，含 y = 1 天花板和 y = label-B_pos 参考线；(b) 位置偏移（logits）；
    (c) 内容 AUC。数据：`reports/e2.md`。
  - 12.5% 和 37.5% 只有 dir，没有 noise；图中可同时画 Gold 预测曲线，并写明 37.5% 的 B_pos 被低估（E2 §4）。
  - 正文按 E2 §5 的三个阶段写：阶段 1 第 1–3 点（方向而非错误；快速上升到饱和；一致率代价），阶段 2 第 5–6 点
    （饱和是指标的天花板而非模型的，这是最值得写的洞见），阶段 3 第 8–9 点（位置 log-odds 近似线性，贪心 B_pos 先加速再饱和）。
- **6.3 E3 — 哪种配方有效（H2、H3、frontier）。**
  - 表 2 = E3 §4 配方表（含 label B_pos 列，体现“学生偏差跟随标签偏差”）。
  - H3 结论用 E3 §4 的 H3 表，正文只写 vs Text、Random、Within-order 三行。
  - 图 4 = 匹配一致率森林图（`experiments/js-e3-analysis/step5_outputs/fig4_matched_agreement.png`），
    或 frontier 散点图（fig3）。二选一放正文，另一张放附录。
  - SwapAvg：放 E3 §4 的 2 × 2 表和两行主对比；写明规则在训练前记录，不要给 SwapAvg 和 SwapFilter 排名。
  - H2 零结果用一句话加区间（E3 §4 H2），不要淡化，也不要写成 “tight null”（E3 §5.2）。
- **6.4 E5 — 分布外复现。**
  - 把 E5 §4 评分表压缩成 6–8 行放正文；完整版放附录。
- **跨实验统一图（强烈推荐）：** 训练标签 B_pos vs 学生 B_pos 散点，E2 的定向点 + E3 的配方点（数据：E2 §4、
  E3 §4 的 label B_pos 列）。它把 E2 的因果结论和 E3 的配方结论串成一条线。

### 7. Evaluation methodology（约 0.75 页；评分 20%，展示 25%）
课程要求回答三件事：为什么选这些指标、它们漏掉什么、方差。
- **为什么：** B_pos 用双顺序精确抵消内容偏好（METRICS §2）；F_flip 是它的无符号伙伴（§3）；
  A 的无技能基线是 0.5（§4）；T 用 Gold 扣除训练本身的偏差（§6）。
- **漏掉什么、如何兜底：** 直接用 METRICS §7 的两张表（“作弊方式 → 谁能抓住”和 6 个参考裁判），这是全文
  最有说服力的方法论内容。
- **匹配一致率：** METRICS §8 的规则和三档判定，以及“三种中和平局的方法结论一致”这一检查。
- **方差：** 每个结论同时报 bootstrap 区间和 seed SD；E1 的 seed-aware 区间是示范（E1 §6）。
- **裁判偏差与污染（课程点名要求）：**
  - 我们研究的正是裁判偏差本身；另外报告精确平局伪影（bf16 下 A/B 概率相等时贪心选 FIRST），
    其方向使 T 偏保守（E1 §6）。
  - 污染：排除了 41 个与 MT-Bench 重叠的 Arena prompt。Qwen2.5 的预训练是否见过 Arena / MT-Bench 无法排除，
    这主要影响绝对一致率；同一学生底座之间的配对比较受影响较小。
- **人类标签作为参考是有噪声的**（A 的上限低于 1）。

### 8. Compute and cost analysis（约 0.5 页；评分 15%）
课程要求逐项列出：训练时间、推理时间（延迟与吞吐）、显存、总花费、部署成本及假设。

| 项目 | 数值 | 来源 |
|---|---|---|
| 单次训练（500 步） | 1.7–1.9 GPU 小时 | E4 §4；各 run 的 `train_config.json` |
| 全部训练（96 个 run） | 174.7 GPU 小时（E1 16.7 / E2 109.9 / E3 48.1；其中最后 18 个 run 33.3） | 各 run 的 `train_config.json` 汇总 |
| 全部评测（234 个评测单元） | 24.8 GPU 小时 | 各评测 `config.json` |
| 老师打标签（估计） | ≈ 1.3 GPU 小时 | E4 §4 |
| 训练峰值显存 | 4.45 GB（L4 共 24 GB） | `train_log.jsonl` 的 `peak_mem_gb` |
| 推理吞吐 | 老师 5.1 / 学生 17.9 判决每秒 | E4 §4 |
| 部署成本 | 每 1,000 次判决：老师 $0.038，学生 $0.011 | E4 §4 |
| 回本点 | 约 33–41k 个 pair | E4 §4 |
| **总花费** | **需填写：各成员 GCP 账单合计** | GCP billing |

- **换算（可选）：** 平均输入 706 tokens/判决，学生约 $0.016、老师约 $0.055 每百万输入 token（由 E4 数字推算，
  写明假设）。
- **需要说明的假设：** $0.71/h 为 L4 按需价；批量离线判决；E4 §8 的局限。
- **延迟：** E4 只测了批量吞吐，没有单请求延迟。要么补测（见 §E），要么在正文明确说明这一点。
- **推理显存：** vLLM 预留 0.9 × 24 GB 作为权重 + KV 缓存池；如需精确峰值，补测。

### 9. Discussion and limitations（约 0.5 页）
- **结果说明了什么、没说明什么：** 用 E5 §7 的“分布外稳健 / 仅分布内”两栏作骨架。
- **威胁效度（按重要性排序）：**
  1. 单一设置：一个老师、一个学生族、一个 prompt、8,000 个训练 pair（README “Cross-cutting limitations”）。
  2. seed 数：E3 每配方 3 个，老师单次运行（E3 §8）。
  3. 标签质量与偏差同时变化：SwapFilter 和 SwapAvg 的标签也更准确（E3 §8）。
  4. E2 接近最坏情况（内容无关的捷径），但不是证明过的上界（E2 §8）。
  5. OOD 只有 80 个 prompt 聚类（E5 §8）。
  6. 区间未做多重比较校正。
- **失败案例：** soft 标签无效；放大效应在 OOD 消失；原难度对照被混杂（E3 §3）。

### 10. Conclusion and future work（约 0.25 页）
- 结论 3 句：对应摘要的研究问题。
- 未来工作取自 README “Future work”：新剂量的 noise 对照、更多 E3 seed、只取双顺序都明确的 within-order 对照、老师的强制选择评估、
  合并 LoRA 部署、针对难度的标签污染。另加：其他偏差（冗长偏好、自我偏好）和更多模型族。

### 11. Contribution statement（每人 1–2 句）
按分支前缀整理初稿，请各自核对后改写：
- `kw/*`：E1、E2 追加 seed、对数几率分解、最终汇总与写作材料；
- `nw/*`：E2 标签污染规则、共享训练器、E2 实验；
- `kc/*`：E3 训练表构建（SwapFilter 与对照子集）；
- `xf/*`：E3 训练与评测流水线、within-order 对照、E4 效率基准；
- `js/*`：E3 统计分析流水线与图表、E1 补充统计。

### 12. AI-use disclosure
写明使用了哪些 AI 工具、用于什么（例如代码审阅、分析脚本、文档起草），并声明每位成员都能解释任何代码和分析
（课程政策原话）。

---

## C. 附录（不限页数）
- E1 逐 seed 表、T 的全部稳健性检查（E1 §4, §6；`reports/e1.md`）；
- E2 逐 seed E_pos 与对数几率表（`reports/e2.md`）；
- E3 完整配方表、温度选择、置信度交互、稳健性检查（`experiments/js-e3-analysis/step5_outputs/` 表 1–5，图 1–6）；
- E3 within-order 对照（`reports/e3_within_confidence_three_seed.md`）；
- SwapAvg、新剂量、Offset / TwoPass 基线的完整表（`reports/final_runs.md`）；
- E4 完整计时表与回本计算（E4 §4）；
- E5 完整评分表与 OOD 表（E5 §4）；
- 指标的完整定义（METRICS §2–§6）。

## D. 图表计划

| 编号 | 内容 | 状态 | 来源 |
|---|---|---|---|
| Fig 1 | 方法示意图：双顺序 → 老师判决 → 标签（Text / Soft / SwapFilter / E2 污染）→ 学生 → 双顺序评测 | **需绘制** | E1 §3、E2 §3、E3 §3 |
| Fig 2 | E1 分解柱状图（Base / Gold / Text / Teacher 的 B_pos，带逐 seed 点） | **需绘制** | `reports/e1.md` |
| Fig 3 | E2 三联图（B_pos、位置偏移、内容 AUC vs q，带逐 seed 点） | **需绘制** | `reports/e2.md`、`reports/logit_decomposition_test.json`；dir 全部剂量用 `reports/final_runs.json` 的 `curve` |
| Fig 4 | E3 匹配一致率森林图或 frontier 散点 | 已有，但**不含 SwapAvg**，需补画（`reports/final_runs.json`） | `step5_outputs/fig4_*`、`fig3_*` |
| Fig 5 | 跨实验：标签 B_pos vs 学生 B_pos（E2 全部 dir 剂量 + E3 全部配方） | **需绘制** | E2 §4、E3 §4；`reports/final_runs.json` |
| Fig 6 | E3 格式 × 平均的 2 × 2（Text / Soft-T1 / SwapAvg-hard / SwapAvg-soft，带 seed 点） | **需绘制** | E3 §4；`reports/final_runs.json` 的 `design` |
| Tab 1 | E1 主表 | 已有 | E1 §4 |
| Tab 2 | E3 配方 + H3 | 已有 | E3 §4 |
| Tab 3 | 成本 | 已有 | E4 §4 + 本指南 §8 |

所有图必须有带单位的坐标轴，以及误差线或 seed 点（课程要求）。新图的生成脚本放在 `reports/` 并与图同名
（`reports/README.md` 约定）。

## E. 动笔前必须补齐的事项

| # | 事项 | 负责人 | 说明 |
|---|---|---|---|
| 1 | 汇总各成员 GCP 账单，得到总花费 | 每位成员 | 课程要求“total credits spent”和“how you spent them” |
| 2 | 根目录 README 增加“每个主要图表的复现命令”和“哪些结果需要 GPU” | 1 人 | 课程对代码的硬性要求；命令可直接取自 E1–E5 各自的 §9 |
| 3 | 绘制 Fig 1、2、3、5、6，并重画含 SwapAvg 的 Fig 4 | 1–2 人 | 见 §D |
| 4 | 单请求延迟（可选，约 15 分钟 L4，< $0.5） | 1 人 | 否则在 §8 写明只测了批量吞吐 |
| 5 | 核对相关工作的引用信息 | 1 人 | §3 |
| 6 | 贡献声明与 AI 使用声明 | 全员 | §11、§12 |
| 7 | 仓库冻结在截止时刻；私有仓库需添加教学人员 | 1 人 | 课程要求 |

## F. 交稿前核对清单
- [ ] 摘要承诺的每一项都在 §A 表中有答案，且正文给出了证据。
- [ ] 每个数字都能在 `writeup/` 或 `reports/` 找到来源；正文和表格的同一数字完全一致。
- [ ] 每个效应同时报区间和 seed 信息；明确区间只覆盖样本噪声。
- [ ] 遵守 E1 §7 “Do not claim” 和 E5 §7 “In distribution only” 的措辞边界。
- [ ] 探索性分析（E2 对数几率分解、E2 的 Gold 预测、Offset / TwoPass、E1 seed-aware 区间、within-order 对照）标为 exploratory / supplementary。
- [ ] 所有图有坐标轴单位和误差线或 seed 点。
- [ ] 计算与成本节包含：训练时间、推理吞吐（及延迟或其缺失的说明）、显存、总花费、部署成本及假设。
- [ ] 讨论了裁判偏差、污染和方差（课程点名要求）。
- [ ] 贡献声明、AI 使用声明、仓库链接齐全。
