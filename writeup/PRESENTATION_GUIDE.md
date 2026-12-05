# 演示与幻灯片指南（Slides due Tue Dec 8, 11:59 PM ET；Presentation Wed Dec 9, in class）

> **用途：** 逐页规划 12 张幻灯片：每页讲什么、用哪张图、引用哪份材料、讲多久、建议谁讲，并附一份问答预案。
> 幻灯片用英文；本指南用中文。引用写法同 `REPORT_GUIDE.md`（`E3 §4` = `writeup/E3.md` 第 4 节；`E3 §5.3` = 第 5 节编号列表里的第 3 点）。

## 0. 硬性要求（来自课程说明）
- **时长：** 10 分钟讲 + 3 分钟问答，严格计时。**每位成员都要讲。**
- **页数：** 约 10–12 页。幻灯片 **12 月 8 日 23:59 ET 前提交，之后不能修改**。
- **图表：** 每张图要有带单位的坐标轴，以及误差线或 seed 点。
- **评分：** 技术内容与结果正确性 35%、评估方法及其局限 25%、清晰度与时间控制 20%、回答问题 20%。
  → 评估方法要有专门一页，问答必须提前准备（见 §C）。

## A. 要让观众记住的一句话（第 1 页和最后一页都出现）
> **Removing the position signal from the teacher's labels gives a 1.5B judge that matches the single-pass
> 7B teacher's agreement on Arena, is far less position-biased, and costs 71% less to run. We detect no benefit from
> soft labels alone.**

## B. 逐页规划（合计约 9 分 40 秒，留 20 秒余量）

建议 5 位讲者按自己负责的实验分工，每人约 2 分钟（讲者 1–5 按负责的工作流对应，请组内确认）。

| # | 标题（写成一句结论） | 时长 | 讲者 | 内容与图 | 素材 |
|---|---|---:|---|---|---|
| 1 | Distilled judges inherit position bias — and cleaning the labels removes most of it | 0:15 | 1 | 题目、成员、§A 的一句话 | README |
| 2 | LLM judges prefer whichever answer comes first | 0:45 | 1 | 一个真实例子：同一对回答交换顺序，老师两次都答 "A"；蒸馏的动机（成本）；研究问题 | PROJECT_GUIDE §1；E1 §1 |
| 3 | Showing every pair in both orders separates position from content | 0:50 | 1 | 判决模式表（FS/SF = 按内容，FF/SS = 按位置）→ B_pos、F_flip；A½ 一句话 | METRICS §0, §1 |
| 4 | Four experiments isolate where the bias comes from and how to stop it | 0:50 | 2 | **系统图**：数据 → 老师（vLLM）→ 标签（Text / Soft / SwapFilter / SwapAvg / E2 污染）→ LoRA 学生 → 双顺序评测；E1–E5 各自回答什么 | E1 §3、E2 §3、E3 §3；REPORT_GUIDE Fig 1 |
| 5 | E1: the student inherits all of the teacher's bias | 0:50 | 2 | 分解柱状图（Base / Gold / Text / Teacher，带 seed 点）；Text − Gold = 133% 的老师偏差；T = +0.074 | E1 §4, §7 |
| 6 | E2: biased labels cause biased students — verdict bias is about 2× the label bias | 1:10 | 3 | 三联图：B_pos 饱和、位置偏移持续上升、内容 AUC 保持；“饱和是指标的天花板，不是模型的”；新剂量 12.5% / 37.5%：饱和前位置 log-odds 近似线性，B_pos 先加速再饱和 | E2 §4, §5 |
| 7 | E3: removing the position signal works, with hard or soft labels | 1:10 | 3 | 配方条形图或表：A、B_pos、F_flip（Text / Soft-T1 / Random / Within-order / SwapFilter / SwapAvg）；先讲 2 × 2（格式 × 平均），再用 Random 与 Within-order 说明不是“数据少”，难度也不是主因；SwapAvg 一题没删 | E3 §4, §5 |
| 8 | De-biased 1.5B students match the single-pass 7B teacher with 0.18 less bias | 0:45 | 4 | 匹配一致率森林图（`step5_outputs/fig4_matched_agreement.png`），只放 TEST 面板也可；现图不含 SwapAvg，数字见 E3 §4 | E3 §4 frontier；METRICS §8 |
| 9 | How we know the evaluation is sound | 1:10 | 4 | 左：为什么这些指标、各自漏掉什么（METRICS §7 互补表，压缩成 4 行）；右：做过的检查：seed 方差、精确平局伪影、三种平局中和方法结论一致、排除 41 个重叠 prompt | METRICS §7, §8；E1 §6 |
| 10 | Out of distribution: the mechanism transfers, small margins don't | 0:35 | 5 | E5 评分表压缩成 5 行：yes / yes / yes / direction only / no | E5 §4, §7 |
| 11 | Distilled judges are 3.5× faster and 71% cheaper | 0:40 | 5 | 成本柱状图（每千次判决美元，带 B_pos 小图）；GPU 小时、峰值显存、总花费 | E4 §4；REPORT_GUIDE §8 |
| 12 | Lessons, limits, and what 10× budget would buy | 0:40 | 5 | 失败的、意外的、局限、10× 预算会做什么（见 §B.1）；最后重复 §A 的一句话 | README；E5 §7 |

### B.1 第 12 页的内容
- **失败的：** soft 标签无效（H2 零结果）；放大效应在 OOD 消失；原难度对照被混杂（E3 §3）。
- **意外的：** 低剂量时学生判决的偏差约为标签的 2 倍，主要来自不确定题上的 argmax，不是学了两倍（E2 §5.2）；贪心 B_pos 饱和掩盖了持续增长的位置偏移（E2 §5）；
  更准确的标签本身不帮忙，必须同时去掉位置驱动的标签（E3 §5.7）。
- **局限：** 单一模型族与 prompt；E3 每配方 3 个 seed；OOD 只有 80 个 prompt（README “Cross-cutting limitations”）。
- **10× 预算：** 多个老师和模型族、更大的学生、更多 seed、新剂量的 noise 对照、其他偏差（冗长、自我偏好）、
  单请求延迟与合并 LoRA 部署（README “Future work”）。

### B.2 图表准备
| 页 | 图 | 状态 |
|---|---|---|
| 4 | 系统图 | **需绘制**（与报告 Fig 1 共用） |
| 5 | E1 分解柱状图 | **需绘制**（与报告 Fig 2 共用） |
| 6 | E2 三联图（含 12.5% 与 37.5%，可叠加 Gold 预测曲线） | **需绘制**（与报告 Fig 3 共用；数据 `reports/final_runs.json` 的 `curve`、`prediction`） |
| 7 | E3 的 2 × 2（格式 × 平均）加对照的条形图，带 seed 点 | **需绘制**（现有 `fig5` 不含 SwapAvg；数据 `reports/final_runs.json` 的 `design`） |
| 8 | 匹配一致率森林图 | 已有 `step5_outputs/fig4_matched_agreement.png`，但**不含 SwapAvg**，建议补画 |
| 11 | 成本柱状图 | **需绘制**（数据：`reports/e4_summary.csv`） |

设计约定：
- 标题写成一句结论，而不是 “Results”；
- 每页只讲一件事；
- 同一个配方在所有图里用同一种颜色；
- 表格不超过 5 行；
- 数字保留两到三位有效数字。

## C. 问答预案（“Expect questions on your evaluation choices”）

| 可能的问题 | 简短回答 | 依据 |
|---|---|---|
| 为什么用 B_pos，而不是看准确率？ | 准确率混合了内容和位置；双顺序下内容偏好精确抵消，B_pos 只剩位置偏好 | METRICS §2 |
| B_pos 为 0 就说明没有偏差吗？ | 不一定，相反方向会抵消；所以同时报 F_flip，两者之差正好是被抵消的部分 | METRICS §2, §7 |
| 老师常答平局，比较公平吗？ | 比较用 A½（平局记 ½），弃权既不吃亏也不占便宜；另外两种中和平局的做法结论一致 | METRICS §8 |
| SwapFilter 会不会只是选了简单题或数据更少？ | SwapAvg 一题没删也达到同样水平；同规模随机子集和同置信度子集都改进很少，所以是“去掉位置驱动的标签”起作用 | E3 §5.4 |
| 原来的难度对照为什么也很好？ | 它的置信度定义里隐含了顺序一致性（与 SwapFilter 重合度 0.88） | E3 §3 |
| 3 个 seed 够吗？ | 关键效应远大于 seed 波动（F_flip −0.258，seed SD 0.005）；SwapAvg 的 B_pos 与 F_flip 降幅的 seed 级 t 区间也不含 0；但 3 个 seed 不足以给 SwapAvg 和 SwapFilter 排名，也不能排除 H2 的中等效应 | E3 §4, §5 |
| 放大效应可靠吗？ | 分布内中等证据：官方区间排除 0，小样本 t 区间包含 0，OOD 上消失 | E1 §6, §7 |
| 为什么 soft 标签没用？ | soft 目标就是老师每个顺序下的概率，本身带着“偏好第一”的倾向；把两种顺序平均掉之后（SwapAvg），软标签和硬标签一样好 | E3 §5.2 |
| 为什么不直接让老师判两次再平均（TwoPass）？ | 可以，翻转为 0 且 A½ 更高（0.673），但推理成本翻倍；SwapAvg 把平均放进训练，学生只判一次。所以我们只说匹配“单次判断的老师” | E3 §4, §5.6, §5.9 |
| 减去一个常数不就行了（Offset）？ | 对注入的均匀偏差有效（F_flip 0.871 → 0.176），对真实老师教出的 Text 几乎无效（0.400 → 0.378） | E3 §5.8 |
| E2 的剂量曲线是线性的吗？ | 位置 log-odds 在 0–50% 近似线性；贪心 B_pos 不是，先加速再饱和。事先记录的预测在 37.5% 低估了 B_pos（0.748 对 0.871） | E2 §5.8, §5.9, §5.11 |
| E2 的污染是不是太人为了？ | 接近最坏情况，但不是证明过的上界；真实老师偏差约 1.4×，低于 E2 的约 2× | E2 §8 |
| 有没有数据污染？ | 排除了 41 个与 MT-Bench 重叠的 Arena prompt；无法排除 Qwen 预训练见过这些数据，但主要影响绝对一致率，不影响配对比较 | `reports/data_funnel.md`；REPORT_GUIDE §7 |
| 结果在别的分布上成立吗？ | 机制和配方结论在 MT-Bench 上复现；依赖与老师小差距的结论不成立或证据不足 | E5 §7 |
| 花了多少钱？部署多少钱？ | 训练 + 评测约 200 GPU 小时（填写账单总额）；部署每千次判决 $0.011 vs 老师 $0.038 | E4 §4；REPORT_GUIDE §8 |
| 精确平局是什么问题？ | bf16 下 A/B 概率完全相等时贪心选 FIRST；E1 的 T 偏保守；E2 的 E_pos 没有被抬高；SwapAvg 的 B_pos 略被高估，结论不变 | E1 §6；E2 §6；E3 §5.6 |

## D. 时间线（倒排）
| 日期 | 事项 |
|---|---|
| 12 月 3 日 | 补齐 REPORT_GUIDE §E 中与幻灯片相关的项：图 4、5、6、7、11，总花费 |
| 12 月 5 日 | 幻灯片初稿；每位讲者写自己页的讲稿要点 |
| 12 月 6 日 | 第一次计时彩排（目标 9:30–9:50） |
| 12 月 7 日 | 根据彩排修改；问答演练（用 §C 互相提问） |
| 12 月 8 日 | 最终彩排；23:59 ET 前提交 PDF（之后不能修改） |
| 12 月 9 日 | 课堂展示；记录被问到的问题，写进最终报告（课程要求报告吸收展示反馈） |

## E. 提交前核对清单
- [ ] 12 页以内，计时彩排在 10 分钟内，每位成员都有讲的部分。
- [ ] 第 1 页和最后一页出现同一句核心结论（§A）。
- [ ] 每张图有坐标轴单位和误差线或 seed 点；数字与 `writeup/` 一致。
- [ ] 有一页专门讲评估方法及其局限（第 9 页）。
- [ ] 有一页讲算力与成本：GPU 小时、峰值显存、花费、部署成本（第 11 页）。
- [ ] 有一页讲教训、局限和 10× 预算（第 12 页）。
- [ ] 问答预案每人都看过（§C）。
- [ ] 如有现场演示，准备好录屏备用（课程要求）。
