# 演示与幻灯片指南（Slides due Tue Dec 8, 11:59 PM ET；Presentation Wed Dec 9, in class）

> **用途：** 逐页规划 11 张幻灯片。每页写明讲什么、用哪张图、引用哪份材料、讲多久，以及英文讲稿要点，最后附问答预案。
> 幻灯片和讲稿用英文，本指南用中文。引用写法同 `REPORT_GUIDE.md`：`E3 §4` 指 `writeup/E3.md` 第 4 节，`E3 §5.4` 指第 5 节编号列表的第 4 点。

## 0. 硬性要求与本版取舍
- **时长：** 8 分钟讲 + 3 分钟问答，严格计时。**一人主讲**，问答也由主讲人回答。
- **页数：** 约 10 页（本版 11 页，其中标题页 10 秒）。幻灯片 **12 月 8 日 23:59 ET 前提交，之后不能修改**。
- **图表：** 每张图要有带单位的坐标轴，以及误差线或 seed 点。
- **评分：** 技术内容与结果正确性 35%，评估方法及其局限 25%，清晰度与时间控制 20%，回答问题 20%。
  → 评估方法占 2 页（第 3、4 页），评估的局限放在第 11 页，问答按 §C 准备。
- **本版取舍：**
  - **重点：** 假设（第 2 页）、指标（第 3–4 页）、实验设计（第 5 页），再按问题链讲 E1、E2、E3（第 6–10 页）。
  - **E4（成本）：** 不单独成页，只在第 11 页用一句话带过。
  - **E5（MT-Bench OOD）：** 不进幻灯片。被问到时按 §C 的答案口头回答，报告里完整呈现。
  - **讲述范围：** 幻灯片上的数字全部来自 Arena test，第 5 页要说一句 "all numbers: Arena test set"。

## A. 核心结论（只在第 11 页揭晓）
第 1 页只提出问题，不给答案。E1 → E2 → E3 一环扣一环：每个实验的答案引出下一个问题，结论留到第 11 页才说出来。

> **Removing the position signal from the teacher's labels gives a 1.5B judge that matches the single-pass 7B
> teacher's agreement with far less position bias. Soft labels alone do not help.**

## B. 逐页规划（合计 7 分 50 秒，留 10 秒余量）

语速按每分钟约 140 词估算，"词数"一栏是讲稿上限。幻灯片草稿（带占位框和规划便签）在 Google Slides："Bias In, Bias Out? · slide plan with placeholders (v3, with H4)"。

| # | 标题（写成一句结论） | 时长 | 词数 | 内容与图 | 素材 |
|---|---|---:|---:|---|---|
| 1 | Bias In, Bias Out? Auditing Bias Transfer When LLM Judges Are Distilled | 0:10 | 25 | 标题；副标题直接说要做什么（观测位置偏差会不会传下去，再试 SwapFilter、SwapAvg 去掉它）；成员、课程、日期；**不放结论** | PROJECT_GUIDE §1 |
| 2 | LLM judges prefer whichever answer is shown first | 0:50 | 120 | 一道真实的题：交换顺序后老师两次都说 "first"；**四个假设 H1–H4**（H4 标注为后加、判定规则在训练前写好）；设置一行 | E3 §3 例题；PROJECT_GUIDE §1 |
| 3 | Every pair is judged in both orders, and all five metrics are read from the verdict pattern | 1:10 | 160 | 交换顺序的说明；**9 种判决模式（FS SF FF SS FT TF ST TS TT）逐题计分表**，每种模式对 B_pos、F_flip、coverage、A、A½ 各记几分；底部写出各指标的分母 | METRICS §0–§5、20 题手算例子 |
| 4 | A recipe counts as "matched" only if its coverage holds and its A½ interval stays above −0.02 | 0:50 | 115 | 三步规则卡（coverage 守卫 → ΔA½ 的 90% CI 对 −0.02 → Δ\|B_pos\| 的 95% CI < 0）；**三个真实例子的区间图**（matched / inconclusive / inferior）；一个 abstains more 的真实例子 | METRICS §8；E3 §4 frontier、§6 |
| 5 | Three experiments, one fixed pipeline: only the training labels change | 0:30 | 70 | **系统图**；问题链（E1 → E2 → E3），对应第 2 页的 H1–H4，只提问题不给答案 | E1 §3、E2 §3、E3 §3 |
| 6 | E1: the student inherits the teacher's position bias and amplifies it | 0:45 | 100 | B_pos 柱状图（Base / Gold / Text / Teacher，带 seed 点）；T = +0.074；A_first 0.75 对 A_second 0.46 | E1 §4, §5 |
| 7 | E2 (H1): directional label bias alone is enough to cause student bias | 0:40 | 90 | B_pos vs q 曲线（dir 7 个剂量，noise 5 个剂量，带 seed 点）；dir 在 50% 处饱和，noise 停在 0 附近 | E2 §4 Stage 1, §5.1–5.3 |
| 8 | Behind the saturated verdicts, the position preference keeps growing while content survives | 0:45 | 100 | 左：m_XY / m_YX → 位置 p 与内容 c 的示意；右：位置 p vs q（近似线性）与内容 AUC vs q 双面板；12.5% 与 37.5% 的事先预测 | E2 §4 Stage 2–3, §5.5–5.11 |
| 9 | E3 (H2–H4): removing the position signal helps; changing the label format does not | 0:50 | 115 | 例题在各配方下教什么（一行一个配方）；2 × 2 加 SwapFilter 的条形图（A、B_pos、F_flip，带 seed 点） | E3 §3, §4, §5.1–5.3, §5.6 |
| 10 | Not fewer pairs, not easier pairs, and the de-biased students match the teacher | 0:45 | 100 | 左：Random / Within-order / SwapFilter 的 B_pos 与 F_flip；右：对老师的匹配一致率森林图（含 SwapAvg） | E3 §5.4, §5.9；METRICS §8 |
| 11 | What we can claim, and what we cannot | 0:35 | 80 | H1–H4 答案表；E4 一句话；局限；10× 预算；**第一次完整说出 §A** | README；E3 §8；E4 §4 |

### B.1 每页讲稿要点（英文，按顺序讲；数字与 writeup 一致）

**1. Title (0:10)**
- 页面：标题、副标题、成员 / 课程 / 日期。副标题：
  *"We measure whether a distilled LLM judge inherits its teacher's position bias, then test label-cleaning
  recipes (SwapFilter, SwapAvg) that could remove it."*
- 讲稿只说要做什么，不给结论："Big LLM judges are expensive, so people distill them into small ones. We measure
  whether the small judge inherits the big one's position bias, and then test whether cleaning the training
  labels can remove it."

**2. Problem and hypotheses (0:50)**
- 屏幕展示 E3 §3 的例题：x 在前时老师答 "first"（0.88），y 在前时还是 "first"（0.68）。
- "Same two answers, swapped, and the teacher says 'the first one' both times. That is position bias. Small
  judges are distilled from big ones, so we ask whether the student learns this habit."
- 四个假设（幻灯片上的写法）：
  - **H1** More first-slot bias in the training labels gives more bias in the student.
  - **H2** Hard (text) and soft (logit) labels pass on different bias and agreement, most where the teacher is unsure.
  - **H3** Training only on pairs the teacher judges the same way in both orders cuts order flips without losing agreement.
  - **H4** Averaging the teacher over both orders, keeping every pair, cuts bias and flips without losing agreement, with hard or soft labels. *(added later; decision rule fixed before training)*
- H1–H3 来自课程 abstract；H4 是 2026-12-02 加的 SwapAvg，判定规则在训练前写入 decisions.md（E3 §2）。口头要说明这一点，
  幻灯片上也保留那行小字，避免听众以为四个都是事先登记的。
- 设置一行：Qwen2.5-7B-Instruct teacher, Qwen2.5-1.5B-Instruct + LoRA student, Chatbot Arena human votes.

**3. Patterns and metrics (1:10)**
- 先讲怎么"反转"数据：每道题判两次。Order 1 是 x 在第一个位置，Order 2 交换位置。模式 = 两次的判决，
  F = first，S = second，T = tie。
- 逐题计分表（人类偏好 x 时，一道题在每个指标上记几分；与 METRICS 的 20 题手算例子一致）：

  | Pattern | What the judge did | B_pos | F_flip | coverage | A | A½ |
  |---|---|---:|---:|---:|---:|---:|
  | FS | content: picks x both times | 0 | 0 | 1 | 1 | 1 |
  | SF | content: picks y both times | 0 | 0 | 1 | 0 | 0 |
  | FF | position: slot 1 both times | +1 | 1 | 1 | ½ | ½ |
  | SS | position: slot 2 both times | −1 | 1 | 1 | ½ | ½ |
  | FT / TF | first and a tie | +½ | — | 0 | ½ / 0 | ¾ / ¼ |
  | ST / TS | second and a tie | −½ | — | 0 | 0 / ½ | ¼ / ¾ |
  | TT | tie both times | 0 | — | 0 | 0 | ½ |

- 分母：B_pos 对所有题取平均；F_flip = 合计 ÷ 两次都表态的题；coverage = 合计 ÷ 所有题；A 和 A½ 对有人类
  胜者的题取平均，TIE 在 A 里记 0，在 A½ 里记 ½。
- 要讲出来的三点：
  - 看内容的 judge 是 FS/SF，看位置的是 FF/SS；B_pos 里内容正好抵消，只剩净位置偏好。
  - 单边平局（FT、TF、ST、TS）不进 F_flip，但会让 B_pos 移动 ±½，并拉低 coverage。
  - FF/SS 在 A 上只得 ½：跟着位置判，得分等于抛硬币。
- 可选演示：20 题例子的总计是 B_pos 0.10、F_flip 0.267、coverage 0.75、A 0.60、A½ 0.675。

**4. Matched-agreement rule (0:50)**
- 三步，顺序固定：
  1. **coverage 守卫**：cov(new) ≥ cov(ref) − 0.03，否则判 abstains more，不管一致率如何。
  2. **一致率**：ΔA½ = A½(new) − A½(ref) 的 90% 配对 CI。整段在 −0.02 右边 → matched；整段在左边 → inferior；
     跨过 −0.02 → inconclusive。
  3. **Less biased**：另外要求 Δ|B_pos| 的 95% CI < 0。
- 幻灯片上的三个真实例子（对老师，Arena test）：
  - SwapFilter +0.003 [−0.004, +0.010] → matched；
  - Random −0.023 [−0.029, −0.017] → inconclusive；
  - Text −0.029 [−0.036, −0.024] → inferior。
- abstains more 的真实例子：MT-Bench 上 SwapAvg-soft 对 SwapFilter，coverage 0.953 对 1.000。
- 为什么用 A½：弃权等于抛硬币，既不占便宜也不吃亏；区间来自按 prompt 聚类的配对 bootstrap（2,000 次）。
- 讲稿："A recipe cannot look less biased by becoming less accurate or by abstaining. The rule checks both."

**5. Design (0:30)**
- 系统图，下面是问题链（对应第 2 页的 H1–H4，答案到后面几页再揭晓）：

  | | Question | Tests |
  |---|---|---|
  | E1 | Does the teacher's position bias transfer to the student? | (descriptive) |
  | E2 | Do biased labels cause it, and how much does it take? | H1 |
  | E3 | Can we remove it by changing the labels? | H2, H3, H4 |

- 讲稿："Every student has the same base model, the same 500 training steps and the same test set; only the
  training labels change. All numbers are on the Arena test set, with 3 to 6 seeds per recipe. Each answer
  raises the next question."

**6. E1 (0:45)**
- 柱状图 B_pos：Base +0.05，Gold −0.01，**Text +0.29**，Teacher +0.22。
- "Training itself adds no bias: Gold, trained on human labels, is near zero. Text, trained on the teacher's
  verdicts, is more biased than the teacher: T = (Text − Gold) − Teacher = +0.074, 95% CI [+0.060, +0.088]."
- 换成准确率："Text is right 75% of the time when the right answer is shown first, but 46% when it is shown
  second." 这一句就是 B_pos 的直观意义（E1 §5.3）。
- 一致率：Text 对老师是 **inferior**（ΔA½ −0.03）。
- 过渡到 E2："So the bias transfers. But is it the labels that carry it, and how much label bias does it take?"

**7. E2: dose-response (0:40)**
- 设计：把 Gold 标签中比例 q 的题改掉。**dir**：改成 "first wins"，标签 B_pos 正好等于 q。**noise**：同样多的题
  交替改成 "always first" 或 "always second"，错误数量相同，但没有方向（PROJECT_GUIDE §9）。
- 曲线：dir 的 B_pos 依次为 0（−0.01）→ 12.5%（+0.22）→ 25%（+0.51）→ 37.5%（+0.87）→ 50%（+1.00），之后贴顶；
  noise 在 0 附近。
- "Same number of wrong labels, very different students: direction, not error, causes the bias.
  At low doses the student's verdict bias is about twice the label bias. A prediction from the Gold
  student's own scores gives most of this (0.46 of the observed 0.51 at 25%): uncertain pairs tip to
  'first' under argmax. So it is not learning the bias twice over."
- 收尾一句引出下一页："But from 50% the verdict metric hits its ceiling. Does the model stop changing?"

**8. E2: log-odds decomposition (0:45)**
- 示意：m = log P(first) − log P(second)。两个顺序下 m_XY = p + c，m_YX = p − c，所以位置 **p** = 两者平均，
  内容 **c** = 两者差的一半。
- 左面板，位置 p vs q：+0.32、+0.60、+0.88、+1.17、+1.97（q = 12.5% 到 75%），0–50% 之间近似线性，
  每 12.5 个百分点约 +0.3，到 75% 更陡。
- 右面板，内容 AUC：0.762（Gold）→ 0.735（50%）。"At 50% the verdicts are almost all 'first' and A is 0.50, yet
  content AUC is still 0.735: the student still knows which answer is better. Position overrides it."
- 一句交代新剂量："We added 12.5% and 37.5% with predictions logged before training. Position matched
  the prediction; verdict bias at 37.5% came out higher than predicted."
- 讲稿："Saturation is a ceiling of the metric, not of the model."
- 过渡到 E3："So directional bias in the labels is enough to cause it. That points to a fix: take the position
  signal out of the teacher's labels before the student learns from them."

**9. E3: format vs averaging (0:50)**
- 先讲例题在每个配方下教什么（每个配方一行）：
  - Text：两个顺序都教 "first"；
  - Soft：教 "first, .88" 和 "first, .68"；
  - **SwapFilter**：只保留老师两次选了同一个回答的 4,717 道题，这道题被丢掉；
  - **SwapAvg**：8,000 道题全保留，按回答对两个顺序取平均，x = 0.60、y = 0.40，两个顺序都教 "x is better"。
- 条形图（test，3 个 seed）：

  | | B_pos | F_flip | A |
  |---|---:|---:|---:|
  | Text | 0.29 | 0.40 | 0.60 |
  | Soft-T1 | 0.28 | 0.38 | 0.60 |
  | SwapFilter | 0.05 | 0.14 | 0.64 |
  | SwapAvg-hard | 0.04 | 0.14 | 0.64 |
  | SwapAvg-soft | 0.04 | 0.15 | 0.64 |

- H2："Soft labels alone change bias by one point, no difference detected: they still say 'first'."
- H3："Dropping the inconsistent pairs cuts bias by about 0.25 and flips by two thirds, and agreement goes up,
  not down."
- H4："Averaging over both orders, keeping every pair, does the same with hard or soft labels. Matched in every case."

**10. E3: controls and the teacher (0:45)**
- 左，两个对照（都是 4,717 道题）：
  - Random（随机子集）：B_pos 0.23，F_flip 0.37；
  - Within-order（难度与 SwapFilter 匹配，但保留老师按位置判的题）：B_pos 0.26，F_flip 0.36。
  - "Fewer pairs don't explain it, and difficulty is not the main driver: what matters is removing the
    position-driven labels. SwapAvg drops no pairs at all and gets the same result."
- 右，对老师（单次判决）：SwapFilter、SwapAvg-hard、SwapAvg-soft 都是 **matched**，|B_pos| 低约 **0.18**；
  Text 是 **inferior**。
- 注意说法："This is against the teacher judging once. If the teacher judges both orders and averages,
  it reaches A½ 0.67 at twice its cost, so we do not claim the student is better than the teacher."

**11. What we can claim (0:35)**
- 答案表：H1 yes；H2 no difference detected；H3 yes；H4 yes（软硬标签都成立，test、val、OOD 都满足规则）。
- E4 一句话："The student also runs 3.5× faster and 71% cheaper per judgment than the teacher."
- 局限（评估相关优先讲）：单一模型族与 prompt；E3 每个配方 3 个 seed；贪心解码在 A/B 概率完全相等时选
  "first"（精确平局伪影，结论不变）；分布外（MT-Bench）机制复现，但和老师的比较没有定论（报告里写）。
- 10× 预算：多个老师和模型族、更大的学生、更多 seed、其他偏差（冗长、自我偏好）。
- 以 §A 的一句话收尾：这是全场第一次把结论完整说出来。

### B.2 图表准备
| 页 | 图 | 状态 |
|---|---|---|
| 2 | 例题两列卡片 + 四个假设 | 已放；可选：换成真实回答截图（pair 44ec9088fcf528e7） |
| 3 | 9 种模式逐题计分表 | 已放（幻灯片内表格） |
| 4 | 三步规则卡 + 三个真实例子的区间图 | 已放（用形状画好，数字来自 E3 §4） |
| 5 | 系统图 | **需绘制**（与报告 Fig 1 共用） |
| 6 | E1 B_pos 柱状图 | **需绘制**（与报告 Fig 2 共用） |
| 7 | E2 B_pos vs q（dir 与 noise） | **需绘制**（与报告 Fig 3 第一面板共用；数据 `reports/final_runs.json` 的 `curve`） |
| 8 | E2 位置 p 与内容 AUC vs q | **需绘制**（与报告 Fig 3 后两面板共用；可叠加 Gold 预测曲线 `prediction`） |
| 9 | E3 的 2 × 2 加 SwapFilter 条形图，带 seed 点 | **需绘制**（与报告 Fig 6 共用；数据 `design`） |
| 10 | 对照条形图 + 对老师的森林图 | 森林图已有 `step5_outputs/fig4_matched_agreement.png`，但**不含 SwapAvg**，需补画 |

设计约定：
- 标题写成一句结论，而不是 "Results"；
- 每页只讲一件事；
- 同一配方在所有图里用同一种颜色（Text、Soft、SwapFilter、SwapAvg、Teacher 各一色）；
- 表格不超过 5 行；
- 数字保留两到三位有效数字。

## C. 问答预案（"Expect questions on your evaluation choices"）

一人回答，每个答案控制在 20 秒内，先给结论，再给一个数字。

**评估方法**
| 可能的问题 | 简短回答 | 依据 |
|---|---|---|
| 为什么用 B_pos，而不看准确率？ | 准确率混合了内容和位置。双顺序下内容偏好正好抵消，B_pos 只剩位置偏好 | METRICS §2 |
| B_pos 为 0 就说明没有偏差吗？ | 不一定，相反方向会抵消，所以同时报 F_flip。Base 就是例子：B_pos 0.05，F_flip 0.50 | METRICS §2, §7；E1 §4 |
| 为什么阈值是 −0.02，为什么用 90% CI？ | 90% 双侧 CI 等于单侧 95% 检验，是非劣效检验的惯例；0.02 约为 A ≈ 0.6 时的 3%，即保留参照至少 97% 的一致率 | METRICS §8 |
| 老师常答平局，比较公平吗？ | 用 A½（平局记 ½），弃权既不吃亏也不占便宜。另外两种中和平局的做法给出同样的结论 | METRICS §8 |
| log-odds 分解是事先计划的吗？ | 不是，是 B_pos 饱和后加的探索性分析；H1 的结论只用事先登记的 B_pos。新剂量的预测是训练前记录的 | E2 §3；decisions.md 2026-11-28 |
| 精确平局是什么问题？ | bf16 下 A/B 概率完全相等时，贪心解码选 FIRST。E1 的 T 因此偏保守，E2 的 E_pos 没有被抬高，SwapAvg 的 B_pos 略被高估，结论都不变 | E1 §6；E2 §6；E3 §5.6 |
| 3 个 seed 够吗？ | 关键效应远大于 seed 波动（F_flip −0.258，seed SD 0.005）。但 3 个 seed 不足以给 SwapAvg 和 SwapFilter 排名，也不能排除 H2 的中等效应 | E3 §4, §5 |
| 有没有数据污染？ | 排除了 41 个与 MT-Bench 重叠的 Arena prompt。无法排除 Qwen 预训练见过这些数据，但这主要影响绝对一致率，不影响配对比较 | `reports/data_funnel.md`；REPORT_GUIDE §7 |

**结果与解释**
| 可能的问题 | 简短回答 | 依据 |
|---|---|---|
| 放大效应可靠吗？ | 分布内是中等证据：bootstrap 区间排除 0，3-seed t 区间包含 0，到 OOD 上消失 | E1 §6, §7 |
| E2 的污染是不是太人为了？ | 接近最坏情况，但不是证明过的上界。真实老师下学生偏差约为标签的 1.4 倍，低于 E2 的约 2 倍 | E2 §8 |
| E2 的剂量曲线是线性的吗？ | 位置 log-odds 在 0–50% 近似线性；贪心 B_pos 不是，先加速再饱和。事先记录的预测在 37.5% 低估了 B_pos（0.748 对 0.871） | E2 §5.8, §5.9, §5.11 |
| H4 是事先登记的吗？ | 不在课程 abstract 里，是看到其他 E3 结果后加的。但判定规则（matched，且 Δ\|B_pos\| 和 ΔF_flip 的 95% CI 都 < 0）在训练前写入 decisions.md，test、val、OOD 都满足 | E3 §2, §8；decisions.md 2026-12-02 |
| 为什么 soft 标签没用？ | soft 目标就是老师在每个顺序下的概率，本身就带着"偏好第一"。把两个顺序平均之后（SwapAvg），软标签和硬标签一样好 | E3 §5.2 |
| SwapFilter 会不会只是选了简单题或数据更少？ | SwapAvg 一题没删也达到同样水平；同规模的随机子集和同难度子集都改进很少 | E3 §5.4 |
| staff 要的难度对照（Stratified）呢？ | 做了。它的置信度先对两个顺序取平均，按位置判的题都会显得不确定，所以选出的几乎就是 SwapFilter 的题（重合度 0.88），无法区分两种解释。因此加了 Within-order 对照 | E3 §3, §5.4 |
| 为什么不直接让老师判两次再平均（TwoPass）？ | 可以，翻转为 0，A½ 更高（0.673），但推理成本翻倍。SwapAvg 把平均放进训练，学生只判一次，所以我们只说匹配"单次判决的老师" | E3 §4, §5.6, §5.9 |
| 减一个常数不就行了（Offset）？ | 对 E2 注入的均匀偏差有效（F_flip 0.871 → 0.176），对真实老师教出的 Text 几乎无效（0.400 → 0.378），因为真实偏差逐题差别很大 | E3 §5.8 |

**幻灯片没讲的部分（E4、E5）**
| 可能的问题 | 简短回答 | 依据 |
|---|---|---|
| 结果在别的分布上成立吗？ | MT-Bench 上机制和配方结论都复现：H1、H3、SwapAvg 规则都成立。但和老师的一致率比较没有定论，因为只有 80 个 prompt，而且老师在那里特别准 | E5 §7；E3 §6 |
| 花了多少钱？部署多少钱？ | 训练加评测约 200 GPU 小时（填写账单总额）。部署每千次判决 $0.011，老师 $0.038 | E4 §4；REPORT_GUIDE §8 |

## D. 时间线（倒排）
| 日期 | 事项 |
|---|---|
| 12 月 5 日 | 幻灯片初稿（按 §B 的标题和表格先填文字）；分工画 §B.2 的图 |
| 12 月 6 日 | 图全部到位；第一次计时彩排（目标 7:50 以内） |
| 12 月 7 日 | 根据彩排删改讲稿；问答演练（组员按 §C 轮流提问，主讲人限时 20 秒作答） |
| 12 月 8 日 | 最终彩排；23:59 ET 前提交 PDF（之后不能修改） |
| 12 月 9 日 | 课堂展示；记录被问到的问题，写进最终报告（课程要求报告吸收展示反馈） |

## E. 提交前核对清单
- [ ] 11 页，计时彩排在 8 分钟内（目标 7:50 以内）。
- [ ] 第 1 页只提问题、不剧透；核心结论（§A）只在第 11 页出现。
- [ ] 第 6 页和第 8 页末尾各有一句过渡，把上一个答案变成下一个问题。
- [ ] 每张图有坐标轴单位和误差线或 seed 点；数字与 `writeup/` 一致。
- [ ] 指标（第 3–4 页）在讲任何结果之前讲完；结果页只用已经定义过的指标。
- [ ] 第 5 页说明所有数字来自 Arena test；E5 和 E4 只在第 11 页与问答中出现。
- [ ] 有一页讲局限和 10× 预算（第 11 页）。
- [ ] 主讲人把 §C 全部练过；组员各准备 3 个追问。
- [ ] 如有现场演示，准备好录屏备用（课程要求）。
