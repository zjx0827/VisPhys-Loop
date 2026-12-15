# VisPhys-Loop｜CVPR 级别对抗性预审

## 1. Bottom-line verdict

**PROCEED — 但必须收缩核心科学问题，并设置明确的实验淘汰条件。**

**当前评分：4.0/10（Reject）**  
**研究潜力：8.0/10（Clear Accept，有条件）**  
**评审信心：4/5**

现有 pilot 足以支持进入 Stage 2，但远不足以证明方法创新性。当前最大的风险是，最终实现了一套表现不错的机器人系统，却无法证明其中存在值得 CVPR 接收的视觉研究贡献。

| 评价维度 | 当前评分 | 核心判断 |
|---|---:|---|
| 问题重要性 | 8/10 | 长程操作中的错误验证和恢复具有明确价值 |
| 方法原创性 | 4/10 | 多项核心构件已有直接先例 |
| 视觉贡献 | 4/10 | 尚未证明复杂三维表征的必要性 |
| 实验说服力 | 3/10 | Pilot 证明现象存在，尚未进行竞争性验证 |
| 技术可行性 | 8/10 | 单卡资源足以支撑轻量级方案 |
| 可复现性潜力 | 8/10 | 本地仿真、开放模型、明确的 GT 隔离约束 |
| CVPR 契合度 | 5/10 | 目前更接近机器人系统论文 |

**时间说明。** CVPR 2026 主会已经于 2026 年 6 月 5–7 日举行。以下采用 CVPR 级别的审稿标准，并将你提供的 2026 年下半年论文作为当前投稿竞争环境中的相关工作。[CVPR 官方日程](https://cvpr.thecvf.com/Conferences/2026/Dates)

本次评审依据你提供的 dossier 和在线核查的论文进行，未执行本地命令，未独立复跑 pilot。受本轮禁止访问本地 shell 的约束，无法加载本地 `research-review`、`obsidian-memory` 技能文件，也未写入 Obsidian 记忆。

---

## 2. Strongest case for acceptance

### 最值得保留的科学问题

我认为这个项目最有希望形成顶会贡献的问题是：

> **在部分可观测的机器人操作中，当控制器反馈、物体位移甚至局部接触几何都具有歧义时，视觉系统能否通过任务条件化的三维关系推理，判断当前交互是否真正推进了任务，并据此修正未来动作？**

这个问题比单纯的失败检测、技能规划或机器人恢复更有研究价值。

现有 pilot 已经揭示了三种值得研究的矛盾。

| 现象 | Pilot 证据 | 可以支持的结论 |
|---|---|---|
| 控制成功但交互失败 | 两次均为 `reached`，物体位移相差 31.5 倍 | 控制器到位不能充分证明抓取成功 |
| 控制失败但任务推进 | `blocked`，抽屉仍关闭了 0.162 m | 控制器异常不能充分证明任务失败 |
| 局部成功但全局失败 | 直立抓取成功，后续放置关闭失败 | 局部技能成功不能充分证明整链可执行 |

这三个现象可以统一为一个视觉研究问题：

**如何从有限的视觉证据推断任务相关的几何关系及其变化，并判断后续操作是否仍然可行？**

如果论文最终能够证明以下三点，我会认真考虑给出 Clear Accept。

1. **视觉可辨识性**：在低阶运动统计量被严格匹配后，局部三维几何仍然提供显著的额外判别信息。
2. **组合泛化能力**：模型能够处理未见几何、未见物体组合和未见技能组合。
3. **决策价值**：正确的视觉推断能够实际减少错误恢复、无效尝试和整链失败。

### 建议调整论文重心

| 模块 | 建议定位 | 论文权重 |
|---|---|---:|
| `V_post` | 核心视觉方法 | 50% |
| `V_pre` | 面向未来任务的几何推理 | 25% |
| Belief revision | 视觉证据的决策应用 | 15% |
| Benchmark、验证与分析 | 支撑科学结论 | 10% |

我尤其建议避免将四个模块分别包装为四项独立创新。它们需要共享一个明确的任务条件化几何表征。

---

## 3. Top 5 critical risks

### Risk 1 — Benchmark circularity 与 train-test leakage

**严重程度：10/10，可能直接导致拒稿。**

这是我最关注的问题。

假设你的数据生成流程是：

- 偏移抓取位置，生成 `EMPTY_GRASP`。
- 将目标换成另一抽屉，生成 `WRONG_PART`。
- 降低抽屉高度，生成 `GEOMETRIC_JAM`。
- 增大期望关闭距离，生成 `BENIGN_CONTACT`。

然后训练模型识别这几个类别。

即使模型获得 99% accuracy，我仍然无法判断它学到的是交互物理、场景模板、动作参数，还是数据生成器的人工规律。

#### 隐藏泄漏通道

| 泄漏来源 | 模型可能利用的捷径 |
|---|---|
| 技能类型 | `close_drawer` 高概率对应 benign |
| 动作参数 | 偏移量直接暴露 empty grasp |
| 初始图像 | 某种抽屉外观只出现在 jam 场景 |
| 时间长度 | timeout 长度直接暴露失败类型 |
| 候选链顺序 | 第一个候选链经常是成功链 |
| 物体身份 | 特定瓶子永远需要 topple |
| 相机位置 | 某个观察视角只用于困难样本 |
| 扰动生成器 | 扰动类别等于监督标签 |

**最危险的循环定义是直接用 verifier 自己的输入特征构造标签。**

例如：

\[
y_{\mathrm{jam}}=\mathbb{1}[\Delta x<\epsilon \land \mathrm{blocked}]
\]

然后将位移、控制器反馈和点云提供给模型，最后报告 jam 检测精度。

这样的实验只能证明模型能够重建标注规则。

#### 必须修正

- 数据生成器只负责产生场景和扰动。
- 标签由独立的任务结果评估器或人工审阅产生。
- 同一种扰动必须允许产生多个不同结果。
- 同一种结果必须能够由多种不同机制产生。
- 所有来自同一个底层场景的反事实样本必须属于同一数据划分。
- 测试集必须按照几何家族和任务组合划分。

**一票否决测试：** 如果仅使用动作、任务编号、控制器反馈和场景元数据的模型接近完整模型，当前 benchmark 无法支撑视觉创新主张。

---

### Risk 2 — Vision vs. heuristics，以及状态本身不可辨识

**严重程度：10/10，决定论文能否成为 CVPR 论文。**

现有 pilot 中的大部分现象都可以用非常简单的规则解决。

```python
if target_motion < threshold and gripper_motion > threshold:
    return EMPTY_GRASP

if distractor_motion > target_motion:
    return WRONG_PART

if object_height > drawer_clearance:
    return TOPPLE_AND_REGRASP
```

目前尚无证据证明 PointNet、点云 Transformer、场景流或学习式 verifier 比这些规则更有效。

甚至 pilot 中的尺寸数据对高度规则非常有利：

- 直立瓶高与抽屉净空相差约 **64.9 mm**。
- 横置瓶高与抽屉净空相差约 **30.0 mm**。

这个任务距离真正的几何决策边界很远。

#### 更深层的漏洞：五分类状态并不互斥

| 状态 | 潜在歧义 |
|---|---|
| VALID_PROGRESS | BENIGN_CONTACT 同样属于有效推进 |
| BENIGN_CONTACT_PROGRESS | 一次动作可能先推进，随后发生 jam |
| EMPTY_GRASP_OR_SLIP | 从未抓住和抓住后掉落具有不同历史 |
| WRONG_PART_ACTUATION | 可能同时伴随目标移动和错误零件移动 |
| GEOMETRIC_JAM | 摩擦、控制器限幅和几何碰撞都可能产生相似观察 |

尤其需要注意以下情况：

> 抽屉向前移动 60 mm 后停止。场景 A 已经正常到达终点，场景 B 因内部障碍提前 20 mm 卡住。两个场景均返回 blocked，并且观察到的位移完全一致。

如果两个场景的内部结构始终不可见，仅凭前后点云可能无法区分它们。

这是观测信息不足造成的可辨识性限制。增加网络容量无法解决。

#### 建议修改输出空间

采用结构化、多任务预测：

\[
Z_t=(E_t,R_t,T_t,O_t)
\]

| 变量 | 表示内容 |
|---|---|
| \(E_t\) | 实际发生的交互事件，如抓取、脱落、零件运动 |
| \(R_t\) | 目标关系是否改善、保持或恶化 |
| \(T_t\) | 合法终止、异常受阻或尚未终止 |
| \(O_t\) | 当前证据是否足以判断 |

原有五类可以保留为最终报告的诊断类别。

必须允许模型输出 `INSUFFICIENT_EVIDENCE`，并单独评价无法通过额外观察解决的歧义场景。

另外，两帧输入很难可靠地区分 empty grasp 与 slip。建议增加少量动作中间帧，验证时间信息究竟提供了多少额外价值。

---

### Risk 3 — Baseline 不公平及新颖性不足

**严重程度：9.5/10。**

重新核查相关工作后，我认为之前的 novelty audit 仍然低估了现有方法。

| 工作 | 已经覆盖的能力 | 对 VisPhys-Loop 的威胁 |
|---|---|---|
| [DiMuRe](https://arxiv.org/html/2611.04226v1) | 物体与末端运动残差、夹爪开度、支撑关系、补充观察、分级恢复 | 极高 |
| [Liang et al., 2023](https://proceedings.mlr.press/v205/liang23a.html) | 点云技能前置条件、非抓取操作及在线技能规划 | 高 |
| [STAP](https://arxiv.org/abs/2210.12250) | 通过逐技能可行性估计评估整条技能序列 | 极高 |
| [Execution-Aware Pre-Execution Ranking](https://arxiv.org/abs/2609.19946) | 点云条件化的抓取与放置候选执行前排序 | 高 |
| [POT-VLA](https://arxiv.org/abs/2607.18016) | 持久三维物体状态、几何谓词验证与闭环执行 | 高 |
| [VA-TAMP](https://arxiv.org/abs/2611.16213) | 部分可观测环境中的可见性与任务规划 | 中高 |
| [Rehearse, Then Act](https://arxiv.org/abs/2612.12095) | 通过数字孪生预演长程时空约束 | 中高 |

**特别需要加入之前遗漏的 STAP。**

STAP 已经明确提出，通过各技能 Q 值的组合来近似整条技能链的成功概率，并进行了仿真和真实机器人验证。[STAP 原文](https://arxiv.org/abs/2210.12250)

因此，仅仅实现：

\[
F_\phi(P_0,C_k)\rightarrow P(\mathrm{success})
\]

很难构成充分的新颖性。

同样，DiMuRe 已经使用运动残差、夹爪状态、支撑证据，并在观测不足时请求额外观察。[DiMuRe 方法章节](https://arxiv.org/html/2611.04226v1)

如果论文只将 DiMuRe 简化为一个 centroid threshold，我会认为存在明显的 strawman baseline。

#### 真正需要回答的问题

- 完整三维表面几何相对强关系规则增加了多少信息？
- 整链联合预测相对逐技能成功率组合增加了多少决策价值？
- Belief revision 相对每次重新运行 verifier 和 replanning 有多少价值？
- 主动观察相对固定增加一次观察有多少价值？

这些问题比继续增加模型模块重要得多。

---

### Risk 4 — GT isolation 与隐式 Oracle

**严重程度：9.5/10，涉及实验完整性。**

禁止读取 `xpos`、`qpos` 和接触力是必要条件，但仍不足以消除特权信息。

#### 特别审计以下接口

| 接口或信息 | 判断 |
|---|---|
| 渲染 RGB-D | 允许 |
| 标定相机内参、固定外参 | 允许 |
| 明确模拟的机器人编码器读数 | 允许，需记录来源 |
| 已知机器人自身运动学模型 | 允许 |
| MuJoCo segmentation ID | 禁止进入主方法 |
| 从场景 XML 读取物体尺寸 | 禁止 |
| 从 simulator site 获取抓取点 | 禁止 |
| 从真实 joint range 获取抽屉终点 | 禁止 |
| 从真实物体位姿生成候选链 | 禁止 |
| 使用仿真 contact 判断恢复动作 | 禁止 |
| 离线 GT 评估与明确的 Oracle 对照 | 允许 |

**当前方案存在一个需要立即澄清的接口冲突。**

你禁止读取 `qpos`，但 verifier 同时需要 \(\Delta q\) 和 wrist camera 运动补偿。

建议使用独立定义的机器人本体传感器接口，限制为可在真实机器人上取得的关节编码器、夹爪读数和已知标定信息。通过机器人自身正向运动学计算腕部相机位姿。

还需要审计 `reached` 和 `blocked` 的生成过程。如果 `blocked` 来自内部碰撞检测或接触力，就不能直接作为非特权输入。

#### 另一个关键问题：训练监督从哪里来？

按照当前严格约束，GT 只允许用于离线评估和 Oracle。

因此，不能默认允许通过仿真 GT 自动生成训练标签、真实部件掩码、瓶颈阶段或抓取成功标签。

Stage 2 必须提前明确训练监督来源。可选方案包括：

- 对 RGB-D 记录进行独立人工标注。
- 使用可观测的任务结果作为监督。
- 使用独立的非特权结果检测器生成弱监督，并人工抽检其质量。

如果未来决定允许用 simulator GT 生成离线训练标签，需要明确修改实验协议，并将该设置报告为仿真特权监督。当前约束下不采用这一设定。

---

### Risk 5 — Sim-only defensibility at CVPR

**严重程度：8.5/10。**

纯仿真论文可以具有 CVPR 竞争力，但本项目面临的问题是，视觉输入、接触动力学、场景生成、任务定义以及测试结果全部来自同一个可控仿真体系。

这很容易产生以下审稿意见：

> The proposed verifier may exploit simulator-specific visual and geometric regularities. Its effectiveness under realistic perception errors and contact uncertainty remains unclear.

当前 pilot 的几何估计误差分别为：

| 测量项 | 绝对误差 |
|---|---:|
| 瓶高 | 约 0 mm |
| 瓶宽 | 1.7 mm |
| 抽屉净空 | 4.9 mm |

净空估计存在接近 5 mm 的误差。如果后续困难几何的关键间隙只有 3–5 mm，这一误差可能完全改变可行性判断。

#### 纯仿真的最低补偿条件

1. 未见过的物体几何家族和场景生成方式。
2. 深度噪声、缺失、遮挡和外参扰动下的测试。
3. 独立设计的外部测试环境或公开 benchmark 子集。
4. 对不可辨识案例进行专门评价。
5. 发布生成器、数据划分、控制器、评估器和失败案例。

对于 Clear Accept，我强烈建议增加一项低成本真实视觉验证，例如使用真实 RGB-D 记录抽屉关闭、抓取脱落、物体遮挡和正常终止事件。

即使没有真实机器人闭环实验，这些数据仍可部分验证视觉模块的跨域能力。论文必须准确限定验证范围，不能据此宣称真实机器人整体操作成功。

---

## 4. Minimum discriminating experiments

以下是我认为能够将项目推进到 **7.5/10** 的最小实验矩阵。

### E1. Matched-displacement interaction verification

**最高优先级。建议首先开展。**

构造反事实样本，使传统特征高度接近，但真实交互结果不同。

| Pair | 场景 A | 场景 B | 必须匹配的因素 |
|---|---|---|---|
| P1 | 正常终止 | 提前卡住 | 目标位移、控制器状态、动作类型 |
| P2 | 成功抓取 | 空抓后物体被推动 | 物体位移、末端位移 |
| P3 | 合法零件运动 | 错误零件运动 | 总运动量、零件尺寸 |
| P4 | 稳定抓取 | 抓取后滑移 | 最终物体位置、末端位姿 |
| P5 | 合法支撑放置 | 碰撞后暂时停留 | 最终高度、局部位移 |
| P6 | 正常遮挡 | 遮挡中发生脱落 | 可见点数、遮挡比例 |

建议同时构造两种测试集：

- **可辨识反事实**：存在局部表面、支撑关系或时间证据可以解决歧义。
- **不可辨识反事实**：当前传感器观测完全一致，潜在物理状态不同。

后一组用于测试模型是否能够合理表达不确定性。

#### 必要 baselines

| ID | Baseline |
|---|---|
| B0 | Majority / task prior |
| B1 | Controller status + proprioception |
| B2 | Target displacement threshold |
| B3 | Object–EE co-motion residual |
| B4 | DiMuRe-style 完整局部几何验证 |
| B5 | XGBoost / MLP on engineered geometric features |
| B6 | RGB-only temporal model |
| B7 | RGB-D 双帧轻量 CNN |
| B8 | Generic PointNet++ / DGCNN classifier |
| B9 | Open-weight VLM |
| B10 | VisPhys-Loop |
| B11 | Oracle state reference |

最重要的对手是 **B4、B5 和 B8**。

B5 应获得足够强的手工特征，包括目标和干扰物位移、夹爪开度、局部间距、位移方向、可见比例及支撑变化。

#### 主要指标

- Macro-F1。
- Matched-pair accuracy，要求一对样本均判断正确。
- BENIGN 与 JAM 的 balanced accuracy。
- False continuation rate。
- False intervention rate。
- Brier score、NLL、ECE。
- Risk–coverage curve。

**建议通过标准：** 在可辨识、未见几何的 matched set 上，Macro-F1 超过最强非 Oracle 基线至少 8 个百分点，且置信区间支持正向收益。

---

### E2. Hard pre-execution chain feasibility

这是证明 `V_pre` 有必要存在的核心实验。

| 几何族 | 为什么简单规则失效 |
|---|---|
| Identical-BBox concavity | 外部尺寸相同，内部可穿越空间不同 |
| Rim / lip overhang | 物体可放入，但夹爪退出受阻 |
| Finger clearance | 物体满足高度约束，手指无法通过 |
| Wrist collision | 末端目标有效，腕部轨迹发生碰撞 |
| Orientation-dependent passage | 需要特定旋转顺序才能通过 |
| Occluded obstruction | 初始观察无法看到全部障碍 |
| Post-placement closure | 放置成功后仍可能妨碍关闭 |

每个几何族至少包含成功和失败两种情况，并使同一技能链在不同场景中发生优劣反转。

例如：

| 场景 | Direct | Topple | Detour |
|---|---:|---:|---:|
| A | 成功 | 失败 | 成功 |
| B | 失败 | 成功 | 失败 |
| C | 失败 | 失败 | 成功 |
| D | 成功 | 成功 | 成功 |
| E | 失败 | 失败 | 失败 |

场景 D 和 E 非常重要。否则模型可以默认每个场景恰好有一个正确答案。

#### 必须加入的强基线

1. Height-only rule。
2. Oriented bounding box + clearance。
3. 基于观测点云的 occupancy / swept-volume collision checking。
4. 逐技能学习式 precondition。
5. STAP-style 技能成功率组合。
6. 使用相同输入的轻量级候选链分类器。
7. 完整 `V_pre`。
8. Oracle candidate evaluation。

其中第三项是最危险的基线。

如果一个基于观测点云的简单碰撞检测器已经能够达到相同效果，论文需要证明学习方法在遮挡、几何不完整、动力学不确定性或组合泛化方面仍然具有价值。

#### 额外的科学定义问题

`V_pre` 的成功概率应该明确条件化于控制策略：

\[
F_\phi(P_0,C_k,\pi)
=
\Pr(Y=1\mid P_0,C_k,\pi)
\]

同一个技能链在不同控制器、执行误差和动作参数下可能有不同成功率。

建议固定技能执行器和动作参数分布，并通过重复执行估计经验成功概率。

#### 主要指标

- Top-1 executed success。
- Pairwise ranking accuracy。
- Candidate-level AUROC / AUPRC。
- Regret relative to best available chain。
- Bottleneck-stage accuracy。
- No-feasible-chain detection。
- Calibration。

**建议通过标准：** 在 identical-BBox 和未见几何集合上，相对最强可执行基线的 Top-1 success 提升至少 8 个百分点，同时降低选择 regret。

---

### E3. Active re-observation

主动观察是一个有潜力的贡献，但必须证明额外视觉信息值得其成本。

| 方法 | 观察策略 |
|---|---|
| No re-observation | 固定初始视角 |
| Always re-observe | 每次额外观察 |
| Random re-observe | 匹配平均观察次数 |
| Visibility threshold | 依据可见比例触发 |
| Entropy threshold | 依据分类熵触发 |
| Proposed | 根据当前任务歧义选择是否观察及观察位置 |

所有方法使用相同的额外视角候选集合。

需要分别证明：

1. 决定何时观察具有价值。
2. 决定从哪里观察具有价值。

还需要加入 `same-view extra frame` 对照，排除仅仅因为等待时间增加、物理状态稳定而改善判断的情况。

**不建议直接声称成功区分 epistemic 和 aleatoric uncertainty。** 单个 softmax confidence 或 entropy 无法充分支撑这种分解。资源受限时，优先验证预测校准和选择性预测。

---

### E4. Closed-loop factorial ablation

这是整篇论文最重要的系统实验。

| Method | V_pre | V_post | Belief revision | Active view |
|---|:---:|:---:|:---:|:---:|
| Greedy | — | — | — | — |
| Strong heuristic system | 规则 | 规则 | 规则 | — |
| Pre only | ✓ | — | — | — |
| Post only | — | ✓ | — | — |
| Pre + Post | ✓ | ✓ | — | — |
| Pre + Post + Revision | ✓ | ✓ | ✓ | — |
| Full | ✓ | ✓ | ✓ | ✓ |
| Oracle reference | GT | GT | ✓ | 可选 |

额外加入一个非常关键的对照：

**Stateless replanning**：每次从当前 RGB-D 重新生成候选链并评分，不维护历史 belief。

如果该方法与完整系统相当，那么 belief revision 的核心创新主张就站不住。

#### 公平性要求

所有方法共享：

- 相同初始场景和随机种子。
- 相同技能库。
- 相同候选动作生成方式。
- 相同感知输入权限。
- 相同最大重试次数。
- 相同物理执行步数预算。
- 相同观察预算，或报告完整的成本曲线。

恢复策略应从同一个可用动作集合中选择，避免完整方法拥有其他基线无法调用的专属恢复技能。

#### 必须报告

- End-to-end task success。
- Recovery success。
- Unnecessary recovery rate。
- Failed actions per episode。
- Physical steps per success。
- Observation cost。
- Wall-clock latency。
- Peak GPU memory。

**建议通过标准：** 完整系统相对最强非 Oracle 闭环系统的成功率提升至少 8 个百分点，并且在相同动作预算下仍然成立。

---

### E5. OOD generalization 与外部验证

建议采用以下测试划分。

| Split | 测试目标 |
|---|---|
| S0 — IID | 基础拟合能力 |
| S1 — Unseen instances | 未见实例 |
| S2 — Unseen geometry families | 未见几何结构 |
| S3 — Unseen compositions | 已见物体和技能的新组合 |
| S4 — Unseen task templates | 未见任务结构 |
| S5 — Sensor shift | 深度噪声、相机误差、遮挡 |
| S6 — Dynamics shift | 摩擦、质量、控制误差变化 |
| S7 — External evaluation | 独立场景生成器或真实 RGB-D |

只报告随机划分结果，我不会给超过 5/10。

### 总体评分提升条件

以下数值是我建议预注册的研究门槛，并非 CVPR 官方标准，也不是现有实验结果。

| 关键证据 | Clear Accept 目标 |
|---|---|
| OOD matched-pair verification | 相对最强基线 +8 pp |
| Hard chain selection | 相对最强基线 +8 pp |
| End-to-end success | 相对最强闭环基线 +8 pp |
| Active observation | 相同观察成本下稳定提升 |
| Uncertainty | 在不可辨识场景明显降低错误自信 |
| Belief revision | 显著优于 stateless replanning |
| GT audit | 零在线特权信息 |
| 外部验证 | 独立测试环境或真实视觉证据 |

达到数值目标仍需同时满足方法新颖性、统计可信度和实验完整性。

---

## 5. Stage 2 implementation & experimental protocol

### 5.1 先实现最小反事实实验

**暂缓开发完整的五技能链系统。**

推荐 Stage 2 第一轮只保留三个任务族：

| 任务族 | 主要验证问题 |
|---|---|
| Drawer close / jam | 正常接触终止与几何受阻 |
| Grasp / empty / slip | 时序视觉与物体附着关系 |
| Constrained insertion | 整链选择与局部几何可行性 |

保留四种候选链即可：

- Direct grasp–place。
- Topple–regrasp。
- Reorient。
- Clearance detour。

确保同一个比较集合中的候选链拥有相同的任务目标。

例如，完整的插入并关闭抽屉任务可以比较以上四种策略。仅执行抽屉拉动的链不应直接与完整放置链比较，因为其目标和成功定义不同。

---

### 5.2 推荐的数据规模

采用逐步扩量，避免在尚未证明 benchmark 有效时投入大量计算。

| 阶段 | 建议规模 | 目的 |
|---|---:|---|
| Stage 2A | 120–200 个反事实样本对 | 检测捷径和可辨识性 |
| Stage 2B | 2,000–5,000 个交互事件 | 初步训练 V_post |
| Stage 2C | 500–1,000 个初始场景 | 验证候选链排序 |
| Stage 2D | 300–500 个独立闭环测试场景 | 初步系统对照 |
| 最终扩量 | 根据统计功效确定 | 支撑论文结论 |

对于 `V_pre`，每个场景建议评估 3–4 个候选链，对接近决策边界的候选重复执行 3–5 次，并按需要增加重复数。

所有候选链从相同初始条件启动。仿真器内部重置可以由实验基础设施执行，禁止将重置时可获得的真实状态传回模型。

---

### 5.3 推荐的轻量网络

8 GB VRAM 足够支持下面的初始架构。

```text
Wrist RGB-D + External RGB-D
             │
             ▼
 Calibrated point-cloud fusion
             │
             ▼
 Foreground / Part / Visibility
             │
             ▼
 Shared lightweight point encoder
             │
     ┌───────┴────────┐
     ▼                ▼
 Temporal relation   Candidate-chain
 encoder             encoder
     │                │
     ▼                ▼
    V_post           V_pre
     │                │
     └───────┬────────┘
             ▼
     Belief revision
             │
             ▼
 Continue / Observe / Recover / Switch
```

推荐起始配置：

| 参数 | 建议值 |
|---|---|
| 每帧点数 | 1,024–2,048 |
| 时间帧数 | 2–4 |
| 点云编码器 | PointNet++ 或轻量局部点云网络 |
| Feature dimension | 128–256 |
| Relation encoder | 2 层轻量 Transformer |
| Batch size | 8–16，按实际显存调整 |
| Precision | AMP FP16 |
| 训练随机种子 | 至少 3 个 |
| VLM | 本地可运行的小型开放权重模型，量化推理 |

建议先缓存 RGB-D 和点云，离线训练 verifier，并将仿真渲染、模型训练和 VLM 评测分开运行。

现有 131.5 FPS 是渲染吞吐量，不能直接用于估计完整 episode 吞吐量。Stage 2A 必须实际测量包含重置、控制、渲染、分割、数据保存和推理的总耗时。

---

### 5.4 将几何关系作为两个 verifier 的共同核心

建议共享一个显式的关系表征：

\[
G_t=(V_t,E_t)
\]

节点包括：

- 目标物体。
- 干扰物体。
- 目标零件。
- 夹爪。
- 支撑面。
- 接收区域。
- 潜在障碍。

边特征包括：

- 相对位姿。
- 局部表面距离。
- 相对运动。
- 支撑关系。
- 可见性。
- 操作方向相关的净空。
- 几何证据置信度。

由此得到：

\[
V_{\mathrm{post}}
=
f_\theta(G_t,G_{t+1},a_t,B_t)
\]

\[
V_{\mathrm{pre}}
=
g_\phi(G_t,C_k)
\]

这使得两个模块可以围绕同一个假设开展消融实验，即任务相关几何关系是否同时支持交互验证和未来可行性推断。

必须加入共享编码器与独立编码器、显式关系与普通特征拼接的对照。

---

### 5.5 物理隔离 GT 与在线推理

建议采用独立模块边界。

```text
environment/
    simulator.py
    sensor_adapter.py
    controller.py

perception/
    rgbd_fusion.py
    part_tracking.py
    visibility.py

verification/
    post_verifier.py
    pre_verifier.py
    uncertainty.py

policy/
    belief.py
    recovery.py

evaluation/
    offline_ground_truth.py
    oracle.py
    metrics.py
    leakage_audit.py
```

在线模型只能接收显式序列化的传感器记录。

```python
@dataclass
class Observation:
    rgb_wrist: np.ndarray
    depth_wrist: np.ndarray
    rgb_external: np.ndarray
    depth_external: np.ndarray
    camera_calibration: dict
    robot_encoder: np.ndarray
    gripper_reading: float
    commanded_action: np.ndarray
    task_specification: dict
```

建议实施三个自动化测试：

1. **Observation replay test**  
   完全脱离 MuJoCo 运行 verifier，检查输出是否与在线记录一致。

2. **Privileged-state invariance test**  
   固定允许的观测，修改或移除评估端的 GT，确认模型输出保持不变。

3. **Metadata-only test**  
   使用非视觉元数据训练分类器，检查数据生成过程是否泄漏标签。

这三项测试应进入正式实验协议，并在论文附录中公开结果。

---

### 5.6 统计与报告协议

- 在模型训练前冻结测试集清单。
- 同一场景及其反事实变体严格分组。
- 模型选择及阈值调节只使用验证集。
- 所有方法执行相同的测试初始条件。
- 报告至少三个训练随机种子的结果。
- 使用按场景分组的 paired bootstrap 计算 95% CI。
- 对配对的二元成功结果使用 McNemar 检验，存在重复相关样本时采用分组统计。
- 单独报告各任务族和最差任务族结果。
- 预先指定主要指标，避免事后挑选最有利的结果。
- 将自然分布测试与人为平衡的困难反事实测试分开报告。

尤其避免把同一场景产生的数千帧当作数千个独立证据。

---

## 6. 建议设置的 Stage 2 Go / No-Go Gates

| Gate | 通过条件 | 未通过时的决策 |
|---|---|---|
| G0 — Integrity | 在线推理完全隔离 GT | 暂停扩量，修复接口 |
| G1 — Identifiability | 存在低阶统计匹配、视觉可区分的样本 | 重构任务与观察协议 |
| G2 — Visual necessity | 三维关系模型显著超过强手工特征 | 收缩或放弃 V_post 创新主张 |
| G3 — Chain reasoning | 超过几何碰撞检查及逐技能组合 | 将 V_pre 降级为辅助模块 |
| G4 — Revision value | 超过 stateless replanning | 删除独立 belief 创新主张 |
| G5 — Generalization | 未见几何仍保持稳定收益 | 限制泛化结论，重新设计数据 |
| G6 — System value | 同预算闭环成功率显著提高 | 重新定位为视觉验证论文 |

### 最关键的停止条件

如果在严格匹配的 BENIGN/JAM 测试上：

- 强手工几何特征已经接近性能上限；
- 学习式三维表征没有稳定收益；
- 增加有效观察也无法改善判断；

那么我建议**停止当前 VisPhys-Loop 的完整系统路线**，重新选择主要科学问题。

继续增加技能数量、复杂网络和长程任务无法补救这个核心缺陷。

---

## 7. Final SAC assessment

如果现在收到这篇论文，我的正式评语会是：

> **Recommendation: Reject (4/10).**
>
> The paper addresses an important problem in embodied perception and manipulation. The pilot observations convincingly illustrate discrepancies between controller completion and task-level progress. However, the proposed system combines several established mechanisms whose individual and joint novelty remain unclear.
>
> The central concern is whether the visual representation provides information beyond strong geometric heuristics, execution metadata, and existing interaction monitors. The current examples admit straightforward rule-based solutions. The benchmark construction also poses substantial risks of label circularity and privileged-state leakage.
>
> A compelling revision would establish the necessity of task-conditioned geometric reasoning through matched counterfactuals, demonstrate generalization to unseen geometry and skill compositions, and quantify the decision value of visual evidence under controlled execution budgets.

**最终决策：PROCEED。**

Stage 2 的第一项工作应当是构建 **120–200 对 matched-displacement counterfactuals**，并优先实现以下四个竞争者：

1. 强手工几何规则。
2. DiMuRe-style 局部验证器。
3. XGBoost 几何特征分类器。
4. 轻量级三维关系模型。

先回答一个决定整篇论文命运的问题：

**当控制器反馈、目标位移、末端位移和基础几何统计量都已经匹配时，三维视觉还能否可靠地判断一次交互究竟是正常终止，还是任务失败？**

如果答案是肯定的，VisPhys-Loop 就拥有一个值得继续投入的 CVPR 级别研究核心。