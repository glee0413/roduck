# 具身智能与机器人运动模型综述阅读地图

- 整理日期：2026-12-15
- 适用对象：G1 / Isaac Lab / RSL-RL PPO / motion tracking / 人形机器人跑酷
- 目的：用一组综述建立“具身智能 → 人形机器人 → 运动控制 → 运动生成 → 感知/部署”的体系，而不是零散读论文。

## 1. 五层体系

```text
L1 宏观体系：具身智能、基础模型、世界模型
L2 人形机器人：全身控制、locomotion、loco-manipulation
L3 运动学习：RL、模仿学习、motion tracking、AMP/ASE
L4 运动生成：diffusion、text-to-motion、motion inpainting
L5 感知与部署：VLA、跑酷、sim-to-real、数据/评测
```

## 2. 最小必读集（6 篇）

| 论文 | 类型 | 为什么读 |
|---|---|---|
| [Aligning Cyber Space with Physical World: A Comprehensive Survey on Embodied AI](https://arxiv.org/abs/2407.06886) | 宏观综述 | 具身智能的感知、认知、行动、仿真器、数据集、任务全景；适合建立总图 |
| [Embodied AI: From LLMs to World Models](https://arxiv.org/abs/2509.20021) | 宏观综述 | 2025 年视角，把 LLM/VLM/VLA/世界模型串起来 |
| [Humanoid Locomotion and Manipulation: Current Progress and Challenges in Control, Planning, and Learning](https://arxiv.org/abs/2501.02116) | 人形机器人综述 | 直接讲人形机器人控制、规划、学习；和当前 G1 项目最相关 |
| [A Survey of Behavior Foundation Model: Next-Generation Whole-Body Control System of Humanoid Robots](https://arxiv.org/abs/2506.20487) | 全身控制/BFM 综述 | motion tracking、技能复用、基础模型、跨本体；当前最系统的 WBC 综述之一 |
| [Learning-based legged locomotion: State of the art and future perspectives](https://journals.sagepub.com/doi/10.1177/02783649241312698) | 腿足运动综述（IJRR 2025） | PPO、并行仿真、课程、sim-to-real、敏捷运动；解释为什么 PPO 仍是主力 |
| [A Survey of Sim-to-Real Methods in RL](https://arxiv.org/abs/2502.13187) | Sim-to-real 综述 | 域随机化、系统辨识、执行器建模、迁移方法 |

这 6 篇读完，可以建立“具身智能 → 人形机器人 → 运动控制 → sim-to-real”的完整骨架。

## 3. 按方向扩展

### 3.1 运动控制 / 模仿学习

| 论文 | 说明 |
|---|---|
| [Imitation learning for legged robot locomotion: a survey](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1678567/full) | 腿足机器人模仿学习综述：motion tracking、AMP、teacher-student、sim-to-real |
| [A Survey on Learning-Based Whole-Body Control for Humanoid Robots](https://github.com/Earl000333/humanoid-wbc-review) | 实现导向的 WBC 综述，配套 GitHub 文献列表 |
| [A Survey on Imitation Learning for Contact-Rich Tasks in Robotics](https://arxiv.org/abs/2506.13498) | 接触丰富任务（起身、跑酷、操作）的模仿学习 |
| [Dexterous Manipulation through Imitation Learning: A Survey](https://arxiv.org/abs/2504.03515) | 如果后续要做灵巧手/操作再看 |

### 3.2 运动生成 / 生成式模型

| 论文 | 说明 |
|---|---|
| [Motion Generation: A Survey of Generative Approaches and Benchmarks](https://arxiv.org/abs/2507.05419) | 运动生成的方法分类与 benchmark，适合理解 diffusion/autoregressive/VAE |
| [A Survey on Human Interaction Motion Generation](https://arxiv.org/abs/2503.12763) | 人-人/人-物交互运动生成 |
| [Text-driven Motion Generation: Overview, Challenges and Directions](https://arxiv.org/abs/2505.09379) | 文本到动作；和 VLA/语言条件策略相关 |
| [Human Motion Video Generation: A Survey](https://arxiv.org/abs/2509.03883) | 偏视频生成，不是机器人控制，但可了解生成式运动数据 |

### 3.3 VLA / 基础模型 / 世界模型

| 论文 | 说明 |
|---|---|
| [A Survey on Vision-Language-Action Models for Embodied AI](https://arxiv.org/abs/2405.14093) | VLA 的经典综述：架构、训练、数据、评测 |
| [Vision-Language-Action Models: Concepts, Progress, Applications and Challenges](https://arxiv.org/abs/2505.04769) | 2025 年 VLA 进展与应用 |
| [A Survey on Efficient Vision-Language-Action Models](https://arxiv.org/abs/2510.24795) | 轻量化/实时 VLA |
| [Foundation Models in Robotics: Applications, Challenges, and the Future](https://arxiv.org/abs/2312.07843) | 机器人基础模型的早期经典综述 |
| [A Comprehensive Survey on World Models for Embodied AI](https://arxiv.org/abs/2510.16732) | 世界模型：预测、规划、仿真 |
| [A Survey: Learning Embodied Intelligence from Physical Simulators and World Models](https://arxiv.org/abs/2507.00917) | 仿真器 + 世界模型 |

### 3.4 敏捷运动 / 跑酷

这个方向**专门综述还很少**，建议用“腿足运动综述 + 方法论文”组合：

| 论文 | 说明 |
|---|---|
| [Humanoid Parkour Learning](https://humanoid4parkour.github.io/)（CoRL 2025） | 端到端视觉跑酷，无动作先验；G1 跳 0.42 m、跨 0.8 m |
| [Perceptive Humanoid Parkour (PHP)](https://arxiv.org/abs/2602.15827) | motion matching 组合技能 + 多专家蒸馏；G1 翻越 1.25 m |
| [Hiking in the Wild](https://arxiv.org/abs/2601.07718) | 深度 + MoE；G1 复杂地形 2.5 m/s |
| [ParkourFormer](https://arxiv.org/abs/2605.25782) | Transformer + 未来状态预测 |
| [Light-Loco-Parkour](https://arxiv.org/abs/2608.02653) | 多技能蒸馏，单一可部署策略 |
| [Beyond Motion Priors: Adversarial Force Priors](https://arxiv.org/abs/2612.07133) | AMP/AFP 先验 + PPO，提升跑酷泛化 |
| [Learning a General and Extensible Agile Locomotion Policy Using Multi-Expert Distillation](https://arxiv.org/abs/2505.11164) | 多专家蒸馏，敏捷运动 |

### 3.5 当前模型的直接参考（不是综述，但必读）

| 论文 | 说明 |
|---|---|
| [BeyondMimic](https://arxiv.org/abs/2508.08241) | 当前 G1 motion tracking 任务/奖励/终止的直接来源 |
| [HumanUP](https://arxiv.org/abs/2502.12152) | 两阶段起身；当前 V10–V15 的调研参考 |
| [HoST](https://arxiv.org/abs/2502.08378) | 多 critic + 课程 + 从零起身 |
| [SONIC](https://arxiv.org/abs/2511.07820) | 大规模 motion tracking / 统一全身控制 |
| [HOVER](https://arxiv.org/abs/2410.21229) | 多专家蒸馏成统一策略 |
| [FastSAC / FastTD3](https://arxiv.org/abs/2512.01996) | off-policy 快速训练，PPO 的替代方案 |

## 4. 推荐阅读顺序

### 第 1 周：建立总图

1. 2407.06886（具身智能总览）
2. 2509.20021（LLM → 世界模型）
3. 2501.02116（人形机器人控制/规划/学习）

### 第 2 周：运动控制主线

4. IJRR 2025 legged locomotion survey
5. 2506.20487（BFM/WBC）
6. Imitation learning for legged robot locomotion survey
7. 2502.13187（sim-to-real）

### 第 3 周：生成式与基础模型

8. 2507.05419（运动生成）
9. 2405.14093（VLA）
10. 2510.16732（世界模型）
11. 2312.07843（机器人基础模型）

### 第 4 周：专项与项目映射

12. BeyondMimic / HumanUP / HoST
13. PHP / Hiking in the Wild / ParkourFormer
14. SONIC / HOVER / FastSAC

## 5. 阅读方法

不要逐篇线性读。每篇综述按这个顺序：

1. 摘要 + 引言：它解决什么问题、taxonomy 是什么。
2. 分类图/表：把方法族抄成一张表。
3. Benchmark/评测表：看指标和失败模式。
4. Challenges：看作者认为还没解决的问题。
5. 只精读和项目相关的 2–3 个小节。

建议维护一张矩阵：

```text
能力维度 × 方法族 × 代表论文 × 数据 × 评测指标
```

示例：

| 能力 | 方法族 | 代表 | 数据 | 指标 |
|---|---|---|---|---|
| 跑步 | PPO 速度跟踪 | legged_gym/RSL-RL | 无参考 | 速度误差、跌倒率 |
| 跑酷 | teacher-student + depth | Hiking/PHP | 深度/高度图 | 障碍通过率、泛化 |
| 鲤鱼打挺 | 两阶段 RL | HumanUP/HoST | 无参考/参考 | 成功率、力矩余量 |
| 多技能 | 蒸馏 | HOVER/SONIC | 多 clip | 切换延迟、退化 |

## 6. 与本项目的映射

- 当前 **G1 motion tracking + PPO**：对应 `2501.02116`、`2506.20487`、IJRR 2025、BeyondMimic。
- **起身 V10–V15**：对应 HumanUP/HoST，不是综述，但方法最直接。
- **跑酷目标**：对应 PHP/Hiking/ParkourFormer，配合 legged locomotion survey。
- **sim-to-real**：对应 `2502.13187`。
- **VLA/语言指令**：对应 `2405.14093`，属于后续层，不是当前低层运动模型。

如果只读 3 篇：**2407.06886（总图）+ 2501.02116（人形运动）+ 2506.20487（BFM/WBC）**。

如果只读 1 篇运动方向：**2501.02116** 最贴近当前人形机器人运动控制问题。

## 7. 注意事项

- arXiv 综述质量参差，优先选择有代码列表、benchmark 表、近期更新的版本。
- 部分 2025–2026 论文仍在快速迭代，引用前核对最新版本和项目页。
- 综述是“地图”，不是 SOTA 清单；具体方法仍要回到原始论文和代码。
- 跑酷方向目前缺少专门、全面的综述，建议以“IJRR 腿足运动综述 + PHP/Hiking/ParkourFormer 方法论文”组合阅读。
- 具身智能包含 manipulation/navigation，如果只关注运动控制，优先读 `2501.02116`、`2506.20487`、IJRR 2025 和模仿学习综述。
