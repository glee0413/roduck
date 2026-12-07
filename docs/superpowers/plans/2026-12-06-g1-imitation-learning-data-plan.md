# G1 模仿学习动作数据与训练落地计划

- 日期：2026-12-06
- 适用环境：lh202 / Unitree G1 29-DoF（无灵巧手）/ Isaac Lab 3.0.0 与 6.2 / RSL-RL PPO / Newton MuJoCo-Warp / 4 × NVIDIA L20
- 状态：Phase 0 已完成；Phase 1 部分完成（`g1_walk.npz` 3,000 轮 baseline + 本地 6 条 clip 的 20 轮 smoke）；其余 clip baseline 与 Phase 2+ 未开始
- 执行记录：`docs/robotics/g1-imitation-learning-execution-log.md`
- 关联文档：
  - `docs/robotics/g1-multiskill-training-methods.md`
  - `docs/guides/lh202-g1-walking-training-manual.md`
  - `docs/superpowers/plans/2026-12-02-g1-slow-neutral-getup.md`
- 建议仓库路径：`docs/superpowers/plans/2026-12-06-g1-imitation-learning-data-plan.md`

## 1. 背景与当前进度

当前项目已经完成从仿真环境、单卡/四卡训练、速度行走、3 m/s 课程学习到起身动作跟踪的完整链路验证，但还没有进入“多技能动作跟踪 + 组合/蒸馏”的阶段。

已记录的关键结果：

- **V1 速度行走**：四卡 512 环境、1,500 轮，能稳定迈步，`base_contact` 约 2.3%，但 `success_rate=0`，主要差距是角速度/转向误差。
- **3 m/s 课程学习**：五阶段课程后，仿真固定命令回放达到 3.13 m/s；仍是平地、无扰动、无实机验证。
- **起身 V10**：96/96 确定性 episode 能站住，但首次稳定时间仅 0.60–1.20 s，不满足 2–3 s 目标。
- **起身 V11**：加入 2–3 s 时间门控后继续训练；手撑、膝过伸事件仍需清零，尚未验收。
- **动作跟踪**：Isaac Lab 6.2 已具备 `Isaac-Motion-Tracking-G1`，但当前项目还没有系统开展多 clip 跟踪训练。
- **实机**：尚未进行真机部署与安全验证。

因此，本计划的核心不是“再换一个 RL 算法”，而是建立一条可复用的**模仿学习数据与训练流水线**：先验证链路，再补 locomotion/get-up 数据，最后扩规模并做组合/蒸馏。

## 2. 目标与非目标

### 2.1 目标

1. 固定 G1 模仿学习的资产、关节顺序、动作/观测、频率、限位和评测契约。
2. 用 G1 原生动作数据跑通单 clip 与多 clip 跟踪，形成可重复的训练/回放/评估流程。
3. 建立从人体动作数据到 G1 29-DoF 的重定向、过滤、转换和质检流水线。
4. 优先补齐与当前工作最相关的数据：行走、转向、跑步、跌倒起身、推搡恢复、舞蹈/全身动作。
5. 形成数据清单、转换脚本、训练配置、评估报告和可复现实验记录。
6. 为后续 FSM/路由器组合、HOVER 式蒸馏、SONIC 式大规模跟踪预训练打基础。

### 2.2 非目标

- 不替换、不覆盖 V1 行走、V9/V10/V11 起身的 checkpoint、参考数据和实验记录。
- 不把仿真结果当作实机安全认证。
- 不在流水线稳定前直接全量训练 AMASS（11K+ 条，重定向与过滤成本高）。
- 不在未确认许可证的情况下把研究数据用于商业产品或对外分发。
- 不把“视频看起来像”作为动作质量或策略成功的唯一标准。

## 3. 调研结论摘要

### 3.1 通用训练路线

| 路线 | 训练信号 | 代表方法 | 适合 | 主要代价 | 项目定位 |
|---|---|---|---|---|---|
| 任务奖励 RL | 手工奖励 | PPO/RSL-RL、FastSAC/FastTD3 | 行走、速度跟踪、地形、扰动恢复 | 奖励工程重、步态可能不自然 | 当前基础 |
| 动作模仿/跟踪 | 参考动作 | DeepMimic、AMP、ASE、Motion Tracking、HOVER、SONIC | 自然动作、全身技能、多技能复用 | 数据与重定向质量、跟踪误差 | 下一阶段主线 |
| 分层/组合 | 专家 + 路由/蒸馏 | FSM、teacher-student、MoE、HOVER 式蒸馏 | 多技能部署、故障隔离 | 切换边界、复合误差 | 近期集成 |
| 生成式/基础模型 | 大规模数据 + 任务 | Diffusion Policy、GMP、MotionBricks、BFM | 多模态、泛化、交互 | 数据/算力、实时性、安全 | 中长期 |
| 基于模型 | 学习动力学 | Dreamer、TD-MPC | 样本效率、规划 | 模型误差、工程复杂度 | 暂不优先 |

事实上的通用流水线：

> 统一接口契约 → GPU 并行仿真 → 任务奖励/参考动作 → 大规模 RL → 课程与域随机化 → 独立评估 → sim2real

### 3.2 2025–2026 年的关键趋势

1. **运动跟踪成为全身控制的预训练任务**：SONIC、HOVER、MaskedMimic、HoloMotion 等用大规模动作数据训练统一跟踪策略，再蒸馏/微调到下游任务。
2. **Off-policy RL 在大规模并行下重新有竞争力**：FastSAC/FastTD3 在单张 RTX 4090 上约 15 分钟训练 G1/Booster T1 的 sim-to-real locomotion，说明 PPO 不是唯一默认。
3. **Behavior Foundation Model 与跨本体**：先大规模预训练行为先验，再做零样本/快速适配；跨本体方向共享运动表示、用本体适配层处理不同机器人。
4. **生成式运动先验**：GMP、MotionBricks、Diffusion Policy/GenPO 把生成模型作为运动先验、参考生成器或奖励来源。
5. **数据规模成为壁垒**：AMASS、BONES-SEED、PHUMA、Motion-X、MotionMillion 等把动作数据推到数万到数百万条；数据质量与重定向质量比“换算法”更重要。

### 3.3 开源动作数据的三层结构

1. **G1/人形机器人原生数据**：已经重定向到 G1 29-DoF，可直接训练或只做格式转换。
2. **通用人体动捕数据**：SMPL/SMPL-X/BVH，需要重定向到 G1。
3. **重定向与训练工具链**：把人体动作变成机器人轨迹，再送入 Isaac Lab/ProtoMotions/MimicKit 等。

## 4. 数据选型与许可证

### 4.1 G1/人形机器人原生数据（优先）

| 数据集 | 规模 | 格式 | 许可 | 说明 |
|---|---|---|---|---|
| **BONES-SEED** | 142,220 条 / 约 288 小时 / 522 位演员 | G1 CSV、SOMA BVH，120 fps | 学术/非商业；年营收 <$1M 的初创可商用；不可再分发；需署名 | SONIC 训练数据，含语言描述、时序分割、动作分类；最全面 |
| **PHUMA** | 约 76,000 条 / 73 小时 | G1 / H1-2 `.npy`（root_trans、root_ori、dof_pos、fps） | HF 标 Apache-2.0；完整版含 LAFAN1/LocoMuJoCo 派生，需按上游许可处理 | 物理约束重定向，偏 locomotion，质量较高 |
| **G1 Dances** | 893 条 / 2.8 小时 | G1 29-DoF NPZ，`qpos` T×36，60 fps | AIST 条款；商用需遵守 AIST | 10 种舞蹈；全部可被 SONIC 零样本跟踪；适合测试全身跟踪 |
| **PHC retargeted AMASS** | 约 11,000 条 | humanoid PKL/qpos | AMASS 研究许可 | 经典 humanoid 跟踪基线；PHC 提供处理脚本 |
| **Isaac Lab G1 Motion Tracking** | 6 条 | NPZ，50 Hz | Isaac Lab 许可 | walk、run、spin kick、cartwheel、speed vault、jump-and-turn；6.2 环境开箱即用 |
| **Unitree RL Gym / RL Lab** | 预训练策略 + 少量 motion | NPZ/配置 | BSD-3 / Apache-2.0 | 适合 baseline、sim2sim、部署参考，不是大规模动作库 |

### 4.2 通用人体动捕数据（需重定向）

| 数据集 | 规模 | 格式 | 许可 | 适合 |
|---|---|---|---|---|
| **AMASS** | 11,451 条 / 42 小时 / 346 人 | SMPL+H / SMPL-X | 研究非商业，商用需单独授权 | 最通用的人体动作库；GMR/PHC 支持 |
| **LAFAN1** | 77 条 / 496,672 帧 / 约 4.6 小时 | BVH，30 fps | CC BY-NC-ND 4.0 | 走、跑、跳、舞蹈、跌倒/起身、推搡/踉跄；与当前 get-up 工作最相关 |
| **100STYLE** | 400 万+ 帧 / 100 种风格 | BVH，60 fps | CC BY 4.0 | 步态风格多样性；商用最友好（需署名） |
| **CMU MoCap** | 约 2,600 组 | BVH | 免费、基本无限制 | 经典、覆盖广；需清洗和重定向 |
| **SFU MoCap** | 30 人 / 12 类动作 | BVH | 仅研究 | 走跑跳、体育、日常动作 |
| **KIT Motion-Language** | 3,911 条 / 6,278 条文本 | BVH/C3D | 研究 | 文本-动作配对 |
| **HumanML3D** | 14,616 条 / 44,970 条文本 | SMPL | 研究 | 文本-动作标准 benchmark |
| **BABEL** | 约 43 小时 / 250 人 | SMPL（基于 AMASS） | 研究 | 动作类别、时序标签 |
| **Motion-X** | 81K 序列 / 15.6M SMPL-X 姿态 | SMPL-X | 研究 | 视频重建、全身+手脸+文本 |
| **MotionMillion** | 200 万条 / 2,000 小时 | 272 维表示 | CC BY-NC-SA 4.0 | 超大规模；更适合生成模型，不是低层跟踪首选 |
| **AIST++** | 1,400 条舞蹈 | SMPL | 研究 | 舞蹈；G1 Dances 的上游 |
| **Humanoid-X** | 2,000 万+ 人形姿态 / 约 16 万条样本 | humanoid pose + text | 研究，部分因许可未公开 | 视频→人形；语言条件/通用姿态控制 |

### 4.3 重定向与训练工具链

| 工具 | 许可 | 能力 | 建议 |
|---|---|---|---|
| **GMR（General Motion Retargeting）** | MIT | SMPL-X/AMASS、LAFAN1 BVH、FBX、Xsens、Pico → 20+ 机器人，含 G1 29-DoF；CPU 实时 | 首选重定向工具 |
| **PHC** | 见仓库 | AMASS → humanoid，提供预处理数据和跟踪基线 | 备选/研究对比 |
| **ProtoMotions** | Apache-2.0 | 内置 PyRoki 重定向、AMP/MaskedMimic、G1；支持 AMASS/BONES-SEED/PHUMA/Kimodo；支持 sim2sim | 大规模跟踪/蒸馏时评估 |
| **MimicKit** | 见仓库 | 动作模仿/AMP/ASE 训练框架，支持 GMR 格式 | 算法对比时用 |
| **PHUMA PhySINK** | 见仓库 | 物理约束重定向，G1/H1-2 | 对脚滑、穿地、不可行问题更友好 |
| **GVHMR** | 见仓库 | 单目视频 → SMPL-X → GMR | 用自有视频生成动作 |
| **Mixamo** | 非开源，免费/可商用（按 Adobe 条款） | FBX 动画库 | 快速补 clip，仍需重定向 |

### 4.4 许可证决策

- 若为**研究用途**：AMASS、LAFAN1、BONES-SEED、PHUMA、Motion-X 等可按各自研究许可使用，但仍需遵守“不再分发、需署名”等条款。
- 若为**商业用途**：优先 100STYLE（CC BY 4.0）、CMU（基本无限制）、Unitree/Isaac Lab（宽松许可）；BONES-SEED 需确认是否符合 <$1M 初创条款或单独商用授权；AMASS 需 MPI 商用授权；LAFAN1 的 ND 条款对重定向派生数据需谨慎；G1 Dances 需遵守 AIST 条款。
- 所有数据集都应在实验记录中登记：名称、版本/下载日期、许可证、派生关系、使用范围。

## 5. 推荐的数据采纳顺序

### 第一批：G1 原生，验证链路（1 周内）

- Isaac Lab 六条 G1 clip：walk、run、spin kick、cartwheel、speed vault、jump-and-turn。
- G1 Dances 中挑 10–20 条简单 clip。
- 目标不是“学会动作”，而是验证数据加载、观测/动作维度、跟踪奖励、checkpoint、回放、评测。

### 第二批：补 locomotion/get-up（2–3 周）

- LAFAN1：`Walk`、`Run`、`Sprint`、`Fall and get up`、`Push and stumble`、`Push and fall`。
- 100STYLE：挑 10–20 种步态风格。
- 用 GMR 批量重定向到 G1 29-DoF；先做 20–50 条，不要全量。

### 第三批：规模化（3–4 周）

- BONES-SEED：G1 原生、技能最全，适合通用 tracker/语言条件策略。
- PHUMA：物理质量更好、偏 locomotion，适合稳定行走/跑跳。
- 先取 1K–5K 条子集，按类别、时长、动作类型过滤。

### 第四批：全量 AMASS 与生成式数据（后续）

- AMASS 全量只在流水线稳定、评测体系完备后做。
- Motion-X/MotionMillion/HumanML3D/BABEL 主要用于语言条件、生成式动作或研究，不作为低层跟踪的第一批数据。

## 6. 分阶段实施计划

### Phase 0：固定契约与评测（2–3 天）

- [x] 固定 G1 29-DoF 资产版本、关节顺序、动作/观测维度、控制频率（50 Hz）、物理频率（200 Hz）、PD 增益和限位。**已确认**：actor 154 / critic 286 / action 29；`decimation=4`、`sim.dt=0.005`、控制 50 Hz、物理 200 Hz；资产 `g1_29dof.usd`，无灵巧手。
- [x] 定义统一动作格式：root xyz + 四元数（wxyz）+ 29 关节角；明确 Z-up、米、fps。**已确认**：`g1_walk.npz` 为 400 帧、29 关节、30 刚体、50 Hz，`body_quat_w` WXYZ，`MotionLoader` 内部转 XYZW。
- [ ] 定义转换器：BONES-SEED CSV / PHUMA NPY / G1 Dances NPZ / Isaac Lab NPZ 之间互转。
- [x] 定义评测脚本：关节/刚体跟踪误差、root 误差、脚滑、跌倒率、力矩/速度峰值、成功率。**第一版已完成**：`/workspace/isaaclab/scripts/eval_g1_motion_tracking.py`；力矩/速度峰值目前是全局峰值，还需按关节拆分；foot slip 代理需用接触传感器校准。
- [x] 建立实验目录规范，禁止覆盖 V1/V9/V10/V11 产物。**已执行**：本次使用 `g1_motion_tracking_walk_smoke`、`g1_motion_tracking_walk_baseline` 独立目录。
- [x] 记录基线：用现有 `g1_walk.npz` 跑一次单 clip 跟踪，保存指标和视频。**已完成**：3,000 轮、96/96 确定性 episode 完成、`motion_end=1.0`、`error_body_pos≈0.020 m`、`error_joint_pos≈0.434 rad`；视频已生成。

**验收**：一条 clip 能完成加载、训练、回放、评估，指标可重复；格式转换无四元数/坐标系错误。

### Phase 1：开箱即用数据验证（1 周）

- [x] `g1_walk.npz`：3,000 轮、4 卡、每卡 2,048 环境；完成 96/96 确定性 episode，`motion_end=1.0`。
- [x] 其余本地 5 条 clip 的 20 轮 smoke：`g1_run`、`g1_spinkick`、`g1_speed_vault`、`g1_cartwheel`、`g1_cr7_grounded` 全部 exit 0，checkpoint `model_19.pt`。
- [ ] `g1_run.npz`、`g1_spinkick.npz`、`g1_speed_vault.npz`、`g1_cartwheel.npz`：各跑 2K–5K 轮 baseline。
- [ ] `g1_jump_and_turn.npz`：官方 6.2/6.3 资产包未发布（S3 404；目录/SHA256SUMS 只有六个 NPZ），但 `main` 的 `env_cfg.py` 和文档仍引用它；需上游补发布，或从 LAFAN1/BONES-SEED 生成派生替代并明确标注。
- [x] 替代验证：用官方 6.2 实际默认 `g1_cr7_grounded.npz`（CR7 跳跃庆祝，含跳转）跑 3,000 轮 baseline + 3 seeds 评测；从起点完成率 53–59%，仅作为跳转类动作的替代 baseline，不能替代官方 `jump_and_turn` 指标。
- [x] 派生替代：用 LAFAN1 `jumps1_subject2` 47.5–52.0 s（约 407° 转体）生成 `g1_jump_and_turn_derived.npz`（官方 NPZ schema：50 Hz、29 joints、30 bodies、WXYZ），完成 3,000 轮 baseline + 3 seeds 评测；96/96 完成，`body_pos≈0.034 m`、`joint_pos≈0.57 rad`。该文件是 LAFAN1 派生替代，非官方，且受 CC BY-NC-ND 4.0 限制，仅研究使用。
- [ ] 将 G1 Dances 的 10–20 条 NPZ 转成 Isaac Lab 格式，验证加载和回放。
- [ ] 每条 clip 记录：训练配置、checkpoint、跟踪误差、脚滑、跌倒率、视频。
- [ ] 选出 3–5 条作为后续多 clip 训练的基线。

**验收**：六条 Isaac clip 全部可加载；至少 3 条达到预设跟踪阈值；无 NaN、无维度错误；checkpoint 可回放。

### Phase 2：LAFAN1 + 100STYLE 重定向（2–3 周）

- [ ] 安装 GMR、SMPL-X、MuJoCo；确认 `unitree_g1`（29-DoF）配置可用。
- [ ] 选取 LAFAN1 的走、跑、冲刺、跌倒起身、推搡/踉跄、推倒起身片段。
- [ ] 选取 100STYLE 的 10–20 种风格（走/跑/侧移/转身）。
- [ ] 批量重定向，逐条检查：脚滑、穿地、自碰撞、关节超限、root 高度、动作时长。
- [ ] 过滤不可行动作；保留失败样本和过滤原因。
- [ ] 转换为 Isaac Lab NPZ；先单 clip 训练，再多 clip 混合训练。
- [ ] 用 held-out clip 评估泛化。

**验收**：形成 20–50 条高质量 G1 动作；至少 80% 通过质检；get-up 片段能用于起身专家训练；跟踪策略在 held-out 上不崩。

### Phase 3：BONES-SEED / PHUMA 规模化（3–4 周）

- [ ] 确认 BONES-SEED 许可证并下载 G1 CSV 子集；优先 locomotion、get-up、dance、push。
- [ ] 下载 PHUMA G1 子集；核对四元数顺序（xyzw）和 fps。
- [ ] 建立 metadata 过滤：类别、时长、身体姿态、风格、是否有道具、是否复杂动作。
- [ ] 训练多 clip tracker：自适应采样失败片段、4K 环境、30K–100K 迭代（按吞吐调整）。
- [ ] 在 100 条 held-out clip 上评估：跟踪误差、脚滑、跌倒率、力矩/速度峰值。
- [ ] 与 Phase 2 基线对比，确认规模化带来收益而不是灾难性遗忘。

**验收**：1K+ 条可用 clip；多 clip tracker 在 held-out 上优于单 clip 基线；训练稳定、可复现；显存/吞吐在 4×L20 可接受范围。

### Phase 4：组合与蒸馏（后续）

- [ ] 用 FSM/路由器组合 walk/run/get-up/track 专家，定义进入条件、超时、失败回退、接触保护。
- [ ] 评估切换延迟、切换失败率、技能退化。
- [ ] 若接口兼容，做 HOVER 式 student distillation，把多个专家合并为统一策略。
- [ ] 与 FSM 基线对比；若关键技能退化，保留专家路由。

**验收**：每条转换在多起始状态和扰动下通过；组合后关键技能成功率不低于单专家基线；有失败回放和日志。

### Phase 5：sim2real（后续）

- [ ] 做执行器、时延、摩擦、质量、质心辨识。
- [ ] 按目标硬件版本校准力矩/速度限位，加入保护逻辑。
- [ ] 从低速、平地、无扰动开始实机测试，逐步增加速度/扰动/地形。
- [ ] 记录实机失败案例和安全边界。

**验收**：通过机器人负责人定义的硬件限值和现场安全测试；仿真成功不作为实机验收替代。

## 7. 评测标准（初始建议）

具体阈值需先用 baseline 校准，以下是第一版建议：

- **数据格式**：无 NaN；四元数单位化；fps 与训练配置一致；关节顺序与 G1 29-DoF 一致；root 轨迹连续。
- **重定向质量**：脚滑 < 0.05 m/帧（按 fps 归一化）；无明显穿地；无自碰撞；关节不超限；峰值力矩/速度在资产限位内。
- **跟踪性能**：root 位置误差 < 0.15 m；关节/刚体跟踪误差 < 0.15 rad 或等价 MPJPE；脚滑和跌倒率低于 baseline。
- **鲁棒性**：held-out clip、未见起始相位、外力扰动、不同摩擦/质量下不出现灾难性失败。
- **训练稳定性**：无 NaN、无梯度爆炸、checkpoint 可回放、多次随机种子结果可复现。
- **硬件代理指标**：关节位置/速度/加速度峰值、力矩峰值、动作变化率、持续高负载时长，与目标 G1 硬件限值对照。

## 8. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 许可证不清 | 不能商用/不能分发 | 建立数据许可证台账；商用优先 100STYLE/CMU/Unitree；BONES-SEED/AMASS 单独确认 |
| 重定向质量差 | 策略学到错误参考 | GMR/PhySINK + 物理过滤 + 人工抽检；先小批量 |
| DoF/格式不匹配 | 训练直接失败或动作错乱 | 固定 29-DoF 契约；四元数 wxyz/xyzw、Z-up、fps 单元测试 |
| 数据规模大但质量低 | 训练慢、效果差 | 先 20–50 条，再 1K+；按类别/时长/物理可行性过滤 |
| 多卡吞吐不等于质量 | 资源浪费 | 先单卡/小规模验证；记录 GPU 利用率和样本吞吐 |
| 灾难性遗忘 | 新 clip 破坏旧技能 | 混合采样、保留基线 checkpoint、held-out 评估 |
| sim2real gap | 实机失败 | 单独阶段；系统辨识、执行器/时延建模、限速保护 |

## 9. 交付物

- [ ] 本计划文档：`docs/superpowers/plans/2026-12-06-g1-imitation-learning-data-plan.md`
- [ ] 数据集调研表：`docs/robotics/open-source-motion-datasets.md`
- [x] 训练观测/统计分析工具调研：`docs/robotics/robot-training-observability-tools.md`
- [ ] 数据清单：`data/manifests/g1_motion_manifest.csv`（名称、来源、许可证、fps、时长、类别、质检状态）
- [ ] 转换脚本：BONES-SEED/PHUMA/G1 Dances/Isaac Lab 格式互转
- [ ] 重定向脚本与配置：GMR / PhySINK
- [ ] 训练配置：单 clip、多 clip、不同数据规模
- [ ] 评估报告：每个阶段一份，含失败案例和视频
- [ ] checkpoint 与实验记录：按阶段独立目录，不覆盖旧实验

## 10. 参考来源

- Isaac Lab G1 Motion Tracking：https://isaac-sim.github.io/IsaacLab/main/source/how-to/train_g1_motion_tracking.html
- BONES-SEED：https://huggingface.co/datasets/bones-studio/seed ；许可：https://bones.studio/info/seed-license
- PHUMA：https://github.com/DAVIAN-Robotics/PHUMA ；数据：https://huggingface.co/datasets/DAVIAN-Robotics/PHUMA
- G1 Dances：https://huggingface.co/datasets/Kyry10/g1-dances
- AMASS：https://amass.is.tue.mpg.de/
- LAFAN1：https://github.com/ubisoft/ubisoft-laforge-animation-dataset
- 100STYLE：https://ianxmason.com/100style ；Zenodo：https://zenodo.org/records/8127870
- CMU MoCap：http://mocap.cs.cmu.edu/
- SFU MoCap：https://mocap.cs.sfu.ca/
- HumanML3D：https://github.com/EricGuo5513/HumanML3D
- BABEL：https://babel.is.tue.mpg.de/
- Motion-X：https://motion-x-dataset.github.io/
- MotionMillion：https://huggingface.co/datasets/InternRobotics/MotionMillion
- AIST++：https://google.github.io/aistplusplus_dataset/
- GMR：https://github.com/YanjieZe/GMR
- PHC：https://github.com/ZhengyiLuo/PHC
- ProtoMotions：https://github.com/NVlabs/ProtoMotions
- MimicKit：https://github.com/xbpeng/MimicKit
- SONIC：https://arxiv.org/abs/2511.07820
- HOVER：https://arxiv.org/abs/2410.21229
- AMP：https://arxiv.org/abs/2104.02180
- ASE：https://arxiv.org/abs/2205.01906
- MaskedMimic：https://arxiv.org/abs/2409.14393
- FastSAC：https://arxiv.org/abs/2512.01996
- BFM Survey：https://arxiv.org/abs/2506.20487
- GMP：https://arxiv.org/abs/2503.09015

## 11. 提交到 main 的步骤（待执行模式）

```bash
git checkout main
git add docs/superpowers/plans/2026-12-06-g1-imitation-learning-data-plan.md
git commit -m "docs: add G1 imitation learning data plan"
git push origin main
```

注意：当前仓库还有未跟踪的 `artifacts/`、`docs/robotics/`、`docs/superpowers/`。提交时只添加本计划文件，避免把无关产物一起带入 main；如需一并提交调研表或历史计划，请单独确认。