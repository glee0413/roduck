# 机器人训练观测与统计分析工具调研

- 调研日期：2026-12-07
- 适用对象：G1 / Isaac Lab / RSL-RL PPO / 多 GPU 训练与 motion tracking 评测
- 目标：为后续训练建立一套开源、可自托管、能同时观察“训练曲线、逐关节时序、3D 动作、接触/力矩、视频、实验管理、统计检验”的工具链。

## 1. 需求分层

机器人训练观测和普通 ML 训练不同，至少要覆盖七层：

1. **训练曲线**：reward、loss、KL、episode length、成功率、终止原因、课程阶段。
2. **逐关节时序**：29 个关节的位置/速度/加速度/力矩/目标值，力矩和速度限位利用率。
3. **3D 动作与接触**：root/body 轨迹、足底接触、外力、self-collision、相机画面。
4. **视频回放**：单 episode 回放、失败案例、不同 checkpoint 对比。
5. **实验管理**：配置、种子、checkpoint、数据集版本、代码版本、可复现运行。
6. **统计分析**：多 seed / 多 clip 的置信区间、显著性、分布漂移、失败模式。
7. **系统遥测**：GPU 利用率/显存/功耗、吞吐、CPU/内存、训练进程健康度。

## 2. 推荐工具矩阵

| 类别 | 工具 | 许可证 | 主要能力 | 对本项目的定位 |
|---|---|---|---|---|
| 训练曲线 | **TensorBoard** | Apache-2.0 | scalar/histogram/image，Isaac Lab 已默认输出 `events.out.tfevents` | 保留为最低成本基线 |
| 实验管理 | **Aim** | Apache-2.0 | 高速 UI、run 对比、参数查询、指标/图像/分布 | 推荐作为主实验面板 |
| 实验管理 | **MLflow** | Apache-2.0 | 工业标准、tracking + model registry + artifacts | 需要模型登记/团队协作时用 |
| 实验管理 | **ClearML** | Apache-2.0 | tracking + 远程执行 + 数据版本 + 调度 | 需要“提交任务到 GPU 队列”时用 |
| 实验管理 | Weights & Biases | 商业（客户端开源） | UI 成熟、生态好 | 可用但不满足“完全开源自托管” |
| 时序分析 | **PlotJuggler 4** | MPL-2.0 | CSV/MCAP/Parquet/ROS 2、百万点、变换/滤波/FFT、3D/URDF、视频 | 推荐做逐关节力矩/速度曲线 |
| 多模态 3D | **Rerun** | MIT / Apache-2.0 | 3D transform、joint state、time series、图像、点云、MCAP、dataframe/SQL | **首选开源机器人可视化** |
| 多模态 3D | Foxglove Studio 1.x | MPL-2.0 | MCAP/ROS bag、3D/Plot/Image 面板 | 仅作为 legacy/ROS 2 兼容选项；1.x 已冻结 |
| 日志格式 | **MCAP** | MIT | 自描述、可索引、ROS 2 默认 bag 格式 | 推荐作为跨工具日志容器 |
| ROS 可视化 | RViz2 / rqt_plot | BSD-3 / BSD | ROS 2 原生 3D/曲线 | 有 ROS 2 栈时使用 |
| 轻量 3D | Meshcat | MIT | 浏览器 3D、轨迹/姿态 | 快速调试小场景 |
| 运动学 | Pinocchio | BSD-2 | FK/IK/动力学、轨迹分析 | 做参考动作与跟踪误差分析 |
| 遥测面板 | **Grafana + Prometheus** | AGPL-3.0 / Apache-2.0 | 长时序、告警、GPU/系统指标 | 长跑训练/集群监控 |
| GPU 监控 | DCGM Exporter / nvitop | Apache-2.0 | GPU 利用率、显存、功耗、温度 | 配合 Grafana 或终端 |
| 性能剖析 | torch.profiler / Nsight Systems | BSD-3 / 商业免费 | kernel、CPU/GPU 时间线、瓶颈 | 训练吞吐优化 |
| 超参搜索 | Optuna | MIT | TPE/CMA-ES、剪枝、可视化 | 奖励/PPO/课程参数搜索 |
| 分布式调度 | Ray Tune | Apache-2.0 | 大规模并行搜索、调度 | 多实验并行时用 |
| 数据/实验版本 | DVC / LakeFS | Apache-2.0 | 数据、模型、pipeline 版本 | 动作数据和 checkpoint 版本化 |
| 数据质量 | Great Expectations / pandera | Apache-2.0 / MIT | schema、分布、缺失、异常检查 | 动作数据/评测 JSON 质检 |
| 统计检验 | SciPy / statsmodels / seaborn | BSD-3 | 检验、回归、混合效应、可视化 | 多 seed/多 clip 统计 |
| 漂移监控 | Evidently / WhyLogs | Apache-2.0 | 分布漂移、数据质量报告 | sim2real/新数据集监控 |
| 自定义报告 | Streamlit / Dash / Plotly | Apache-2.0 / MIT / MIT | 交互式报告、图表 | 周报/阶段评审 |

## 3. 对本项目的推荐组合

### 3.1 最小可用组合（现在就能上）

```text
TensorBoard（已有）
+ eval_g1_motion_tracking.py（已输出逐关节 JSON）
+ pandas / polars + matplotlib / seaborn
+ PlotJuggler 4（逐关节力矩/速度曲线）
```

用途：继续当前的训练和评测，不改变训练栈；把每次评测的 JSON 转成 CSV/Parquet，用 PlotJuggler 看关节曲线和限位。

### 3.2 推荐主组合（下一阶段）

```text
训练：TensorBoard + Aim（或 MLflow）
评测：eval JSON -> Parquet -> PlotJuggler / Rerun
3D：Rerun（joint state、root/body transform、contact、camera、video）
日志：MCAP（可选，便于 Foxglove/PlotJuggler/Rerun 互通）
版本：DVC（动作数据 + checkpoint + 评测产物）
统计：SciPy/statsmodels + seaborn
遥测：Grafana + Prometheus + DCGM Exporter
```

理由：

- **Rerun** 最适合“时间对齐的多模态机器人数据”：同一时间轴上放 3D 姿态、关节曲线、接触、相机画面；支持 headless、浏览器、Jupyter，且可把记录导出为 dataframe/SQL 做后续统计。
- **PlotJuggler 4** 对逐关节高频时序最顺手，支持 CSV/MCAP/Parquet/ROS 2，能处理百万点，适合看力矩/速度限位、FFT、滤波和多次 run 对比。
- **Aim** 的 UI 在数千 run 的比较上比 TensorBoard 更舒服，支持按参数查询；**MLflow** 更适合需要 model registry 和团队协作的场景。
- **DVC** 解决“动作数据/checkpoint/评测 JSON 到底对应哪次实验”的复现问题。

## 4. 具体落地方案

### 4.1 训练曲线与实验管理

- 保留 Isaac Lab 的 TensorBoard 输出；每个实验目录已有 `events.out.tfevents`。
- 在训练脚本中增加可选的 Aim/MLflow logger：
  - 记录 `reward/*`、`loss/*`、`metrics/motion/*`、`Episode_Termination/*`。
  - 记录 `env.commands.motion.motion_file`、seed、GPU 数、环境数、代码 commit。
  - 记录逐关节峰值力矩/速度（每 N 轮或每个 checkpoint）。
- 用 DVC 或 LakeFS 管理动作数据、checkpoint 和评测 JSON 的版本。

### 4.2 逐关节时序与限位分析

当前 `eval_g1_motion_tracking.py` 已输出：

```text
joint_names
effort_limits_nm
velocity_limits_radps
peak_torque_mean/max_nm_per_joint
peak_velocity_mean/max_radps_per_joint
peak_acc_mean/max_radps2_per_joint
torque_utilization_mean/max_per_joint
velocity_utilization_mean/max_per_joint
torque_exceed_env_joint_count
velocity_exceed_env_joint_count
```

建议：

1. 每次评测把 JSON 转成 Parquet/CSV（pandas/polars）。
2. 用 PlotJuggler 加载 CSV/MCAP，按关节分组画 torque/velocity/acceleration 曲线。
3. 在报告里固定输出“Top-10 利用率关节”和“饱和/超限关节”。
4. 实机候选门槛建议：`max(torque_utilization, velocity_utilization) < 0.8`；力矩 `util=1.000` 表示执行器饱和，不是还有余量。

### 4.3 3D 动作、接触与视频

推荐用 Rerun 记录以下实体（每个 episode 一条 recording）：

```text
world/robot/root             Transform3D
world/robot/<body>           Transform3D（30 个刚体）
world/robot/joints/pos       Scalars（29 维，按时间）
world/robot/joints/vel       Scalars
world/robot/joints/torque    Scalars
world/robot/joints/limit     Scalars（限位线/利用率）
world/contacts/feet          Points3D / Scalars（接触力/接触状态）
world/camera/rgb             Image
world/reference/root         Transform3D（参考动作）
world/reference/<body>       Transform3D
metrics/reward               Scalars
metrics/tracking_error       Scalars
```

时间轴建议同时记录 `sim_time`、`episode_step`、`wall_time`，便于和训练日志对齐。Rerun 支持 MCAP 导入和 dataframe/SQL 查询，适合做“失败前 2 秒发生了什么”的回放分析。

### 4.4 长跑/集群遥测

- Prometheus + Grafana + DCGM Exporter：GPU 利用率、显存、功耗、温度、训练进程存活。
- `nvitop`/`gpustat`：终端快速检查。
- `torch.profiler` / Nsight Systems：定位采样、物理步、PPO 更新、数据加载的瓶颈。
- 训练脚本输出结构化 JSON 日志（每 N 轮），由 Prometheus exporter 或 Grafana Agent 采集。

### 4.5 统计分析

建议把“单次最好结果”改成“多 seed / 多 clip 的分布”：

- 每个技能至少 3–5 个 seed，每个 seed 至少 32–96 个 episode。
- 报告均值、标准差、95% bootstrap 置信区间、失败类型分布。
- 用 `statsmodels` 的混合效应模型分析 `seed`、`clip`、`checkpoint`、`terrain` 对成功率/跟踪误差的影响。
- 用 `scipy.stats` 做配对/非配对检验；用 `seaborn` 画分布/箱线/小提琴图。
- 用 `Evidently`/`WhyLogs` 检查新数据（新动作库、新机器人）与训练分布的漂移。
- 用 `Great Expectations`/`pandera` 检查动作数据 schema（fps、关节顺序、四元数、NaN、限位）。

### 4.6 数据与实验版本

- DVC：动作 CSV/NPZ、checkpoint、评测 JSON、视频的版本化；每个实验记录 DVC hash。
- LakeFS：如果数据量到 TB 级，用对象存储上的分支/提交管理。
- 每个实验目录至少记录：代码 commit、容器镜像、资产 hash、motion file hash、seed、GPU 数、环境数、训练命令。

## 5. Rerun vs Foxglove vs PlotJuggler

| 维度 | Rerun | Foxglove Studio 1.x | PlotJuggler 4 |
|---|---|---|---|
| 开源状态 | MIT/Apache-2.0，活跃 | MPL-2.0，1.x 已冻结（2024-02） | MPL-2.0，活跃 |
| 3D 姿态/transform | 强 | 强 | 中（URDF/3D markers） |
| 高频时序 | 强（time series view） | 中 | **最强** |
| 图像/视频 | 强 | 强 | 强 |
| MCAP | 支持 | 原生 | 支持 |
| ROS 2 | 可导入 MCAP/ROS 数据 | 原生 | 原生 |
| 查询/导出 | dataframe/SQL | 有限 | 有限（CSV/Parquet） |
| 适合 | 训练/回放/多模态分析 | ROS 2 legacy 可视化 | 逐关节时序/限位/FFT |

结论：**Rerun 作为主 3D/多模态工具，PlotJuggler 作为主时序工具，Foxglove Studio 1.x 仅作为 legacy/ROS 2 兼容备选。** 当前 Foxglove 2.x 已闭源，但 MCAP 仍是开源格式。

## 6. 实验管理工具对比

| 工具 | 许可证 | 优势 | 局限 | 建议 |
|---|---|---|---|---|
| TensorBoard | Apache-2.0 | 零成本、Isaac Lab 已集成 | 多 run 对比/查询弱 | 保留 |
| Aim | Apache-2.0 | UI 快、run 对比、参数查询 | 社区较小、需自托管 | **推荐主面板** |
| MLflow | Apache-2.0 | 生态最大、model registry | UI 较旧、无原生数据版本 | 需要模型登记时用 |
| ClearML | Apache-2.0 | tracking + 远程执行 + 数据版本 | 部署重、UI 一般 | 需要 GPU 队列时用 |
| W&B | 商业 | UI/生态最好 | 非完全开源自托管 | 可选，不作为唯一依赖 |

## 7. 统计分析工具对比

| 工具 | 许可证 | 用途 |
|---|---|---|
| pandas / polars / duckdb | BSD-3 / MIT / MIT | 评测 JSON/Parquet 的清洗、聚合、SQL 查询 |
| SciPy | BSD-3 | 检验、分布、bootstrap |
| statsmodels | BSD-3 | 回归、混合效应、方差分析 |
| seaborn / matplotlib / plotly | BSD-3 / PSF / MIT | 论文/报告图表 |
| Evidently / WhyLogs | Apache-2.0 | 数据漂移、数据质量 |
| Great Expectations / pandera | Apache-2.0 / MIT | 动作数据/评测 schema 检查 |
| Optuna / Ray Tune | MIT / Apache-2.0 | 超参/奖励/课程搜索 |

## 8. 建议的下一步

1. **短期**：把逐关节 JSON 转成 Parquet，接入 PlotJuggler；固定输出 Top-10 利用率/饱和/超限表。
2. **短期**：为 `eval_g1_motion_tracking.py` 增加 Rerun 输出（3D transform + joint torque/velocity + contact + camera）。
3. **中期**：训练脚本增加 Aim 或 MLflow logger；每个 checkpoint 记录逐关节限位摘要。
4. **中期**：用 DVC 管理动作数据/checkpoint/评测 JSON，建立实验 manifest。
5. **中期**：Grafana + Prometheus + DCGM 监控长跑训练和多卡利用率。
6. **长期**：多 seed/多 clip 统计报告（bootstrap CI + 混合效应模型），把“单次成功”变成“分布上的可信结论”。

## 9. 参考来源

- Rerun：https://github.com/rerun-io/rerun ；文档：https://rerun.io/docs
- MCAP：https://github.com/foxglove/mcap ；https://mcap.dev
- Foxglove Studio 1.x：https://github.com/foxglove/studio ；Foxglove 2.x 闭源说明：https://foxglove.dev/blog/foxglove-2-0-unifying-robotics-observability
- PlotJuggler：https://github.com/PlotJuggler/PlotJuggler ；https://plotjuggler.io
- TensorBoard：https://www.tensorflow.org/tensorboard
- Aim：https://github.com/aimhubio/aim
- MLflow：https://mlflow.org
- ClearML：https://clear.ml
- Optuna：https://optuna.org
- Ray Tune：https://docs.ray.io/en/latest/tune/index.html
- DVC：https://dvc.org
- LakeFS：https://lakefs.io
- Grafana：https://grafana.com
- Prometheus：https://prometheus.io
- DCGM Exporter：https://github.com/NVIDIA/dcgm-exporter
- nvitop：https://github.com/XuehaiPan/nvitop
- Nsight Systems：https://developer.nvidia.com/nsight-systems
- torch.profiler：https://pytorch.org/docs/stable/profiler.html
- SciPy：https://scipy.org
- statsmodels：https://www.statsmodels.org
- seaborn：https://seaborn.pydata.org
- Evidently：https://www.evidentlyai.com
- Great Expectations：https://greatexpectations.io
- pandera：https://pandera.readthedocs.io
- Pinocchio：https://github.com/stack-of-tasks/pinocchio
- Meshcat：https://github.com/meshcat-dev/meshcat
- RViz2：https://github.com/ros2/rviz
- rosbag2：https://github.com/ros2/rosbag2