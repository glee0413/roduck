# G1 模仿学习执行记录

- 执行日期：2026-12-06
- 执行人：OpenCode agent（inline execution）
- 关联计划：`docs/superpowers/plans/2026-12-06-g1-imitation-learning-data-plan.md`
- 目标：按计划完成 Phase 0/1 的最小闭环——环境自检、`Isaac-Motion-Tracking-G1` smoke、`g1_walk.npz` 单 clip baseline、评测准备，并完整记录训练方案、环境修改、命令和执行效果。

## 1. 环境基线

### 1.1 主机与 GPU

```text
host: adas-NF5280-M7-A0-R0-00
GPU: 4 × NVIDIA L20, 46,068 MiB each
start state: 4 MiB used per GPU, idle
```

### 1.2 容器与运行时

```text
container: isaaclab_g1_nohands_getup_v1_sim62
Isaac Lab: 3.1.0
source commit: ed56359bbd95f892c93860559fc74c7dead41e90
venv: /workspace/isaaclab/.venv
python: /workspace/isaaclab/.venv/bin/python (3.12)
torch.cuda.is_available(): True
torch.cuda.device_count(): 4
```

容器挂载：

```text
/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/g1_nohands_getup_v1/logs -> /workspace/isaaclab/logs
/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/g1_nohands_getup_v1/data -> /workspace/isaaclab/data_storage
/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/g1_nohands_getup_v1/cache_uv -> /workspace/isaaclab/.cache/uv
/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/g1_nohands_getup_v1/cache_warp -> /workspace/isaaclab/.cache/warp
/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/g1_nohands_getup_v1/tools -> /workspace/tools
/home/gaoliang/conspace/robot/assets -> /workspace/assets
/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/g1_nohands_getup_v1/isaaclab_main -> /workspace/isaaclab
```

### 1.3 环境修改

本次执行**没有修改 Isaac Lab 源码、任务配置、机器人资产或容器配置**。只新增了以下可复现脚本/评测工具：

```text
/workspace/isaaclab/scripts/run_g1_motion_tracking_walk_smoke.sh
/workspace/isaaclab/scripts/run_g1_motion_tracking_walk_baseline.sh
/workspace/isaaclab/scripts/run_g1_motion_tracking_all_clips_smoke.sh
/workspace/isaaclab/scripts/eval_g1_motion_tracking.py
```

`eval_g1_motion_tracking.py` 在调试中做了两处修正：

1. `create_isaaclab_env(..., convert_marl_to_single_agent=False)`：匹配当前 3.1.0 API。
2. `@torch.inference_mode()` 包裹主函数：避免 reward manager 的 `out=` 与 policy 输出 grad 冲突。

代理变量只在训练 shell 内设置，未写入容器全局配置：

```bash
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
```

但实测该 6.2 容器内 `127.0.0.1:7890` 连接被拒绝，直接 DNS 也不可用；本次训练使用本地已缓存资产，不需要联网。需要下载新动作文件时，必须先恢复可用的代理/网络。

## 2. Step 1：任务与数据自检

### 2.1 命令

```bash
podman exec -i isaaclab_g1_nohands_getup_v1_sim62 bash -s <<'EOF'
cd /workspace/isaaclab
grep -R -n "Isaac-Motion-Tracking-G1" source/isaaclab_tasks --include="*.py" | head -20
ls -lh /workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/
/workspace/isaaclab/.venv/bin/python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'
EOF
```

### 2.2 结果

任务注册存在：

```text
source/isaaclab_tasks/isaaclab_tasks/core/motion_tracking/config/g1/__init__.py:13:
id="Isaac-Motion-Tracking-G1"
```

同时存在 `NoHands`、`NoHands-V2` 到 `NoHands-V14` 等独立任务。本次使用官方通用任务 `Isaac-Motion-Tracking-G1`，不使用 V10–V15 的起身任务，避免影响已有实验。

动作文件：

```text
g1_cartwheel.npz       306K
g1_cr7_grounded.npz    354K
g1_run.npz             554K
g1_speed_vault.npz     240K
g1_spinkick.npz        582K
g1_walk.npz            566K
manifest.yaml          2.9K
```

`g1_walk.npz` 结构：

```text
keys: joint_names, body_names, fps, joint_pos, joint_vel,
      body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w
joint_pos: (400, 29) float32
body_pos_w: (400, 30, 3) float32
body_quat_w: (400, 30, 4) float32
fps: 50
```

`manifest.yaml` 记录：29-DoF G1、无灵巧手、50 Hz、`body_quat_w` 为 WXYZ、`joint_pos` 单位 rad。`MotionLoader` 内部会把 WXYZ 转成 Isaac Lab 的 XYZW，因此数据格式匹配。

### 2.3 结论

- 任务注册：通过。
- 动作文件：通过。
- GPU：4 × L20，通过。
- 数据格式：通过。
- 未发现需要修改环境的前提条件。

## 3. Step 2：20 轮 smoke

### 3.1 首次尝试与失败

首次脚本使用了 `--headless`：

```bash
/workspace/isaaclab/.venv/bin/python scripts/reinforcement_learning/train.py \
  --rl_library rsl_rl \
  --task Isaac-Motion-Tracking-G1 \
  --num_envs 128 \
  --max_iterations 20 \
  --headless \
  --experiment_name g1_motion_tracking_walk_smoke \
  env.commands.motion.motion_file=/workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_walk.npz
```

结果：

```text
train.py: error: unrecognized arguments: --headless
```

原因：该 3.1.0 统一 CLI 的 `train.py` 没有注册 `--headless`；容器本身以无头模式运行。失败日志保留在：

```text
/workspace/isaaclab/logs/manual_g1_motion_tracking_walk_smoke_2026-12-06_09-02-08.log
```

### 3.2 修正后命令

```bash
cd /workspace/isaaclab
/workspace/isaaclab/.venv/bin/python scripts/reinforcement_learning/train.py \
  --rl_library rsl_rl \
  --task Isaac-Motion-Tracking-G1 \
  --num_envs 128 \
  --max_iterations 20 \
  --experiment_name g1_motion_tracking_walk_smoke \
  env.commands.motion.motion_file=/workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_walk.npz
```

### 3.3 结果

```text
run dir: /workspace/isaaclab/logs/rsl_rl/g1_motion_tracking_walk_smoke/2026-12-06_09-03-03/
task: Isaac-Motion-Tracking-G1
num_envs: 128
max_iterations: 20
total steps: 61,440
steps/s: 6,964
training time: 14.96 s
checkpoint: model_0.pt, model_19.pt (6.5 MB each)
params: params/agent.yaml, params/env.yaml
```

末轮指标（随机策略，只用于验证链路，不代表学会行走）：

```text
Mean reward: 0.37
Mean episode length: 23.13
Metrics/motion/error_anchor_pos: 0.2817
Metrics/motion/error_anchor_rot: 1.0587
Metrics/motion/error_body_pos: 0.2424
Metrics/motion/error_body_rot: 0.8014
Metrics/motion/error_joint_pos: 1.6546
Episode_Termination/ee_body_pos: 0.8011
Episode_Termination/motion_end: 0.0785
```

`params/env.yaml` 确认：

```yaml
motion_file: /workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_walk.npz
```

### 3.4 结论

Step 2 通过：任务、动作加载、观测/动作维度、PPO 更新、checkpoint、参数快照都正常。末轮 `ee_body_pos` 终止率高是因为策略只训练了 20 轮，属于预期。

## 4. Step 3：4 卡 3,000 轮 baseline

### 4.1 执行裁决

计划原始建议是“单卡 2K–5K 轮”。按 smoke 的吞吐估算，单卡 2,048 环境 × 3,000 轮约需 7 小时；为在合理时间内得到第一版 baseline，改用项目已验证的 4 卡启动器，每卡 2,048 环境，总并行 8,192 环境。该裁决的成本是：本次不是单卡 scaling 基准；收益是约 31 分钟即可得到可比较的 tracking baseline。

### 4.2 启动脚本

`/workspace/isaaclab/scripts/run_g1_motion_tracking_walk_baseline.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /workspace/isaaclab
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
RUN_TS=${RUN_TS:-$(date -u +%Y-%m-%d_%H-%M-%S)}
NUM_ENVS=${NUM_ENVS:-2048}
MAX_ITERATIONS=${MAX_ITERATIONS:-3000}
RUN_NAME=${RUN_NAME:-walk_4gpu_2048env}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-g1_motion_tracking_walk_baseline}
LOG=${LOG:-/workspace/isaaclab/logs/manual_g1_motion_tracking_walk_baseline_${RUN_TS}.log}
echo "RUN_TS=${RUN_TS}" | tee "$LOG"
echo "CMD: multigpu.py --task Isaac-Motion-Tracking-G1 --num_envs ${NUM_ENVS} --max_iterations ${MAX_ITERATIONS} --experiment_name ${EXPERIMENT_NAME} --run_name ${RUN_NAME} env.commands.motion.motion_file=/workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_walk.npz" | tee -a "$LOG"
set -o pipefail
/workspace/isaaclab/.venv/bin/python -m torch.distributed.run \
  --nproc_per_node 4 --local_ranks_filter 0 \
  /workspace/isaaclab/source/isaaclab_rl/isaaclab_rl/entrypoints/multigpu.py \
  --rl_library rsl_rl --task Isaac-Motion-Tracking-G1 \
  --num_envs "$NUM_ENVS" --max_iterations "$MAX_ITERATIONS" \
  --experiment_name "$EXPERIMENT_NAME" --run_name "$RUN_NAME" \
  --run_timestamp "$RUN_TS" --distributed \
  env.commands.motion.motion_file=/workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_walk.npz \
  2>&1 | tee -a "$LOG"
```

启动命令：

```bash
cd /workspace/isaaclab
nohup bash /workspace/isaaclab/scripts/run_g1_motion_tracking_walk_baseline.sh \
  > /workspace/isaaclab/logs/wrapper_g1_motion_tracking_walk_baseline.log 2>&1 &
```

### 4.3 训练配置

```text
task: Isaac-Motion-Tracking-G1
motion: /workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_walk.npz
algorithm: RSL-RL PPO
GPUs: 4
num_envs: 2048 per GPU (8192 total)
max_iterations: 3000
num_steps_per_env: 24
control rate: 50 Hz
physics rate: 200 Hz (decimation 4, sim.dt 0.005)
episode_length_s: 10.0
actor/critic hidden dims: 512 / 256 / 128
learning rate: 1e-3, adaptive
save_interval: 500
```

### 4.4 训练结果（已完成）

```text
start: 2026-12-06 09:04:22 UTC
iterations: 3000/3000
training time: 1847.63 s (30.8 min)
throughput: 319,484 steps/s
iteration time: ~0.62 s
GPU: 4 × L20, ~53–60% utilization, ~3,075 MiB per GPU, 145–166 W
```

末轮（iteration 2999）指标：

```text
Mean reward: 16.94
Mean episode length: 199.43
Metrics/motion/error_anchor_pos: 0.1962
Metrics/motion/error_anchor_rot: 0.0498
Metrics/motion/error_body_pos: 0.0168
Metrics/motion/error_body_rot: 0.0677
Metrics/motion/error_joint_pos: 0.2959
Episode_Termination/time_out: 0.0000
Episode_Termination/motion_end: 1.0000
Episode_Termination/anchor_pos: 0.0000
Episode_Termination/anchor_ori: 0.0000
Episode_Termination/ee_body_pos: 0.0000
```

训练使用 adaptive sampling，episode 从 clip 的随机相位开始，因此平均 episode 长度约 200 步（4 s）是“剩余 clip 长度”，不是完整 8 s。`motion_end=1.0` 表示所有 episode 都到达了 clip 末尾，而不是跌倒或跟踪失败。

### 4.5 确定性评测（sampling_mode=start）

评测脚本：`/workspace/isaaclab/scripts/eval_g1_motion_tracking.py`

配置：32 环境 × 3 seeds（42 / 123 / 2026），`sampling_mode=start`，每个环境跑完整 clip，使用训练环境配置（`--train_env_cfg`）。

| 指标 | seed 42 | seed 123 | seed 2026 |
|---|---:|---:|---:|
| 完成 episode | 32/32 | 32/32 | 32/32 |
| mean reward | 36.66 | 36.99 | 36.52 |
| mean duration (s) | 8.000 | 8.000 | 8.000 |
| `motion_end` | 1.000 | 1.000 | 1.000 |
| `anchor_pos` (m) | 0.1910 | 0.1622 | 0.2026 |
| `anchor_rot` (rad) | 0.0449 | 0.0452 | 0.0456 |
| `body_pos` (m) | 0.0202 | 0.0202 | 0.0203 |
| `body_rot` (rad) | 0.0788 | 0.0785 | 0.0792 |
| `joint_pos` (rad) | 0.4343 | 0.4315 | 0.4346 |
| `joint_vel` (rad/s) | 2.99 | 2.92 | 2.99 |
| foot slip proxy (m/s) | 0.416 | 0.413 | 0.418 |
| torque peak mean (Nm) | 84.49 | 74.55 | 77.64 |
| joint velocity peak mean (rad/s) | 11.64 | 10.88 | 11.31 |

观察：

- **完成率**：96/96 episode 完成 8 秒 walk clip，`motion_end=1.0`，没有 `anchor_pos`、`anchor_ori`、`ee_body_pos` 失败。
- **body tracking**：`body_pos` 约 2 cm，`body_rot` 约 0.079 rad，说明身体/末端整体跟随较好。
- **joint tracking**：`joint_pos` 约 0.43 rad，仍有明显提升空间；这也是后续需要重点看的指标。
- **root/anchor**：`anchor_pos` 约 0.16–0.20 m，说明根节点/锚点存在累积漂移；后续可加大 anchor 奖励或检查参考根轨迹。
- **foot slip proxy**：约 0.41 m/s，当前代理用“足部高度 < 8 cm”判定接触，不是接触传感器，数值偏高，需后续用真实接触力校准。
- **执行器代理**：峰值力矩均值 74–85 Nm，峰值关节速度 10.9–11.6 rad/s；需要后续按关节拆分，和 G1 各关节限位逐项对照。

### 4.6 回放视频

```text
path: /workspace/isaaclab/logs/rsl_rl/g1_motion_tracking_walk_baseline/2026-12-06_09-04-22_walk_4gpu_2048env/videos/play/clip_model_2999_0000.mp4
frames: 500
duration: 10 s
num_envs: 1
seed: 42
sampling_mode: start
```

回放命令（注意：`play.py` 同样不接受 `--headless`，容器默认无头运行）：

```bash
cd /workspace/isaaclab
/workspace/isaaclab/.venv/bin/python scripts/reinforcement_learning/play.py \
  --rl_library rsl_rl \
  --task Isaac-Motion-Tracking-G1 \
  --checkpoint /workspace/isaaclab/logs/rsl_rl/g1_motion_tracking_walk_baseline/2026-12-06_09-04-22_walk_4gpu_2048env/model_2999.pt \
  --num_envs 1 --seed 42 --video --video_length 500 \
  env.commands.motion.motion_file=/workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_walk.npz \
  env.commands.motion.sampling_mode=start
```

### 4.7 Step 3/4 结论

- 3,000 轮 baseline 已完成，checkpoint `model_2999.pt` 可作为后续多 clip 训练的对照。
- 确定性评测 96/96 完成，body tracking 很好，joint tracking 中等，anchor 漂移和 foot slip 是下一步重点。
- 评测脚本已可复用：支持指定 checkpoint、motion file、seed、环境数，输出 JSON。
- 下一步应扩到 `g1_run.npz`、`g1_spinkick.npz`、`g1_cartwheel.npz`、`g1_jump_and_turn.npz`，再进入 LAFAN1 + GMR。

### 4.8 其余 Isaac clip 的 20 轮 smoke

为确认本地动作文件都能被 `Isaac-Motion-Tracking-G1` 正确加载，对其余 clip 各跑 20 轮、128 环境 smoke：

| clip | 结果 | run dir | checkpoint |
|---|---|---|---|
| `g1_run.npz` | exit 0 | `.../g1_motion_tracking_g1_run_smoke/2026-12-06_09-42-36/` | `model_19.pt` |
| `g1_spinkick.npz` | exit 0 | `.../g1_motion_tracking_g1_spinkick_smoke/2026-12-06_09-43-01/` | `model_19.pt` |
| `g1_speed_vault.npz` | exit 0 | `.../g1_motion_tracking_g1_speed_vault_smoke/2026-12-06_09-43-28/` | `model_19.pt` |
| `g1_cartwheel.npz` | exit 0 | `.../g1_motion_tracking_g1_cartwheel_smoke/2026-12-06_09-43-54/` | `model_19.pt` |
| `g1_cr7_grounded.npz` | exit 0 | `.../g1_motion_tracking_g1_cr7_grounded_smoke/2026-12-06_09-45-07/` | `model_19.pt` |
| `g1_jump_and_turn.npz` | exit 1 | `.../g1_motion_tracking_g1_jump_and_turn_smoke/2026-12-06_09-44-21/` | 无（环境创建失败） |

**缺失项发现**：`g1_jump_and_turn.npz` 不在本地资产目录，`manifest.yaml` 也没有列出该文件。官方文档把它列为默认 clip，但当前本地资产集只包含 `spinkick / walk / run / cartwheel / speed_vault / cr7_grounded`。

使用本地 `http://127.0.0.1:7890` 代理进一步核查：

```text
GET .../Motions/G1/v1/g1_walk.npz             -> 200, 579459 bytes
GET .../Motions/G1/v1/g1_jump_and_turn.npz    -> 404
GET .../Motions/G1/v1/g1_jump_and_turn.NPZ    -> 404
GET .../Motions/G1/v1/g1_jump_turn.npz        -> 404
```

列出官方 S3 目录 `Assets/Isaac/6.2/Isaac/IsaacLab/Motions/G1/`，只有 8 个对象：

```text
v1/README.txt
v1/SHA256SUMS
v1/g1_cartwheel.npz
v1/g1_cr7_grounded.npz
v1/g1_run.npz
v1/g1_speed_vault.npz
v1/g1_spinkick.npz
v1/g1_walk.npz
```

6.3 目录内容相同。官方 `README.txt` 明确写的是 “Upload the six NPZ files”，并列出六条：`g1_cartwheel`、`g1_cr7_grounded`、`g1_run`、`g1_speed_vault`、`g1_spinkick`、`g1_walk`；`SHA256SUMS` 也只有这六个 NPZ。

同时，GitHub `main` 分支的 `config/g1/env_cfg.py` 仍然把默认 `motion_file` 指向 `g1_jump_and_turn.npz`，文档表格也列出该文件。这说明是**上游代码/文档与实际发布资产不一致**：代码引用了尚未上传的 NPZ，不是代理或网络问题。

按用户建议建立反向隧道后，在 lh202 上再次验证：

```bash
# 本地执行
ssh -R 7890:127.0.0.1:7890 -N -f -o ExitOnForwardFailure=yes lh202

# lh202 上执行
curl -x http://127.0.0.1:7890 .../g1_walk.npz
# -> 200, 579459 bytes
curl -x http://127.0.0.1:7890 .../g1_jump_and_turn.npz
# -> 404, 337 bytes
```

反向隧道工作正常，证明 lh202 侧也能访问代理；404 是资产不存在。验证后已停止隧道。

因此本次用本地已有的 `g1_cr7_grounded.npz` 作为第六条本地 clip 完成 smoke。当前有两条可行路线：

1. **使用官方 6.2 实际默认**：`g1_cr7_grounded.npz`（本地任务配置的真实默认），已 smoke 通过。
2. **生成替代的 jump-and-turn**：从 LAFAN1 / BONES-SEED 等来源取一个跳转动作，按官方 NPZ schema（29 joints、30 bodies、50 Hz、WXYZ）转换，并明确标注为“派生替代”，不能称为官方 `g1_jump_and_turn.npz`。

**结论**：本地 6 条 clip（walk、run、spinkick、speed_vault、cartwheel、cr7_grounded）全部可加载并完成 20 轮训练；官方 `jump_and_turn` 在 6.2/6.3 资产包中未发布，属于上游资产缺失。

### 4.9 官方 6.2 替代：`g1_cr7_grounded.npz` baseline

由于官方 `g1_jump_and_turn.npz` 未发布，使用 6.2 资产包中实际的默认 clip `g1_cr7_grounded.npz` 作为可用替代。它是 CR7 跳跃庆祝动作，含跳跃/转体成分，但不是官方 `jump_and_turn`，不能把两者当作同一动作比较。

```bash
cd /workspace/isaaclab
MOTION_FILE=/workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_cr7_grounded.npz \
CLIP_NAME=cr7_grounded \
EXPERIMENT_NAME=g1_motion_tracking_cr7_grounded_baseline \
RUN_NAME=cr7_grounded_4gpu_2048env \
nohup bash /workspace/isaaclab/scripts/run_g1_motion_tracking_baseline.sh \
  > /workspace/isaaclab/logs/wrapper_g1_motion_tracking_cr7_grounded_baseline.log 2>&1 &
```

配置：4 × L20、每卡 2,048 环境、3,000 轮、`g1_cr7_grounded.npz`（297 帧、50 Hz）。

训练时间：1857.12 秒（约 31.0 分钟）。末轮指标：

```text
Mean reward: 10.77
Mean episode length: 144.63
error_anchor_pos: 0.2477
error_body_pos:   0.0530
error_joint_pos:  0.5056
motion_end: 0.8501
anchor_pos: 0.0154
anchor_ori: 0.0000
ee_body_pos: 0.1426
```

确定性评测（32 环境 × 3 seeds，`sampling_mode=start`）：

| 指标 | seed 42 | seed 123 | seed 2026 |
|---|---:|---:|---:|
| 完成 episode | 32/32 | 32/32 | 32/32 |
| `motion_end` | 0.5625 | 0.5938 | 0.5313 |
| `anchor_pos` 终止率 | 0.1875 | 0.2500 | 0.2188 |
| `ee_body_pos` 终止率 | 0.2500 | 0.1875 | 0.3125 |
| mean reward | 15.98 | 16.15 | 15.47 |
| mean duration | 4.33 s | 4.46 s | 4.26 s |
| `anchor_pos` | 0.2737 | 0.3226 | 0.3029 |
| `body_pos` | 0.0707 | 0.0725 | 0.0736 |
| `body_rot` | 0.2152 | 0.2123 | 0.2183 |
| `joint_pos` | 0.8229 | 0.8081 | 0.8357 |
| foot slip 代理 | 0.1550 | 0.1533 | 0.1671 |
| 峰值力矩均值 | 119.14 Nm | 114.07 Nm | 119.95 Nm |
| 峰值关节速度均值 | 20.28 rad/s | 18.43 rad/s | 20.29 rad/s |

分析：

- CR7 跳转动作明显比 walk 难：从 clip 起点开始只有 53–59% 完成动作，18–31% 因末端位置失败、19–25% 因 anchor 位置失败。
- body tracking 仍可（约 7 cm / 0.21 rad），但 joint tracking 误差约 0.82 rad，远高于 walk 的 0.43 rad。
- 峰值力矩均值约 114–120 Nm，峰值关节速度约 18–20 rad/s；需要按关节拆分，确认是否超过 ankle 50 Nm、hip pitch 88 Nm 等限位。
- 3,000 轮只是初步 baseline；高动态动作需要更长训练、课程/参考相位采样或更强的跟踪奖励。

回放视频：

```text
/workspace/isaaclab/logs/rsl_rl/g1_motion_tracking_cr7_grounded_baseline/2026-12-06_13-11-53_cr7_grounded_4gpu_2048env/videos/play/clip_model_2999_0000.mp4
本地副本：artifacts/g1-motion-tracking-cr7-model-2999.mp4
```

**重要边界**：`g1_cr7_grounded` 是官方 6.2 资产包中的 CR7 跳跃庆祝动作，含跳跃/转体，但不是官方 `g1_jump_and_turn`。它只能作为“跳转类动作”的可用 baseline，不能用于声称完成了官方 `jump_and_turn`。

### 4.10 派生 jump_and_turn 替代（LAFAN1 G1 CSV）

由于官方 `g1_jump_and_turn.npz` 未发布，按计划第二条路径生成一个**明确标注的派生替代**，不是官方文件。

来源：

```text
dataset: lvhaidong/LAFAN1_Retargeting_Dataset
file: g1/jumps1_subject2.csv
source: LAFAN1 (Ubisoft La Forge Animation Dataset)
license: CC BY-NC-ND 4.0 (research only, no commercial use, no redistribution)
```

选择窗口：`jumps1_subject2.csv` 的 47.5–52.0 s。

```text
frames: 135 @ 30 FPS
duration: 4.5 s
root z: 0.7005–0.8306 m
yaw change: +407.0 deg
xy displacement: 3.67 m
```

选择理由：该窗口包含完整转体（约 407°）和明显跳跃高度，且起止 root 高度相对稳定。原始 CSV 列格式：

```text
root XYZ (0:3) + root quaternion XYZW (3:7) + 29 joint angles (7:36)
```

派生文件：

```text
/workspace/isaaclab/logs/derived_motions/g1_jump_and_turn_derived.csv   (55K)
/workspace/isaaclab/logs/derived_motions/g1_jump_and_turn_derived.npz   (401K)
/workspace/isaaclab/logs/derived_motions/g1_jump_and_turn_derived.README.md

sha256:
2b35a44f3a6f846fdaa349a160e74c5c8aae7acd23f33b2e1292a812f0e494a4  g1_jump_and_turn_derived.csv
4e70f4e6a299c150851216b63bf0647e5c0ba03bfca2f808161c0bc79d25e0cb  g1_jump_and_turn_derived.npz
```

转换器：`/workspace/isaaclab/scripts/convert_pose_csv_to_motion_npz.py`

转换结果：

```text
fps: 50
frames: 224
joint_names: (29,)
body_names: (30,)
joint_pos: (224, 29)
joint_vel: (224, 29)
body_pos_w: (224, 30, 3)
body_quat_w: (224, 30, 4)  # WXYZ
body_lin_vel_w: (224, 30, 3)
body_ang_vel_w: (224, 30, 3)
```

转换使用 G1 的 Newton 前向运动学（`ArticulationKinematics`）从 root + 29 关节计算 30 刚体状态，`body_quat_w` 从 XYZW 转成官方 NPZ 的 WXYZ。转换日志：

```text
/workspace/isaaclab/logs/convert_g1_jump_and_turn_derived.log
```

Smoke：

```text
CSV smoke: exit 0, 20 iters, 128 envs
NPZ smoke: exit 0, 20 iters, 128 envs
logs:
  /workspace/isaaclab/logs/manual_g1_jump_and_turn_derived_smoke_2026-12-07.log
  /workspace/isaaclab/logs/manual_g1_jump_and_turn_derived_npz_smoke_2026-12-07.log
```

随机策略下 `ee_body_pos` 终止率接近 1.0，这是预期现象，只证明数据加载和 FK 正常，不代表策略学会了 jump/turn。

3,000 轮 baseline：

```bash
MOTION_FILE=/workspace/isaaclab/logs/derived_motions/g1_jump_and_turn_derived.npz \
CLIP_NAME=jump_and_turn_derived \
EXPERIMENT_NAME=g1_jump_and_turn_derived_baseline \
RUN_NAME=jump_and_turn_derived_4gpu_2048env \
nohup bash /workspace/isaaclab/scripts/run_g1_motion_tracking_baseline.sh \
  > /workspace/isaaclab/logs/wrapper_g1_jump_and_turn_derived_baseline.log 2>&1 &
```

启动时间：2026-12-07 03:10:11 UTC；4 × L20、每卡 2,048 环境、3,000 轮。训练时间 1843.82 秒（约 30.7 分钟）。末轮指标：

```text
Mean reward: 8.87
Mean episode length: 115.58
error_anchor_pos: 0.2701
error_body_pos:   0.0459
error_joint_pos:  0.9451
motion_end: 0.9980
anchor_pos: 0.0005
anchor_ori: 0.0000
ee_body_pos: 0.0020
```

确定性评测（32 环境 × 3 seeds，`sampling_mode=start`）：

| 指标 | seed 42 | seed 123 | seed 2026 |
|---|---:|---:|---:|
| 完成 episode | 32/32 | 32/32 | 32/32 |
| `motion_end` | 1.000 | 1.000 | 1.000 |
| `anchor_pos` 终止率 | 0.000 | 0.000 | 0.000 |
| `ee_body_pos` 终止率 | 0.000 | 0.000 | 0.000 |
| mean reward | 18.44 | 18.56 | 18.49 |
| mean duration | 4.48 s | 4.48 s | 4.48 s |
| `anchor_pos` | 0.3287 | 0.3035 | 0.2934 |
| `anchor_rot` | 0.0642 | 0.0630 | 0.0660 |
| `body_pos` | 0.0340 | 0.0346 | 0.0349 |
| `body_rot` | 0.1108 | 0.1105 | 0.1123 |
| `joint_pos` | 0.5692 | 0.5628 | 0.5710 |
| `joint_vel` | 5.70 rad/s | 5.68 rad/s | 5.77 rad/s |
| foot slip 代理 | 0.5548 m/s | 0.5529 m/s | 0.5427 m/s |
| 峰值力矩均值 | 128.43 Nm | 130.37 Nm | 131.32 Nm |
| 峰值关节速度均值 | 16.67 rad/s | 17.21 rad/s | 18.23 rad/s |

分析：

- **完成率 96/96**：从 clip 起点开始，3 seeds 全部 32/32 完成 4.48 秒动作，没有 anchor/ee 终止。
- **body tracking**：`body_pos` 约 0.034 m，`body_rot` 约 0.11 rad，优于 CR7 替代。
- **joint tracking**：`joint_pos` 约 0.57 rad，明显优于 CR7 的 0.82 rad，但仍高于 walk 的 0.43 rad。
- **root/anchor**：`anchor_pos` 约 0.29–0.33 m，仍有明显漂移；这是后续可以重点优化的项。
- **执行器代理**：峰值力矩均值 128–131 Nm，峰值关节速度 16.7–18.2 rad/s；需要按关节拆分，确认 ankle/hip 等限位。
- **foot slip 代理**：约 0.54–0.55 m/s，仍需用真实接触传感器校准。

回放视频：

```text
/workspace/isaaclab/logs/rsl_rl/g1_jump_and_turn_derived_baseline/2026-12-07_03-10-11_jump_and_turn_derived_4gpu_2048env/videos/play/clip_model_2999_0000.mp4
本地副本：artifacts/g1-jump-and-turn-derived-model-2999.mp4
```

**许可证边界**：LAFAN1 是 CC BY-NC-ND 4.0，派生 CSV/NPZ 仅用于本项目研究/仿真，不提交到公开仓库，不用于商业用途或再分发。该派生动作不是官方 `g1_jump_and_turn.npz`，命名和记录中必须保留“derived”标识。

### 4.11 逐关节力矩/速度限位检查

评测脚本已扩展为记录逐关节峰值：

```text
scripts/eval_g1_motion_tracking.py
- peak_torque_mean/max per joint
- peak_velocity_mean/max per joint
- peak_acc_mean/max per joint
- effort_limits / velocity_limits from robot.data.joint_effort_limits / joint_velocity_limits
- torque_utilization / velocity_utilization
- torque_exceed_env_joint_count / velocity_exceed_env_joint_count
```

重要解释：力矩利用率 `1.000` 表示执行器输出达到限位并被钳制，`torque > limit` 计数通常为 0；速度利用率 `> 1.0` 才是真正的超限样本。

#### 总体对比

| 任务 / seed | 最高力矩利用率关节 | 最高速度利用率关节 | 力矩饱和关节（≥0.99） | 速度超限关节（>1.0） |
|---|---|---|---|---|
| walk seed42 | 双膝 1.000、双踝 pitch 1.000 | right_knee 0.564 | left/right knee、left/right ankle pitch | 无 |
| CR7 seed42 | right_knee / right_hip_pitch / 双踝 / waist 1.000 | right_knee 1.286、right_hip_pitch 1.109 | 双 hip pitch、双膝、双踝 pitch、waist roll/pitch、right shoulder pitch | left_knee、right_hip_pitch、right_knee |
| derived jump/turn seed42 | right_knee 1.000、right_ankle_pitch 1.000 | right_knee 0.747、right_ankle_pitch 0.658 | right_knee、right_ankle_pitch | 无 |
| derived jump/turn seed123 | right_knee 1.000、right_ankle_pitch 1.000 | right_knee 0.770、right_ankle_pitch 0.706 | right_knee、right_ankle_pitch | 无 |
| derived jump/turn seed2026 | right_knee 1.000、right_ankle_pitch 1.000、waist_roll 1.000 | right_knee 0.876、right_ankle_pitch 0.826 | right_knee、right_ankle_pitch、waist_roll | 无 |

#### 派生 jump/turn seed42 的 Top-10 关节

| 关节 | 力矩峰值 (Nm) | 力矩限位 (Nm) | 力矩利用率 | 速度峰值 (rad/s) | 速度限位 (rad/s) | 速度利用率 |
|---|---:|---:|---:|---:|---:|---:|
| right_knee_joint | 139.00 | 139.00 | 1.000 | 14.94 | 20.00 | 0.747 |
| right_ankle_pitch_joint | 50.00 | 50.00 | 1.000 | 24.35 | 37.00 | 0.658 |
| waist_roll_joint | 44.00 | 50.00 | 0.880 | 5.02 | 37.00 | 0.136 |
| right_hip_pitch_joint | 75.74 | 88.00 | 0.861 | 9.69 | 32.00 | 0.303 |
| right_hip_yaw_joint | 72.84 | 88.00 | 0.828 | 10.46 | 32.00 | 0.327 |
| right_ankle_roll_joint | 33.95 | 50.00 | 0.679 | 11.96 | 37.00 | 0.323 |
| right_hip_roll_joint | 94.32 | 139.00 | 0.679 | 8.57 | 20.00 | 0.429 |
| waist_pitch_joint | 33.17 | 50.00 | 0.663 | 4.98 | 37.00 | 0.134 |
| left_shoulder_pitch_joint | 15.15 | 25.00 | 0.606 | 5.79 | 37.00 | 0.156 |
| left_hip_pitch_joint | 42.47 | 88.00 | 0.483 | 8.22 | 32.00 | 0.257 |

#### 解读

- **walk 也在饱和**：左右膝、左右踝 pitch 的力矩利用率都达到 1.000，说明这不是 jump/turn 独有的问题，而是当前 G1 资产/PD 参数/参考速度下，膝踝经常处于力矩限位附近。需要检查参考速度、PD 增益、质量和执行器限位是否匹配。
- **CR7 不可作为硬件可行基线**：CR7 替代 baseline 出现 `left_knee 22.7 > 20`、`right_hip_pitch 35.5 > 32`、`right_knee 25.7 > 20` 的速度超限，说明该策略在仿真里已经超过关节速度限位，不能直接用于实机。
- **派生 jump/turn 速度可行、力矩受限**：派生动作的速度利用率最高约 0.88，没有速度超限；但右膝、右踝 pitch 力矩饱和，说明动作对下肢力矩要求较高。右侧负荷明显高于左侧，和该 LAFAN1 片段的转体方向一致。
- **安全阈值建议**：实机部署前建议把 `max(torque_utilization, velocity_utilization) < 0.8` 作为候选门槛；当前派生 jump/turn 的膝/踝力矩已经达到 1.0，需要降低参考速度、调整 PD/限位，或在训练中加入力矩/速度惩罚与课程。
- **后续监控**：逐关节限位应作为每次评测的固定输出，而不是只看全局峰值。

逐关节 JSON：

```text
/workspace/isaaclab/logs/eval_g1_jump_and_turn_derived_joint_limits_seed42.json
/workspace/isaaclab/logs/eval_g1_jump_and_turn_derived_joint_limits_seed123.json
/workspace/isaaclab/logs/eval_g1_jump_and_turn_derived_joint_limits_seed2026.json
/workspace/isaaclab/logs/eval_g1_walk_joint_limits_seed42.json
/workspace/isaaclab/logs/eval_g1_cr7_joint_limits_seed42.json

repo copies:
artifacts/g1-motion-tracking-eval/jump_turn_derived_limits_seed42.json
artifacts/g1-motion-tracking-eval/jump_turn_derived_limits_seed123.json
artifacts/g1-motion-tracking-eval/jump_turn_derived_limits_seed2026.json
artifacts/g1-motion-tracking-eval/walk_limits_seed42.json
artifacts/g1-motion-tracking-eval/cr7_limits_seed42.json
```

训练观测/统计分析工具调研：

```text
docs/robotics/robot-training-observability-tools.md
```

## 5. 关键发现与裁决

| 编号 | 发现/裁决 | 理由 | 错误代价 |
|---|---|---|---|
| R1 | `train.py` 不接受 `--headless` | 3.1.0 统一 CLI 未注册该参数；容器默认无头运行 | 若某环境必须显式无头，需要改用 `play.py` 或 Kit 启动参数；本次日志证明默认无头可运行 |
| R2 | baseline 改用 4 卡而不是单卡 | 单卡 2,048 环境 × 3,000 轮约 7 小时；4 卡约 31 分钟 | 本次不是单卡 scaling 基准；不影响 tracking 策略本身的质量判断 |
| R3 | `env.yaml` 中 `source_fps=30` 不改变本次 NPZ 的时间尺度 | `MotionLoader` 对完整 NPZ 直接读取文件内 `fps=50`，只有 pose-only CSV/NPY 才使用 `source_fps` | 后续使用 CSV/NPY 时必须显式设置 `source_fps`，否则会错误重采样 |
| R4 | 使用通用任务 `Isaac-Motion-Tracking-G1`，不碰 V10–V15 | 保持已有起身实验隔离 | 通用任务与 V12 的奖励/终止不同，不能直接比较 get-up 指标 |
| R5 | `play.py` 也不接受 `--headless` | 与 `train.py` 相同，容器默认无头运行 | 回放/录像命令不要带 `--headless`；否则 Hydra 报 unrecognized arguments |
| R6 | 自定义评测脚本需要 `torch.inference_mode()` 包裹主函数 | 否则 `reward_manager.compute` 的 `out=` 与 policy 输出的 grad 冲突，报 `mul(): functions with out=... don't support automatic differentiation` | 去掉该装饰器会导致评测在第一步失败 |
| R7 | 评测使用 32 环境 × 3 seeds、`sampling_mode=start` | 覆盖不同随机种子，且每条 episode 从 clip 起点开始，便于比较 | 这不是训练分布评估；训练用 adaptive sampling，指标会略有差异 |
| R8 | `g1_jump_and_turn.npz` 在官方 6.2/6.3 资产包中未发布（404），用 `g1_cr7_grounded.npz` 补第六条本地 smoke，并跑 3,000 轮替代 baseline | 本地 7890 代理和 `ssh -R` 隧道均可用（`g1_walk.npz` 返回 200）；S3 目录和 SHA256SUMS 只有六个 NPZ，README 也写“six NPZ files”；但 `main` 的 `env_cfg.py` 和文档仍引用 jump_and_turn，属于上游代码/文档与资产不一致 | Phase 1 的“官方六条 clip”仍缺 1 条；CR7 替代 baseline 从起点完成率仅 53–59%，不能把 cr7 当作 jump_and_turn 的指标替代；需要上游补发布或自行生成派生替代 |
| R9 | 用 LAFAN1 `jumps1_subject2` 47.5–52.0 s 生成派生 `g1_jump_and_turn_derived.npz` | 官方文件未发布；`lvhaidong/LAFAN1_Retargeting_Dataset` 已提供 G1 29-DoF CSV，窗口含约 407° 转体；用 G1 Newton FK 转成官方 NPZ schema（50 Hz、30 刚体、WXYZ） | 3,000 轮后 96/96 完成，`body_pos≈0.034 m`、`joint_pos≈0.57 rad`；但它是派生动作，不是官方 `jump_and_turn`；LAFAN1 为 CC BY-NC-ND 4.0，仅限研究、不可再分发 |
| R10 | 逐关节力矩/速度检查发现：walk 也饱和膝/踝力矩；CR7 出现膝/hip pitch 速度超限；派生 jump/turn 速度可行但右膝/右踝 pitch 力矩饱和 | 力矩 `util=1.000` 是执行器饱和（被钳制），速度 `util>1` 才是真实超限；当前 PD/限位/参考速度下膝踝经常处于边界 | 实机前需把 `max(torque_util, velocity_util) < 0.8` 作为候选门槛；当前派生 jump/turn 需要降低参考速度、调整 PD/限位或加力矩/速度惩罚，不能直接部署 |

## 6. 产物路径

### 6.1 Smoke

```text
run dir: /workspace/isaaclab/logs/rsl_rl/g1_motion_tracking_walk_smoke/2026-12-06_09-03-03/
log: /workspace/isaaclab/logs/manual_g1_motion_tracking_walk_smoke_2026-12-06_09-02-59.log
failed log: /workspace/isaaclab/logs/manual_g1_motion_tracking_walk_smoke_2026-12-06_09-02-08.log
checkpoint: model_19.pt
```

### 6.2 Baseline

```text
run dir: /workspace/isaaclab/logs/rsl_rl/g1_motion_tracking_walk_baseline/2026-12-06_09-04-22_walk_4gpu_2048env/
log: /workspace/isaaclab/logs/manual_g1_motion_tracking_walk_baseline_2026-12-06_09-04-22.log
wrapper: /workspace/isaaclab/logs/wrapper_g1_motion_tracking_walk_baseline.log
final checkpoint: model_2999.pt
params: params/env.yaml, params/agent.yaml
```

### 6.3 确定性评测

```text
eval script: /workspace/isaaclab/scripts/eval_g1_motion_tracking.py
walk seed 42:   /workspace/isaaclab/logs/eval_g1_motion_tracking_walk_model_2999_seed42.json
walk seed 123:  /workspace/isaaclab/logs/eval_g1_motion_tracking_walk_model_2999_seed123.json
walk seed 2026: /workspace/isaaclab/logs/eval_g1_motion_tracking_walk_model_2999_seed2026.json
walk logs:      /workspace/isaaclab/logs/eval_g1_motion_tracking_walk_model_2999_seed*.log
walk repo copies: artifacts/g1-motion-tracking-eval/seed42.json, seed123.json, seed2026.json

cr7 seed 42:   /workspace/isaaclab/logs/eval_g1_motion_tracking_cr7_model_2999_seed42.json
cr7 seed 123:  /workspace/isaaclab/logs/eval_g1_motion_tracking_cr7_model_2999_seed123.json
cr7 seed 2026: /workspace/isaaclab/logs/eval_g1_motion_tracking_cr7_model_2999_seed2026.json
cr7 logs:      /workspace/isaaclab/logs/eval_g1_motion_tracking_cr7_model_2999_seed*.log
cr7 repo copies: artifacts/g1-motion-tracking-eval/cr7_seed42.json, cr7_seed123.json, cr7_seed2026.json

derived jump/turn seed 42:   /workspace/isaaclab/logs/eval_g1_jump_and_turn_derived_model_2999_seed42.json
derived jump/turn seed 123:  /workspace/isaaclab/logs/eval_g1_jump_and_turn_derived_model_2999_seed123.json
derived jump/turn seed 2026: /workspace/isaaclab/logs/eval_g1_jump_and_turn_derived_model_2999_seed2026.json
derived jump/turn logs:      /workspace/isaaclab/logs/eval_g1_jump_and_turn_derived_model_2999_seed*.log
derived jump/turn repo copies: artifacts/g1-motion-tracking-eval/jump_turn_derived_seed42.json, jump_turn_derived_seed123.json, jump_turn_derived_seed2026.json
```

### 6.4 回放视频

```text
walk:
/workspace/isaaclab/logs/rsl_rl/g1_motion_tracking_walk_baseline/2026-12-06_09-04-22_walk_4gpu_2048env/videos/play/clip_model_2999_0000.mp4

cr7 substitute:
/workspace/isaaclab/logs/rsl_rl/g1_motion_tracking_cr7_grounded_baseline/2026-12-06_13-11-53_cr7_grounded_4gpu_2048env/videos/play/clip_model_2999_0000.mp4

derived jump/turn:
/workspace/isaaclab/logs/rsl_rl/g1_jump_and_turn_derived_baseline/2026-12-07_03-10-11_jump_and_turn_derived_4gpu_2048env/videos/play/clip_model_2999_0000.mp4

local copies:
artifacts/g1-motion-tracking-walk-model-2999.mp4
artifacts/g1-motion-tracking-cr7-model-2999.mp4
artifacts/g1-jump-and-turn-derived-model-2999.mp4
```

## 7. 后续步骤

1. ~~等 3,000 轮结束，记录末轮指标、checkpoint 和 `params/env.yaml`/`agent.yaml`。~~ 已完成。
2. ~~用最终 checkpoint 做确定性回放（`sampling_mode=start` 或多个 seed），生成视频。~~ 已完成。
3. ~~建立跟踪评测脚本：root/body/joint tracking error、脚滑、终止原因、力矩/速度峰值。~~ 已完成第一版。
4. 把峰值力矩/速度拆到每个关节，和 G1 各关节限位逐项对照；用真实接触传感器校准 foot slip。
5. 如果 walk baseline 可接受，再按计划扩到 `g1_run.npz`、`g1_spinkick.npz`、`g1_cartwheel.npz`、`g1_jump_and_turn.npz`。
6. 之后再进入 LAFAN1 + GMR 的 Phase 2。

## 8. 复现命令摘要

```bash
# 进入容器
ssh -t lh202 'podman exec -it isaaclab_g1_nohands_getup_v1_sim62 bash'

# Step 2 smoke
cd /workspace/isaaclab
bash scripts/run_g1_motion_tracking_walk_smoke.sh

# Step 3 baseline
cd /workspace/isaaclab
nohup bash scripts/run_g1_motion_tracking_walk_baseline.sh \
  > logs/wrapper_g1_motion_tracking_walk_baseline.log 2>&1 &
```

## 9. 执行状态

- [x] Step 1：任务与数据自检
- [x] Step 2：20 轮 smoke
- [x] Step 3：3,000 轮 walk baseline
- [x] Step 4：评测脚本、3 seeds 评测、回放视频
- [x] Step 5a：本地 6 条可用 clip 的 20 轮 smoke（walk、run、spinkick、speed_vault、cartwheel、cr7_grounded）
- [ ] Step 5b：其余 clip 的 2K–5K 完整 baseline
- [x] Step 5c：官方 `g1_jump_and_turn.npz` 确认未发布；用官方 6.2 默认 `g1_cr7_grounded.npz` 完成 3,000 轮替代 baseline + 3 seeds 评测 + 视频
- [x] Step 5d：按第二条路径，用 LAFAN1 `jumps1_subject2` 生成派生 `g1_jump_and_turn_derived.npz`（官方 NPZ schema），完成 3,000 轮 baseline + 3 seeds 评测 + 视频；96/96 完成
- [x] Step 6：逐关节力矩/速度/加速度限位检查；walk、CR7、派生 jump/turn 对比；发现膝/踝力矩饱和与 CR7 速度超限
- [ ] Step 5e：官方 `g1_jump_and_turn.npz` 补发布后重跑（派生替代不能称为官方）
- [ ] Phase 2：LAFAN1 + GMR

*本记录随执行继续更新。下一阶段从 `g1_run.npz` 和 `g1_spinkick.npz` 的 2K–5K baseline 开始，再进入 LAFAN1 + GMR。*