# lh202 上训练 Unitree G1：操作指南

更新日期：2026-11-30

> 需要逐步学习并复现已完成的 1,500 轮行走训练？请先看[详细训练手册](lh202-g1-walking-training-manual.md)。本文件保留环境概览、动作模仿前置条件和多 GPU 说明；其中的冒烟训练记录与详细手册里的完整实验是不同运行。

## 现有环境

- 训练容器：`isaaclab_g1_train`，镜像 `nvcr.io/nvidia/isaac-lab:3.0.0-kitless`。
- Isaac Lab：3.0.0；容器内 `torch.cuda.is_available()` 为 `True`，当前可见 1 张 L20。
- 当前源码包含 `Isaac-Velocity-Flat-G1` 和 `Isaac-Velocity-Rough-G1`。平地 G1 配置将物理后端设为 Newton MuJoCo-Warp（`newton_mjwarp`）。
- G1 MJCF 源资产在 `/workspace/assets/robots/unitree_g1/source/mujoco_menagerie/unitree_g1/`；动作文件在 `/workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/`。
- 训练日志和 checkpoint 应写到 `/workspace/isaaclab/logs`；该目录映射到宿主持久化盘。

## 先跑 G1 单卡基线

先用现成的 G1 平地速度跟踪任务确认物理后端、GPU 和训练日志都可用。此任务学习根据速度指令行走，**不是**跟踪 NPZ 参考动作。

```bash
# 从本地进入 lh202 上已运行的训练容器
ssh -t lh202 'podman exec -it isaaclab_g1_train bash'

# 容器内执行
cd /workspace/isaaclab
nvidia-smi
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'

# 小规模冒烟训练：128 个并行环境、20 次迭代
uv run isaaclab train \
  --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-G1 \
  --num_envs 128 \
  --max_iterations 20 \
  --experiment_name g1_velocity_smoke
```

训练进程结束或开始迭代后，另开一个终端查看 GPU 和输出：

```bash
podman exec isaaclab_g1_train nvidia-smi
podman exec isaaclab_g1_train bash -lc \
  'find /workspace/isaaclab/logs -type f -printf "%TY-%Tm-%Td %TH:%TM %p\n" | sort | tail -30'
```

确认训练目录中出现配置、指标日志和 checkpoint。短跑只用于检查启动链路，不能证明策略已经学会行走。检查通过后再逐步增加 `--num_envs`，每次观察显存、吞吐和训练稳定性；不要一开始就设 4096。

## 参考动作跟踪训练的前置条件

目标若是让 G1 模仿 `g1_walk.npz`、`g1_run.npz` 等动作，需要动作跟踪任务加载器、奖励和参考动作采样配置。当前容器的 Isaac Lab 3.0.0 源码中未找到官方文档所说的 `Isaac-Motion-Tracking-G1` 任务注册；因此下面的训练命令**目前不能直接运行**。先按 Isaac Lab 更新/安装流程，在独立、可持久化的代码环境里获得包含该任务的兼容版本，再检查任务注册和 `rsl-rl`、video 依赖。不要为了试命令而覆盖容器内现有 `/workspace/isaaclab`。

官方当前 G1 Motion Tracking 指南给出的任务每次训练一个动作 clip，采用 RSL-RL PPO 和 Newton MuJoCo-Warp；六个动作文件与本机下载的文件名一致。任务使用的机器人资产是该任务自己的 Isaac Lab G1 USD；本机 MuJoCo Menagerie 的 MJCF 是单独保存的源模型，不应假定训练任务会自动读取它。[官方 G1 动作跟踪指南](https://isaac-sim.github.io/IsaacLab/main/source/how-to/train_g1_motion_tracking.html)

在兼容环境中，单卡先用较小规模做 walk clip 冒烟训练：

```bash
MOTION=/workspace/assets/motions/unitree_g1/isaac_lab_6.2/v1/g1_walk.npz

uv run isaaclab train \
  --rl_library rsl_rl \
  --task Isaac-Motion-Tracking-G1 \
  --num_envs 128 \
  --max_iterations 20 \
  --experiment_name g1_motion_tracking_walk_smoke \
  env.commands.motion.motion_file="$MOTION"
```

命令启动前先确认任务存在，并确认容器里该文件可读：

```bash
grep -R -n 'Isaac-Motion-Tracking-G1' /workspace/isaaclab/source
test -r "$MOTION" && echo "motion file readable"
```

任务可用后，先分别对 `walk`、`run` 等 clip 独立训练并保存各自 checkpoint。不同参考动作应使用不同 `--experiment_name`，并在评估时传入同一个 `env.commands.motion.motion_file`，以保持训练/回放配置一致。成功标准包括：动作文件成功载入、训练迭代持续运行、日志和 checkpoint 持久化、单环境回放能跟随对应动作；随后再调奖励、随机化和采样规模。

## 多 GPU 何时启用

当前容器只有 1 张 GPU，先完成单卡基线和单卡动作跟踪验证。多卡需要两个条件同时满足：容器启动时显式映射多张 GPU，训练使用 `train_multigpu` 分布式启动器。只把 GPU 映射进容器不会自动并行。Isaac Lab 当前多卡文档也建议先验证单卡任务，再使用 `train_multigpu --num_gpus N`；该功能标记为实验性。[多 GPU 训练文档](https://isaac-sim.github.io/IsaacLab/main/source/features/multi_gpu.html)

`start-isaaclab-g1-train.sh` 在已有容器 GPU 映射不匹配时会拒绝修改，不会自动删除或重建容器。若之后要分配 2–4 张卡，先安排容器重建，再验证容器实际可见 GPU 数，最后以 `train_multigpu` 启动。保持 LLM 训练容器当前资源不变。

## 版本提示

Isaac Lab 3.0.0 是已安装版本；当前官网 `main` 文档是滚动更新的，不能据此推断该训练任务已包含在 3.0.0 镜像里。官方 v3.0.0 发布说明确认其引入 kitless / Newton 多后端架构，但运行前仍需以训练环境里的任务注册和 `--help` 为准。[Isaac Lab v3.0.0 发布说明](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0)

## 实际试跑记录（2026-11-30）

### 结果

- 任务：`Isaac-Velocity-Flat-G1`，RSL-RL，Newton MuJoCo-Warp，`cuda:0`，128 个环境，20 次迭代。
- 重试后完成 `20/20` 次迭代；训练计时 32.29 秒，收集了 61,440 个环境步。
- 主机只有本训练容器中的单张 L20 被使用；结束后训练进程退出，GPU 显存回到约 908 MiB。
- 持久化产物包括 TensorBoard event、`params/env.yaml`、`params/agent.yaml`、`model_0.pt` 和 `model_19.pt`。
- 运行目录：`/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/rsl_rl/g1_velocity_smoke/2026-11-30_02-50-45/`。
- 完整成功重试日志：`/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/manual_g1_velocity_smoke_retry_2026-11-30_1051.log`。
- 首次失败日志（保留用于排查）：`/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/manual_g1_velocity_smoke_2026-11-30_1048.log`。

### 遇到的问题和解决

首次运行在创建环境时失败，报错无法找到远端 `default_ground_plane.usda`。排查发现主机和容器直连该资产域名都无法解析 DNS；通过主机代理 `http://127.0.0.1:7890` 请求相同 URL 返回 HTTP 200。根因是训练命令未继承代理环境变量。

没有修改容器配置；重跑时仅对该进程设置代理：

```bash
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
uv run isaaclab train \
  --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-G1 \
  --num_envs 128 \
  --max_iterations 20 \
  --experiment_name g1_velocity_smoke
```

重试日志出现 CloudFront 资源索引，地面 USD 成功下载，场景和 128 个环境创建完成，训练正常结束。`Hub not found`、Newton shape-color `FutureWarning` 和地面材质提示均未阻止训练，当前无需处理。

### 效果边界

这次试跑验证了**资产下载、Newton MuJoCo-Warp GPU 仿真、RSL-RL 更新和持久化 checkpoint** 的运行链路。20 次迭代只是冒烟测试，策略没有学会稳定行走：最后记录的 `Mean reward` 约 `-5.96`、`Metrics/success_rate` 为 `0.0`、`Episode_Termination/base_contact` 为 `1.0`。这不是有效步态训练结果。参考动作模仿任务仍受上文所述任务版本缺失限制，尚未运行。

## G1 平地行走实验（2026-11-30）

### 实验配置与产物

- 任务：`Isaac-Velocity-Flat-G1`，RSL-RL PPO，Newton MuJoCo-Warp。
- 设备：训练容器内 `cuda:0`（宿主机 GPU 1，NVIDIA L20，46 GB）。
- 规模：128 个并行环境，配置默认的 1,500 轮；每轮 24 步，共 4,608,000 个环境步。
- 训练耗时：日志记录 `523.83` 秒（约 8 分 44 秒）；进程正常退出。
- 训练日志：`/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/manual_g1_walk_experiment_2026-11-30.log`。
- 运行目录：`/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/rsl_rl/g1_walk_experiment/2026-11-30_13-19-57/`；包含每 50 轮的 checkpoint、参数快照和 TensorBoard event。
- 最终 checkpoint：`model_1499.pt`（约 2.0 MB）；回放时导出 `exported/policy.pt` 和 `exported/policy.onnx`。
- 单环境回放：使用最终 checkpoint 运行 500 步（10 秒），视频为 `videos/play/clip_model_1499_0000.mp4`（约 438 KB，1920×1080）。抽查多个时间点的画面，机器人保持站立并有向前移动/迈步；这只证明该回放片段能运行，不等同于稳健策略验证。

### 训练指标和结论

| 指标 | 第 0 轮 | 第 1,499 轮 |
|---|---:|---:|
| Mean episode length | 11.67 | 591.61 |
| `track_lin_vel_xy_exp` | 0.0005 | 0.1351 |
| `error_vel_xy` | 1.0298 | 0.8037 |
| `success_rate` | 0.0833 | 0.0000 |
| `base_contact` 终止率 | 0.0003 | 0.7858 |

综合训练指标和 10 秒单环境视频，结论是**训练和回放链路有效，策略出现了向前迈步行为，但策略尚未收敛到稳定可靠的行走**。末轮 `base_contact` 终止率仍约 78.6%、成功率为 0；不要把该 checkpoint 当作可部署策略。Mean reward 为按 episode 累积的量，episode 变长后其数值会受到更多逐步惩罚项影响，不能单独用它判断策略变好或变差。

### 实验期间问题与处理

1. **远程 USD 资源下载失败**：主机和容器不能直连资产站 DNS。训练进程临时设置 `http_proxy`、`https_proxy` 为 `http://127.0.0.1:7890` 后成功下载；未改变容器全局配置。
2. **视频回放缺少 MoviePy**：首次回放在创建录制器时因缺少 `moviepy` 退出。按 Isaac Lab 异常提示，在训练容器 Python 环境安装 `moviepy<2`（实际版本 1.0.3；另安装 `imageio-ffmpeg 0.8.2`、`proglog 0.1.12`）后重试成功。此安装位于当前容器可写层，重建容器后需重新安装或把 video extra 固化到镜像。
3. **CUDA/OpenGL buffer 互操作不可用**：回放日志报 Warp CUDA error 304，随后明确回退为设备间拷贝，视频仍完整生成。该警告未阻止本次回放；若之后需要更快的视频渲染，再单独配置图形驱动能力。

成功回放日志：`/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/manual_g1_walk_experiment_playback_retry_2026-11-30.log`。首次因 MoviePy 缺失而失败的日志为 `manual_g1_walk_experiment_playback_2026-11-30.log`。
