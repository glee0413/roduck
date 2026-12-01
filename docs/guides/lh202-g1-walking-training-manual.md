# lh202 上的 G1 行走训练手册

更新日期：2026-12-01

这份手册按一次已完成的训练实验编写，目的是让你看懂每一步并能在 lh202 上人工复现。练习从单卡、平地、速度指令行走开始；暂不涉及多卡训练和参考动作模仿。

## 0. 先弄清这次训练是什么

本实验运行 Isaac Lab 的 **Isaac-Velocity-Flat-G1** 任务。每个仿真环境给 G1 一个速度目标，例如向前走、侧移或转向；策略观察机器人状态，输出关节动作，学习尽量跟上目标。

这和模仿 g1_walk.npz、g1_run.npz 中某段动作不同。当前容器是 Isaac Lab 3.0.0，源码里没有 **Isaac-Motion-Tracking-G1** 任务，所以本手册不会把这次实验说成动作跟踪训练。官方较新的动作跟踪说明可作为后续目标参考，但其中任务不在当前 3.0.0 容器内。[官方 G1 Motion Tracking 指南](https://isaac-sim.github.io/IsaacLab/main/source/how-to/train_g1_motion_tracking.html)

## 1. 训练系统如何工作

~~~text
速度目标
   ↓
Isaac Lab 环境生成观测（姿态、速度、关节状态）
   ↓
策略网络输出 37 维关节动作
   ↓
Newton MuJoCo-Warp 在 GPU 上推进物理
   ↓
环境按奖励反馈给策略
   ↓
RSL-RL / PPO 更新策略，重复以上过程
~~~

- **Isaac Lab** 注册任务、构造环境并管理观测、动作、奖励和重置。
- **Newton MuJoCo-Warp（newton_mjwarp）** 是这次平地 G1 任务使用的物理后端。GPU 加速来自这条后端和容器中的 CUDA，而不是单独运行 mujoco Python 包。
- **RSL-RL** 提供 PPO 强化学习算法。策略最初随机，边采集仿真数据边更新。
- **并行环境** 是同一张 GPU 上同时运行的多个独立 G1 仿真副本。128 个环境不是 128 张 GPU。

训练运行日志中，观测向量为 123 维，动作向量为 37 维；物理步长为 0.005 秒，策略每 0.02 秒输出一次动作，也就是一次动作期间推进 4 个物理步。该任务单回合最长 20 秒。

### 这项任务希望策略学到什么

每个环境大约每 10 秒重新抽取一个速度指令：

- 前向速度：0 到 1 米/秒；
- 侧向速度：-0.5 到 0.5 米/秒；
- 绕竖直轴转速：-1 到 1 弧度/秒；
- 另有朝向目标，朝向范围约为 -π 到 π。

奖励中有跟踪速度、保持身体姿态、脚部动作和关节动作平滑度等项。速度跟踪做得更好通常会增加正奖励；跌倒或躯干触地会终止回合并受到惩罚。

## 2. 当前服务器和容器

| 项目 | 当前配置 |
|---|---|
| 主机 | lh202，Ubuntu 24.04 |
| Podman 容器 | isaaclab_g1_train |
| 镜像 | nvcr.io/nvidia/isaac-lab:3.0.0-kitless |
| Isaac Lab / Python | Isaac Lab 3.0.0 / Python 3.12 |
| GPU | 容器映射宿主机 GPU 1（NVIDIA L20）；容器内显示为 cuda:0 |
| RL 算法 | RSL-RL PPO |
| 训练任务 | Isaac-Velocity-Flat-G1 |
| 物理后端 | Newton MuJoCo-Warp |

宿主机总共有 4 张 L20，但 isaaclab_g1_train 当前只看到其中 1 张。容器内的 cuda:0 指当前容器可见设备序号，不代表宿主机 GPU 0。

机器人资产目录 /workspace/assets/robots/unitree_g1 中保存了 MuJoCo Menagerie 的 MJCF 源文件；这个速度跟踪任务实际使用 Isaac Lab 配置引用的 G1 USD 资产。两套资产不是同一个文件，也不要默认任务会读取 Menagerie MJCF。

训练日志目录 /workspace/isaaclab/logs 已映射到宿主机持久化盘。训练容器删除或重建不会删除这份宿主机目录，但容器可写层中的软件安装可能会丢失。

## 3. 开始前：登录并检查环境

从本地终端进入训练容器：

~~~bash
ssh -t lh202 'podman exec -it isaaclab_g1_train bash'
~~~

如果你已经登录到 lh202，容器内执行：

~~~bash
podman exec -it isaaclab_g1_train bash
~~~

在容器里确认项目、GPU 和 Python 都正常：

~~~bash
cd /workspace/isaaclab
nvidia-smi
python -c 'import torch; print("CUDA available:", torch.cuda.is_available()); print("GPU count:", torch.cuda.device_count())'
uv run isaaclab --help
~~~

预期可见一张 L20，torch.cuda.is_available() 为 True，GPU count 为 1。若容器内 GPU 数为零，先检查容器启动时的设备映射。

## 4. 网络代理：首次加载资产时需要

这次遇到的首个问题是容器未设置代理。它无法直接解析 Omniverse/S3 资产域名，导致默认地面 USD 下载失败。通过代理访问该 USD 返回 HTTP 200。

isaaclab_g1_train 使用 host 网络，容器中的 127.0.0.1:7890 能连接到 lh202 上的代理。启动训练前在容器 shell 设置代理变量：

~~~bash
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
~~~

这些变量只影响当前 shell 及其启动的进程，不会修改容器的持久配置。若资产已缓存，后续训练可能不再访问网络；保留这些变量仍可避免再次下载时失败。

## 5. 先做短跑：检查启动链路

第一次操作建议只跑 20 轮。它的作用是确认任务注册、资产加载、GPU 仿真、PPO 更新和日志写入能工作；20 轮不能判断策略是否学会走路。

~~~bash
cd /workspace/isaaclab

uv run isaaclab train \
  --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-G1 \
  --num_envs 128 \
  --max_iterations 20 \
  --experiment_name g1_velocity_smoke
~~~

参数解释：

- uv run：使用 Isaac Lab 项目配置的 Python 环境运行命令。
- train：启动训练工作流。
- --rl_library rsl_rl：选用 RSL-RL 算法库。
- --task Isaac-Velocity-Flat-G1：选择平地 G1 速度跟踪任务。
- --num_envs 128：并行仿真 128 个机器人环境。
- --max_iterations 20：最多训练 20 轮。
- --experiment_name：训练输出目录的名称。每次启动还会按时间创建一个独立运行子目录。

训练任务可能会先下载地面或机器人 USD。启动时可看到 Parsing configuration、Launching simulation、Creating environment 等阶段；之后出现 Learning iteration 0/20，才表示 PPO 开始更新。

## 6. 复现完整的 1,500 轮实验

短跑正常后，再启动与本次完整实验相同规模的单卡训练。下面命令会显示控制台输出，并同时将内容保存到持久化日志目录：

~~~bash
cd /workspace/isaaclab

RUN_STAMP=$(date +%Y%m%d_%H%M%S)
RUN_LOG=/workspace/isaaclab/logs/manual_g1_walk_$RUN_STAMP.log
set -o pipefail

uv run isaaclab train \
  --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-G1 \
  --num_envs 128 \
  --max_iterations 1500 \
  --experiment_name g1_walk_reproduction \
  2>&1 | tee "$RUN_LOG"
~~~

本次训练在容器 shell 中运行了相同任务和参数，训练日志记录的训练时间为 523.83 秒，约 8 分 44 秒；完整墙钟时间还会加上程序启动、USD/场景加载和 GPU 内核初始化时间。第一次运行通常比缓存已热的后续运行慢。

### 这些训练参数意味着什么

| 参数 / 配置 | 本次值 | 含义 |
|---|---:|---|
| 并行环境数 | 128 | 同一批策略同时从 128 个仿真实例采集经验 |
| 每轮每环境步数 | 24 | 每个环境每轮采 24 次动作/状态转移 |
| 每轮采样量 | 3,072 步 | 128 × 24 |
| 训练轮数 | 1,500 | 策略进行 1,500 次采样与更新循环 |
| 总环境步数 | 4,608,000 | 128 × 24 × 1,500 |
| checkpoint 间隔 | 50 轮 | 每 50 轮保存一次模型 |
| PPO 学习轮数/小批次数 | 5 / 4 | 每批采样数据重复优化 5 遍，拆成 4 个小批次 |
| Actor / Critic 网络 | 256 / 128 / 128 隐藏单元 | Actor 输出动作分布；Critic 估计状态价值，辅助 PPO 计算更新方向 |
| 学习率 | 0.001 | 控制每次梯度更新的幅度 |

这些默认值来自本次实际运行时保存的 params/agent.yaml。短跑与完整训练都保持 128 个环境，便于比较。增加环境数会增加每轮样本量和显存/计算开销；不要把环境数误当成 GPU 数。

## 7. 训练期间如何观察

另开一个本地终端检查 GPU：

~~~bash
ssh lh202 'podman exec isaaclab_g1_train nvidia-smi'
~~~

在容器内追踪这次训练日志：

~~~bash
tail -f "$RUN_LOG"
~~~

如果开启了新的 shell，先找最近的日志文件：

~~~bash
find /workspace/isaaclab/logs -maxdepth 1 -name 'manual_g1_walk_*.log' -printf '%T@ %p\n' | sort -n | tail -5
~~~

重点观察训练是否持续显示 iteration、GPU 是否仍可用，以及是否出现 Python traceback、CUDA 错误、磁盘写入失败或 OOM。启动初期的资源下载、Newton/Warp 初始化和 CUDA graph 编译可能比较慢；先看日志时间是否继续前进，再判断是否卡死。

## 8. 训练输出在哪里

任务会在下面目录创建以实验名和时间戳命名的子目录：

~~~text
/workspace/isaaclab/logs/rsl_rl/g1_walk_reproduction/<运行时间戳>/
├── model_0.pt
├── model_50.pt
├── ...
├── model_1499.pt
├── events.out.tfevents....
├── run.json
└── params/
    ├── agent.yaml
    └── env.yaml
~~~

- model_*.pt：PPO checkpoint，包含策略/价值网络参数及训练状态；model_1499.pt 是本次 1,500 轮运行结束时的模型。
- events.out.tfevents...：TensorBoard 训练曲线数据。
- params/agent.yaml：算法、网络结构、学习率等实际配置快照。
- params/env.yaml：环境、机器人、奖励、速度目标和后端等实际配置快照。
- run.json：记录任务名、算法库和运行元数据。

宿主机持久化目录对应：

~~~text
/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/
~~~

所以训练结束后即使容器重建，checkpoint 和日志仍在这块持久化盘上。

## 9. 如何读懂训练指标

本次训练的初始与最终指标如下：

| 指标 | 第 0 轮 | 第 1,499 轮 | 怎样理解 |
|---|---:|---:|---|
| Mean episode length | 11.67 步 | 591.61 步 | 最长回合 20 秒；环境步长 0.02 秒，末轮平均约 11.8 秒 |
| track_lin_vel_xy_exp | 0.0005 | 0.1351 | 速度跟踪奖励项；通常越高越好 |
| error_vel_xy | 1.0298 m/s | 0.8037 m/s | 实际与目标平面速度的平均误差；越低越好 |
| success_rate | 0.0833 | 0.0000 | 一个 episode 内平均 XY 速度误差 < 0.5 m/s 且平均 yaw 误差 < 0.8 rad/s 时记为成功 |
| base_contact 终止率 | 0.0003 | 0.7858 | 躯干触地导致的终止比例；越低越好 |

Mean reward 是每个 episode 中奖励项累计的值，不是按每步归一化的分数。episode 变长后，会积累更多逐步惩罚，因此不能单独比较 Mean reward 判断策略变好或变差。要一起看速度跟踪奖励、速度误差、成功率、回合长度和终止原因。

本次末轮回合长度和速度跟踪奖励有所改善，但成功率为 0、约 78.6% 回合以躯干触地终止。因此这次运行证明训练和 GPU 物理链路可用，也生成了能短暂迈步的策略；但没有训练出稳健行走策略。

## 10. 用 checkpoint 回放 10 秒

视频回放在训练容器中需要 MoviePy。若回放提示缺少它，按 Isaac Lab 的错误提示安装兼容版本：

~~~bash
uv pip install --python /opt/isaaclab-venv/bin/python 'moviepy<2'
~~~

这会改当前容器的 Python 虚拟环境，不会改 NGC 镜像；容器重建后可能需要重新安装。

在训练容器中指定一个 checkpoint 回放 500 步：

~~~bash
cd /workspace/isaaclab
uv run isaaclab play \
  --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-G1 \
  --num_envs 1 \
  --checkpoint /workspace/isaaclab/logs/rsl_rl/g1_walk_reproduction/<运行时间戳>/model_1499.pt \
  --video \
  --video_length 500 \
  --viz newton_gl
~~~

将 `<运行时间戳>` 替换为你刚才训练所生成目录的时间戳（可用 `find /workspace/isaaclab/logs/rsl_rl/g1_walk_reproduction -name 'model_1499.pt'` 查找）。尖括号是说明性占位符，不能原样输入 shell。若要回放本手册记录的历史实验，目录名是 `g1_walk_experiment`，时间戳为 `2026-11-30_13-19-57`，而不是上面复现命令使用的 `g1_walk_reproduction`。

每个环境步为 0.02 秒，因此 500 步是 10 秒仿真；命令结束后视频位于运行目录下的 videos/play/。本次视频实际由 imageio-ffmpeg 编码，规格为 1920×1080，500 帧，10 秒。回放还会导出 exported/policy.pt 和 exported/policy.onnx；导出成功不代表已完成真机部署验证。

若日志出现 Warp CUDA/OpenGL interop error 304，后面紧接着有 “Falling back to copy operations” 时，本次经验说明视频仍能生成，只是使用拷贝路径，速度可能较慢。检查视频文件和日志结尾，确认播放进程是否正常结束。

## 11. 本次完整实验记录

- 运行日期：2026-11-30。
- 任务/算法/物理后端：Isaac-Velocity-Flat-G1 / RSL-RL PPO / Newton MuJoCo-Warp。
- 设备：宿主机 GPU 1（L20 46 GB），训练容器内 cuda:0。
- 参数：128 个并行环境、1,500 轮、每环境每轮 24 步；训练计时 523.83 秒，退出码 0。
- checkpoint：model_1499.pt，约 2.0 MB。
- 视频：500 步、10 秒、1920×1080；抽查画面中机器人保持站立并向前移动/迈步。
- 结论：有可见的短时迈步行为，但 success_rate=0、base_contact=78.6%，未达到可靠行走标准。
- 训练日志：/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/manual_g1_walk_experiment_2026-11-30.log。
- 回放视频：/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/rsl_rl/g1_walk_experiment/2026-11-30_13-19-57/videos/play/clip_model_1499_0000.mp4。
- Checkpoint：/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/rsl_rl/g1_walk_experiment/2026-11-30_13-19-57/model_1499.pt。

## 12. 遇到的问题与处理

### 12.1 远端 USD 下载失败

**表现：** FileNotFoundError 指向 Omniverse 上的 default_ground_plane.usda。

**原因：** 主机和容器不能直连资产站 DNS，但通过 http://127.0.0.1:7890 代理请求同一个 URL 返回 HTTP 200。训练进程最初没有代理环境变量。

**处理：** 在运行训练的 shell 中导出 http_proxy、https_proxy 及大写形式，再启动 uv run isaaclab train。没有修改容器全局配置。

### 12.2 回放缺少 MoviePy

**表现：** 训练成功；带 --video 的首次回放在创建录制器时退出，并提示安装 moviepy<2。

**处理：** 在 /opt/isaaclab-venv 安装 moviepy 1.0.3。同时安装了 imageio-ffmpeg 0.8.2、proglog 0.1.12，随后 500 步回放和视频生成成功。

### 12.3 Warp CUDA/OpenGL 互操作警告

**表现：** Warp CUDA error 304，随后显示无法注册 GL buffer。

**处理/结果：** Warp 自动退回设备间拷贝；视频仍完整生成。当前不影响训练或这次回放，需要降低渲染开销时再配置图形驱动能力。

其他日志中的 Hub not found、地面材质提示、Newton shape-color FutureWarning 没有阻止训练，本次未对它们做配置改动。

成功训练日志：/mnt/S63UNT0XB06977/.light_workspace/robot/experiments/isaaclab_g1/logs/manual_g1_walk_experiment_2026-11-30.log。

## 13. 这份练习尚未覆盖的内容

1. **参考动作模仿：** 当前 Isaac Lab 3.0.0 容器源码未注册 Isaac-Motion-Tracking-G1，本次没有读取 g1_walk.npz 训练。要做动作跟踪，需要先准备包含该任务的兼容 Isaac Lab 代码和依赖。
2. **多 GPU：** 当前容器只映射一张 GPU，本实验为单卡。多卡需同时在容器启动时映射多张卡，并用 Isaac Lab 分布式训练入口；只增加容器可见设备不会自动并行。[Isaac Lab 多 GPU 文档](https://isaac-sim.github.io/IsaacLab/main/source/features/multi_gpu.html)
3. **策略可靠性：** 本次 checkpoint 仅用于仿真学习和评估，不是经过严格稳定性评估或真机验证的控制器。

如需重复运行，建议每次使用新的 --experiment_name，保留独立训练目录；先复现单卡参数，再一次只调整一个变量（环境数、学习轮数或奖励/命令配置），这样更容易判断变化的影响。

## 参考资料

- [Isaac Lab v3.0.0 发布说明](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0)
- [Isaac Lab G1 动作跟踪指南（滚动更新的 main 文档）](https://isaac-sim.github.io/IsaacLab/main/source/how-to/train_g1_motion_tracking.html)
- [Isaac Lab 多 GPU 训练](https://isaac-sim.github.io/IsaacLab/main/source/features/multi_gpu.html)
