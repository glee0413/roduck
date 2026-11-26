# 机器人仿真平台调研：MuJoCo 与 NVIDIA Isaac

**调研日期：2026-11-25**（官方在线文档，按调研当日可见版本记录；文档页面会随发布更新）

## 结论摘要

- **MuJoCo** 是适合机器人动力学仿真、控制算法验证和强化学习的轻量平台。核心仿真可在无 GPU 的 Linux 容器运行；需要大规模并行训练时，可选 MJX-JAX 或 MuJoCo Warp（MJX-Warp），届时按所选后端配置 GPU 和驱动。
- **Isaac Sim** 是 NVIDIA 的机器人仿真应用，优势在 RTX 渲染、传感器仿真、合成数据、USD 场景和 ROS 2 集成；其资源门槛明显更高，当前官方要求页将 GeForce RTX 4080 列为最低 GPU，并要求至少 32 GB RAM、50 GB SSD。无桌面服务器应使用 headless 容器运行。
- **Isaac Lab** 是机器人学习/训练框架，不等同于 Isaac Sim。最新安装文档的默认路径以 Newton 后端运行，可不安装 Isaac Sim；完整 Isaac Sim / PhysX / RTX 流程则把 Isaac Sim 作为可选依赖，并继承更高的 GPU、驱动和内存要求。
- **Podman 本身并非障碍**：NVIDIA Container Toolkit 官方支持以 CDI 将 GPU 注入 Podman 容器。但“容器正在运行”不代表已有 GPU 设备、图形驱动库、足够内存和磁盘，仍需检查宿主机与容器运行时配置。普通 CPU 容器可先运行 MuJoCo 核心；仅凭 Podman 容器存在，不能判定 Isaac Sim 可用。

## 平台定位与适用性

| 平台 | 定位与主要能力 | 适合的机器人工作 | 主要边界 |
|---|---|---|---|
| MuJoCo | 通用多体动力学引擎，提供 C/C++ 与 Python 接口、MJCF 模型、传感器/执行器和插件；可选择 CPU 核心引擎、MJX-JAX 或 MJX-Warp | 关节机器人、腿足运动、接触动力学、控制器与策略研究、强化学习并行采样 | 核心是物理仿真引擎，需自行组合训练算法、任务环境、ROS 集成和数据流水线；MJX 后端与核心 API/功能并非完全等价 |
| Isaac Sim | 基于 Omniverse/Kit 的机器人仿真应用，包含 PhysX、USD 场景、RTX 渲染和传感器等 | 需要逼真相机/深度/激光雷达数据、场景与材质变化、合成数据、ROS 2 系统闭环测试 | RTX 渲染和传感器需要支持的 NVIDIA RTX GPU；资源与容器图形配置要求高；远程服务器更适合 headless + livestream |
| Isaac Lab | 构建在机器人仿真后端上的开源机器人学习框架，面向强化学习、模仿学习、遥操作和策略后训练；新文档支持 Newton、OV PhysX 等后端以及多种 RL 库 | GPU 并行环境训练、机器人任务和策略评估、连接 RSL-RL/skrl/RL-Games 等学习栈 | 它是训练框架，不是独立的完整可视化仿真应用。采用 Isaac Sim 的 PhysX/RTX 组合时仍须满足 Isaac Sim 前置条件；Newton-only 路线另行评估其后端支持和任务需求 |

MuJoCo 官方将其描述为用于机器人、生物力学、图形、动画和机器学习的通用物理引擎；其核心 Python 包可从 PyPI 安装，`mujoco-core` 仅依赖 NumPy，官方明确将其列为适合 headless 服务器和强化学习训练的最小安装。MJCF 是原生格式，也支持 URDF（表达能力较 MJCF 子集有限）；文档另列出 OpenUSD 支持。 [MuJoCo 概览](https://mujoco.readthedocs.io/en/stable/)、[Python 安装](https://mujoco.readthedocs.io/en/stable/python.html)、[建模格式](https://mujoco.readthedocs.io/en/stable/modeling.html)

MuJoCo 的 GPU 并行路线有两种：MJX-JAX 面向小场景、近似梯度等用途，可运行于 JAX 支持的硬件；MJX-Warp 面向 NVIDIA Warp 后端和大规模并行仿真。官方建议依据场景和特性选择，且记录了 MJX 与标准引擎之间存在的功能差异。因此，不应把“支持 GPU”理解为所有 MuJoCo 工作流都会自动使用 GPU。 [MJX 文档](https://mujoco.readthedocs.io/en/stable/mjx.html)、[MuJoCo 概览中的 GPU 后端](https://mujoco.readthedocs.io/en/stable/overview.html)

Isaac Sim 的显著优势在需要视觉逼真度或传感器数据的任务：官方 RTX 传感器文档说明 RTX LiDAR/Radar 等传感器结合材质与光线交互，传感器需要支持光线追踪的 RTX GPU，多个传感器和高分辨率配置会增加 VRAM 用量；其 ROS 2 Bridge 可发布/订阅 ROS 2 topic 与 service。 [RTX Sensors](https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_rtx.html)、[ROS 2 Bridge API](https://docs.isaacsim.omniverse.nvidia.com/latest/py/index.html)。Isaac Lab 则提供 GPU 并行机器人学习环境和多 RL 库集成，官方建议新项目在没有特殊算法需求时从 RSL-RL 开始。 [Isaac Lab 概览](https://isaac-sim.github.io/IsaacLab/v2.3.1/index.html)、[RL 文档](https://isaac-sim.github.io/IsaacLab/main/source/concepts/reinforcement_learning.html)

## 硬件与容器要求

### MuJoCo

- **核心 CPU 仿真**：可用官方 `mujoco-core` Python wheel 在 Linux 容器中安装运行；核心仿真无需图形上下文。若要使用交互式 Viewer 或渲染，则需另装相应渲染依赖，并配置 GLX/X11、OSMesa 软件渲染或 EGL 硬件渲染。 [Python 安装](https://mujoco.readthedocs.io/en/stable/python.html)、[渲染后端](https://mujoco.readthedocs.io/en/latest/programming/rendering.html)
- **GPU 并行**：MJX-Warp 路径需要 CUDA 能力和 NVIDIA GPU；容器需实际获得 GPU 设备及驱动能力。MJX-JAX 则按 JAX 后端所支持的设备配置。吞吐量、可并行环境数和显存需求依模型与训练配置而定，不能仅由平台名称推定。
- **结论**：如果现有容器没有 GPU 透传，仍可先做 MuJoCo CPU 物理仿真和基础控制/小规模训练；不能据此承诺 GPU 并行训练或硬件加速渲染。

### Isaac Sim / Isaac Lab

截至本次调研，Isaac Sim 官方要求页列出的 x86_64 最低档为 Ubuntu 22.04/24.04 或 Windows 11、4 核 CPU、32 GB RAM、50 GB SSD、GeForce RTX 4080；“Good” 档为 8 核、64 GB RAM、500 GB SSD、RTX 5080；“Ideal” 档为 16 核、64 GB RAM、1 TB NVMe、RTX PRO 6000 Blackwell。官方同时提示 Ubuntu 22.04 支持已弃用，将在后续版本移除。需求页另列最低/推荐/理想 VRAM 为 16/16/48 GB。对于带多相机/RTX 传感器的训练，实际 VRAM 可能需要更高。 [Isaac Sim System Requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)

NVIDIA 推荐在远端 headless 服务器或云端通过 Linux 容器部署 Isaac Sim。官方容器流程列出 NVIDIA 驱动、容器 GPU runtime/toolkit、缓存与数据卷、接受 EULA 和兼容性检查；容器版支持 Python app 与 standalone 示例的 headless 运行。Livestream/WebRTC 需要 host networking 和对应端口；容器 GUI 不适合无本地显示器的 headless 主机。官方示例使用 Docker，因此在 Podman 上应单独验证 GPU 注入、图形能力和网络配置。 [Isaac Sim Container Installation](https://docs.omniverse.nvidia.com/app_isaacsim/app_isaacsim/install_advanced.html)

## `lh202` / `roduck_agent` 实测结果

以下为 2026-11-25 经 SSH 只读检查所得；安装与配置尚未执行。

| 检查项 | 实测 | 对安装的影响 |
|---|---|---|
| 主机系统/架构 | Ubuntu 24.04.5 LTS，x86_64，Linux 7.0.0-43 | 满足 Isaac Sim 当前列出的主机 OS 范围 |
| CPU 与内存 | 两个 NUMA 节点、CPU 编号覆盖 0–127；503 GiB RAM | 资源充足，RAM 高于 Isaac Sim 官方理想档 64 GB；CPU 编号不是实体核心数的精确报告 |
| GPU | 4 × NVIDIA L20，每卡 46,068 MiB，compute capability 8.9 | 主机具备可用于机器人仿真的 NVIDIA GPU；NVIDIA 的官方 Baidu AIHC 部署页将 L20 列为 Isaac Sim 推荐 GPU，仍应运行官方 compatibility checker 验证具体镜像与传感器场景 |
| 驱动 | 595.91.07 | 高于 Isaac Sim 要求页列出的 Linux 测试驱动 595.58.03 |
| 磁盘 | `/` 总计 438 GB、可用 369 GB | 高于最低 50 GB，但少于官方 Good 档建议的 500 GB SSD；安装镜像、缓存和 USD 资产会继续消耗空间 |
| Podman / NVIDIA Toolkit | Podman 4.9.3，`crun`；Toolkit Base 1.20.2；主机有 4 × L20 | Toolkit 与 CDI 已存在，但 Toolkit 生成的 schema 0.7.0 被 Podman 4.9.3 拒绝（`additionalGids` 字段）；GPU 容器当前不可用。需设置旧 schema 兼容 flag 并刷新 CDI，见[安装记录](infrastructure/lh202-podman-4.9.3-nvidia-gpu.md) |
| 现有容器镜像与挂载 | `localhost/code_agent:v2`；工作区 bind mount；inspect 未显示设备直通 | 现有容器不是仿真专用镜像，且未注入 NVIDIA 设备 |
| 容器系统与 GPU | Ubuntu 26.04.1、x86_64、Python 3.14.4；无 `/dev/nvidia*`、`nvidia-smi` 或 NVIDIA 驱动库 | 当前容器不满足 Isaac Sim 所需系统范围，也不能使用 GPU；无法在此容器状态下运行 Isaac Sim/RTX 或 GPU 版 MJX |

### 对当前容器的结论

- **MuJoCo CPU 核心：可以安装和运行。** 当前架构为 Linux x86_64，容器有 Python，宿主 CPU/内存资源充足；其主物理引擎不要求 GPU 透传。实际选择具体训练库时需另核对 Python 3.14 兼容性，尤其是 MuJoCo 以外的依赖。容器出站网络未在本次检查中验证。
- **MuJoCo GPU 批量训练：主机硬件可行，当前容器暂不可行。** 主机 Toolkit 已安装，但 Podman 4.9.3 与当前 CDI schema 不兼容；需先应用旧 schema 兼容设置并通过 GPU 冒烟测试，再在需要 GPU 的容器中声明 CDI 设备，验证所选 MJX-JAX 或 MJX-Warp 栈。
- **Isaac Sim / Isaac Sim 后端的 Isaac Lab：主机硬件基本满足，当前容器不满足。** 主机 Ubuntu、内存、L20 和驱动条件良好，但当前容器 Ubuntu 26.04 不在 Isaac Sim 官方支持的 Ubuntu 22.04/24.04 范围内，且没有 GPU 透传。Podman CDI 可用于解决设备注入，单独安装 GPU 用户态库也不能替代受支持的容器系统和完整图形栈。
- **推荐部署形态：** 保留 `roduck_agent` 做开发/编排；由主机管理员配置 Podman CDI，另起一个基于 NVIDIA 官方 `nvcr.io/nvidia/isaac-sim:6.2.0`（再按兼容矩阵搭配 Isaac Lab）的专用仿真容器，并挂载项目、模型、数据、缓存目录。Isaac Sim 官方容器流程面向远端 headless Linux 主机；若采用 livestream，还需按官方文档配置 host networking、端口与宿主防火墙。拉取 NGC 镜像前应确认网络访问和对应条款/EULA；不要在没有镜像备份和重建方案时替换当前 agent 容器。
- **若先快速起步：** 可在当前容器中单独创建 MuJoCo CPU 环境，验证机器人模型、控制和任务定义；等 CDI/GPU 容器通过验证后再迁移高并行训练或 Isaac 工作流。

Isaac Lab 最新 `main` 安装文档把 Isaac Sim 列为可选项：Newton 默认路径使用 Python 3.12、Ubuntu 22.04+（另有 Windows 和 Linux aarch64 路径），GPU 训练要求所选 Newton solver 与 PyTorch 支持的 CUDA GPU；文档所述默认 CUDA 13 栈要求 Turing 或更新架构。要走 Isaac Sim 6.2 / PhysX 工作流，则需 `isaacsim` extra，Linux wheel 要求 GLIBC 2.35+，并建议 x86_64 工作站至少 32 GB RAM、16 GB VRAM 和受支持 RTX GPU。 Isaac Sim 5.1 及更早版本不受此当前安装文档支持。 [Isaac Lab Installation](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html)

Podman 的 GPU 支持可通过 NVIDIA Container Toolkit/CDI 提供。NVIDIA 推荐 Podman 使用 CDI，示例为 `podman run --device nvidia.com/gpu=all ...`；但 schema 0.7 要求 Podman 5.1.0+。lh202 当前为 Podman 4.9.3，需使用 Toolkit 的 `no-additional-gids-for-device-nodes` 兼容选项。本次 rootless GPU 容器冒烟测试复现了 schema 不兼容，待有 sudo 权限的管理员刷新 CDI 后复测。 [NVIDIA CDI Support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.20.2/cdi-support.html)、[Toolkit 1.20.0 Release Notes](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.20.0/release-notes.html)、[lh202 配置记录](infrastructure/lh202-podman-4.9.3-nvidia-gpu.md)

## 对目标部署的判断方法

判断现有 `roduck_agent` 容器“是否满足安装需求”应先采集并对照以下事实，而不能仅凭其基于 Podman 判断：

1. **主机与容器架构/OS**：`uname -m`、发行版与版本；Isaac Sim 工作流优先核对 x86_64 Ubuntu 22.04/24.04 及当前 Isaac Sim 对应版本的 GLIBC/Python 约束。
2. **GPU 与驱动**：主机 `nvidia-smi`、GPU 型号/显存/驱动；容器内 `nvidia-smi` 与 `/dev/nvidia*`；Podman GPU CDI 是否配置并可用。Isaac Sim 需符合其 RTX 型号、VRAM 和驱动要求；无 GPU 透传则不满足 Isaac Sim/Isaac Lab GPU 工作流。
3. **CPU、RAM 与存储**：宿主与容器可用 CPU/内存上限、`df -h`、工作目录所在卷空间。Isaac Sim 至少按官方最低档核对 32 GB RAM、50 GB SSD，实际项目按理想档和资产/缓存增长留量；仅有容器层可写空间不足以代表有长期数据卷。
4. **容器运行条件**：确认 rootless/rootful、SELinux/CDI、所需网络出站和数据卷权限；远端可视化采用 headless + livestream，不依赖不存在的本地图形桌面。

由此可作分阶段选择：

- 以机器人关节动力学、策略训练、控制器迭代为首要目标，先用 MuJoCo 验证模型与任务；若 CPU 资源不足或要并行采样，再评估 MuJoCo Warp/JAX 和 GPU 透传。
- 以视觉感知、RTX LiDAR/Camera、合成数据、逼真场景或与 ROS 2 栈联合测试为首要目标，选择 Isaac Sim；训练策略则搭配 Isaac Lab。先确认 GPU、驱动、RAM、磁盘、容器 CDI 均达标。
- 如果 GPU 规格低于 Isaac Sim 最低档，但有 CUDA GPU，可评估 Isaac Lab 的 Newton-only 路线或 MuJoCo GPU 后端；这不提供 Isaac Sim 的 RTX 场景与传感器能力，具体是否适合仍取决于任务。

## 参考资料与日期

以下均为项目维护方的一手文档；“访问日期”统一为 **2026-11-25**。滚动文档的发布日期/最后更新日并非所有页面都明确展示，因此不将抓取时间冒充发布日。 Isaac Lab 使用 `main` 文档时，建议实际部署时固定发布 tag 与 Isaac Sim 版本并重新核对兼容矩阵。

| 资料 | 页面版本/文档日期信息 | 用途 |
|---|---|---|
| [MuJoCo 文档总览](https://mujoco.readthedocs.io/en/stable/) | stable 文档；访问 2026-11-25 | 平台定位、后端概述 |
| [MuJoCo Python](https://mujoco.readthedocs.io/en/stable/python.html) | stable 文档；访问 2026-11-25 | 安装、core package/headless |
| [MuJoCo MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) | stable 文档；访问 2026-11-25 | JAX 与 Warp 后端 |
| [MuJoCo 渲染](https://mujoco.readthedocs.io/en/latest/programming/rendering.html) | latest 文档；访问 2026-11-25 | Linux 图形/无头渲染 |
| [MuJoCo 建模](https://mujoco.readthedocs.io/en/stable/modeling.html) | stable 文档；访问 2026-11-25 | MJCF、URDF、USD |
| [Isaac Sim 系统要求](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) | latest 文档；访问 2026-11-25 | OS、GPU、内存、存储 |
| [Isaac Sim 容器安装](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_container.html) | Isaac Sim 6.2.0 示例；访问 2026-11-25 | headless 容器部署 |
| [NVIDIA Baidu AIHC 部署说明](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_advanced_cloud_setup_baidu.html) | 页面更新 2026-10-14；访问 2026-11-25 | 官方列出的 L20 推荐部署配置 |
| [Isaac Lab 安装](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) | main 文档；列出 Isaac Sim 6.2 与 Isaac Lab 3.0.0 生态；访问 2026-11-25 | Newton / Isaac Sim 可选依赖、平台要求 |
| [Isaac Lab 强化学习](https://isaac-sim.github.io/IsaacLab/main/source/concepts/reinforcement_learning.html) | main 文档；访问 2026-11-25 | 学习算法支持 |
| [Isaac Sim RTX Sensors](https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_rtx.html) | latest 文档；访问 2026-11-25 | RTX 传感器能力与显存约束 |
| [Isaac Sim ROS 2 Bridge API](https://docs.isaacsim.omniverse.nvidia.com/latest/py/index.html) | latest 文档；访问 2026-11-25 | ROS 2 通信接口 |
| [NVIDIA Container Toolkit CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) | latest 文档；访问 2026-11-25 | Podman GPU 注入 |
