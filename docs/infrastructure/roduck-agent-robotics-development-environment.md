# `roduck_agent` 机器人开发环境组件建议

调研及环境检查日期：2026-11-27

## 结论

推荐以 **ROS 2 Lyrical Luth + Gazebo Jetty + `ros2_control`** 作为机器人软件开发和 CPU 仿真的基础栈。按机器人类型再加 MoveIt 2（机械臂）或 Nav2（移动机器人）；MuJoCo 适合作为控制和强化学习仿真的可选引擎。当前容器没有 GPU 透传或图形显示接口，因此不应把 Isaac Sim、GPU 并行仿真或 RViz/Gazebo GUI 当作本容器的基础依赖。

## 当前环境实测

通过 `ssh lh202` 只读检查 `roduck_agent`：

- 镜像：`localhost/code_agent:v2`；容器配置用户 `1000:1000`。
- 系统：Ubuntu 26.04.1 LTS，x86_64；Python 3.14.4。
- 已有：`git`、`gcc`、`g++`；没有 Python `pip`。
- 未发现：`cmake`、`colcon`、`ros2`、`gz`，以及 Python 模块 `mujoco`、`gymnasium`、`torch`、`numpy`、`jax`。
- apt 源目前只有 Ubuntu 源，尚未配置 ROS 软件源；容器内 `sudo -n true` 失败，需要交互式 sudo 凭据或管理员协助添加 ROS 源和安装系统包。
- 容器没有 `/dev/nvidia*`，`DISPLAY` 未设置，`/tmp/.X11-unix` 中没有 X11 socket。
- 目前只挂载了 `/home/gaoliang/workspace` 到 `/home/agent/workspace`；没有挂载 `/mnt/S63UNT0XB06977/.light_workspace`。

这意味着当前容器适合先配置 ROS 和无头 CPU 仿真；依赖 GPU 的流程和 GUI 可视化需要单独配置运行环境。容器用户为普通 UID，apt 安装还需要确认能否在容器内取得 root 权限。

## 推荐组件

| 优先级 | 组件 | 用途与建议 |
|---|---|---|
| 基础 | ROS 2 Lyrical Luth | Ubuntu 26.04 是 Lyrical 的 Tier 1 平台；Lyrical 支持 Python 3.12–3.14，是 LTS 并支持至 2031 年 5 月。对当前系统使用匹配的 ROS 发行版，不要把 Jazzy 的 Ubuntu 24.04 deb 包直接装进来。[官方发布说明](https://discourse.openrobotics.org/t/ros-2-lyrical-luth-released/55021)、[Lyrical 平台及语言版本表](https://github.com/ros2/ros2_documentation/blob/rolling/source/Get-Started/Releases/lyrical/supported-platforms.rst) |
| 基础 | `ros-lyrical-ros-base`、`ros-dev-tools` 或等价开发工具包 | ROS 通信、launch、消息及常用命令行功能；开发工具包含/配套 `colcon`、`rosdep`、`vcstool`。构建系统依赖 `cmake`、编译器和 `build-essential`。MoveIt 官方开发指南也要求 `rosdep`、`colcon`、`vcstool`。[MoveIt 构建指南](https://moveit.picknik.ai/main/doc/tutorials/getting_started/getting_started.html) |
| 基础 | URDF/Xacro、`robot_state_publisher`、`tf2`、`joint_state_publisher` | 描述连杆/关节、展开模型宏、发布机器人坐标变换。`robot_state_publisher` 读取 URDF 和 `/joint_states` 后发布 TF；真实硬件或 `ros2_control` 会提供关节状态时，不需要用虚拟状态发布器代替它们。[robot_state_publisher](https://github.com/ros/robot_state_publisher)、[Xacro](https://github.com/ros/xacro) |
| 基础 | `rosbag2` | 记录与回放 topic、传感器和控制数据，便于复现问题及构建数据集；官方说明它随 `ros-base` 安装。[rosbag2](https://github.com/ros2/rosbag2) |
| 推荐 | `ros-lyrical-ros2-control`、`ros-lyrical-ros2-controllers` | 统一模拟硬件和实体硬件接口，使用标准控制器；适合关节机械臂、底盘和夹爪。硬件驱动仍需按具体机器人选择。[ros2_control 安装和架构](https://control.ros.org/lyrical/doc/getting_started/getting_started.html) |
| 推荐 | `ros-lyrical-ros-gz`（官方组合为 Gazebo Jetty）及 `ros-lyrical-gz-ros2-control` | 需要 ROS topic 与仿真、控制器闭环时安装。Gazebo 官方将 Ubuntu 26.04 + ROS 2 Lyrical + Gazebo Jetty 列为新用户推荐组合；`gz_ros2_control` 把 ROS 控制器接入 Gazebo Sim。[ROS/Gazebo 版本组合](https://gazebosim.org/docs/ionic/ros_installation/)、[`gz_ros2_control`](https://control.ros.org/lyrical/doc/gz_ros2_control/doc/index.html) |
| 按需 | MuJoCo 官方 Python 包 `mujoco` | 适合轻量物理仿真、控制器研究和强化学习。MuJoCo 3.8 起支持 Python 3.14；CPU 仿真不要求容器有 NVIDIA GPU。若需要 MJX-Warp/GPU 批量训练，再用能透传 GPU 的专用容器。不要使用已弃用的 `mujoco-py`。[MuJoCo Python 支持变更](https://mujoco.readthedocs.io/en/3.17.0/changelog.html)、[MuJoCo 官方安装说明](https://github.com/google-deepmind/mujoco#installation) |

## 按机器人类型选装

- **移动机器人**：加入 Nav2（`ros-lyrical-navigation2`、`ros-lyrical-nav2-bringup`）、SLAM 与底盘驱动。Nav2 官方 Lyrical 文档提供发行版二进制安装路径；具体 SLAM、激光雷达、底盘包应根据硬件选择。[Nav2 Lyrical Quickstart](https://docs.nav2.org/lyrical/getting_started/quickstart/quickstart/)
- **机械臂/抓取**：加入 MoveIt 2、OMPL 规划器及对应的 `ros2_control` 控制器。MoveIt 2 的 Lyrical deb 包已发布；但官方入门指南仍主要以 Ubuntu 22.04/24.04 为主，并推荐 Jazzy + Ubuntu 24.04 以获得最顺畅的安装体验。可以在当前 Lyrical 容器中尝试发行版二进制，同时先验证所用机器人配置和驱动。[MoveIt Lyrical 发布记录](https://github.com/ros2-gbp/moveit2-release)、[MoveIt 安装指南](https://moveit.picknik.ai/main/doc/tutorials/getting_started/getting_started.html)
- **相机/深度/点云**：按传感器加入 `image_pipeline`、`cv_bridge`、OpenCV 或 PCL；不需要在基础镜像中预装所有视觉依赖。
- **MuJoCo + ROS 控制闭环**：可选 `ros-lyrical-mujoco-ros2-control`。其 Lyrical 文档列出 Ubuntu 二进制安装方法，但同一页面的支持矩阵没有列出 Lyrical；应先验证包和 demo，再把它作为关键工作流依赖。[MuJoCo ROS 2 Control](https://control.ros.org/lyrical/doc/mujoco_ros2_control/doc/index.html)
- **可视化**：RViz 2 用于显示机器人状态、TF 和点云。[RViz 2](https://github.com/ros2/rviz)。当前容器没有 `DISPLAY`、X11 socket 或 GPU；建议在有桌面的开发机运行 RViz，通过 ROS 2 网络连接服务器。Gazebo 可以无 GUI 启动，但需要图形窗口时也应在有显示能力的环境运行。[Nav2 headless 示例](https://docs.nav2.org/lyrical/getting_started/quickstart/quickstart/)
- **强化学习/大模型**：不建议把 PyTorch、CUDA 训练栈重复装入 `roduck_agent`。当前容器没有 GPU；GPU 训练可沿用已验证的 `llm_train_2605`，或之后建立专用机器人训练容器。

## 建议分阶段配置

1. **先建 ROS 基础工作区**：Lyrical `ros-base`、ROS 开发工具、URDF/Xacro、TF、`robot_state_publisher` 和 rosbag2；补齐 `cmake`。
2. **确定机器人类型后加控制包**：机械臂/关节机构或底盘选择 `ros2_control` 和相应控制器；同时安装 Gazebo Jetty 与 `ros_gz` 做 CPU 无头仿真。
3. **再加专用能力**：移动机器人加 Nav2；机械臂加 MoveIt 2；学习/动力学实验加 MuJoCo。
4. **持久化数据**：需要把模型、bag、仿真资产、checkpoint 放到数据盘时，将 `/mnt/S63UNT0XB06977/.light_workspace` bind mount 到容器。当前 `roduck_agent` 没有这个挂载，直接写容器文件系统的数据在容器重建时不可靠；运行中的容器也不能直接追加 bind mount，需新建/重建容器时配置。

## 暂不建议

- 不要在 `roduck_agent` 中安装 Isaac Sim：本容器当前没有 GPU 设备和显示接口，Isaac Sim 应采用独立 NVIDIA 仿真镜像，并先验证 GPU runtime、显存和驱动。
- 不要一开始同时安装 Nav2、MoveIt、完整桌面、多个仿真器和所有传感器驱动。先根据机器人形态选择组件，以减少依赖冲突和镜像体积。
- 不要把临时 Python `pip install` 直接混入 ROS 系统 Python 环境；需要 ROS 可见的 Python 包优先用对应 ROS deb，非 ROS Python 依赖用隔离虚拟环境，并验证与 Python 3.14 的兼容性。

本次只检查环境并给出方案，**没有在 `roduck_agent` 中安装或修改软件**。

## 一手资料

- [ROS 2 Lyrical Luth 发布说明与平台支持](https://discourse.openrobotics.org/t/ros-2-lyrical-luth-released/55021)
- [ROS 2 官方安装文档](https://docs.ros.org/en/lyrical/Installation.html)
- [Gazebo 官方 ROS 发行版组合](https://gazebosim.org/docs/ionic/ros_installation/)
- [`ros2_control` Lyrical 文档](https://control.ros.org/lyrical/doc/getting_started/getting_started.html)
- [`gz_ros2_control` Lyrical 文档](https://control.ros.org/lyrical/doc/gz_ros2_control/doc/index.html)
- [Nav2 Lyrical Quickstart](https://docs.nav2.org/lyrical/getting_started/quickstart/quickstart/)
- [MoveIt 2 Getting Started](https://moveit.picknik.ai/main/doc/tutorials/getting_started/getting_started.html)
- [MoveIt 2 Lyrical release repository](https://github.com/ros2-gbp/moveit2-release)
- [`mujoco_ros2_control` Lyrical 文档及支持矩阵](https://control.ros.org/lyrical/doc/mujoco_ros2_control/doc/index.html)
- [MuJoCo Python bindings](https://mujoco.readthedocs.io/en/stable/python.html)
- [ROS 2 `rosbag2`](https://github.com/ros2/rosbag2)
- [ROS 2 `robot_state_publisher`](https://github.com/ros/robot_state_publisher)
