# lh202：Podman 部署 Isaac Sim 6.2.0

检查日期：2026-11-27

## 当前状态

- 主机：`lh202`，Ubuntu 24.04，x86_64；rootless Podman 4.9.3，默认 OCI runtime 为 `crun`。
- GPU：4 × NVIDIA L20；宿主驱动 `595.91.07`。
- 镜像：`nvcr.io/nvidia/isaac-sim:6.2.0`。
- 运行容器：`isaac-sim-620`，以 `./runheadless.sh -v` 启动 headless WebRTC 应用。
- 最终验证：Podman 状态为 `Up`、健康状态为 `healthy`；日志包含 `Isaac Sim Full Streaming App is loaded.`；容器能看到 4 张 L20。
- 工作区：宿主机 `/home/gaoliang/conspace/robot` 以读写方式映射到容器 `/workspace`。
- 容器内匿名遥测通过 `OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1` 关闭；未设置可选的 `PRIVACY_CONSENT=Y`。

## 宿主机 NVIDIA 图形和视频驱动库

仅安装 headless/compute 驱动时，容器可以运行 `nvidia-smi`，但这不代表 Vulkan RTX 渲染或 NVENC 视频编码可用。Isaac Sim 6.2.0 容器需要匹配宿主驱动版本的图形库和编码库。

本机额外安装了与驱动 `595.91.07` 匹配的软件包：

```text
libnvidia-gl-595-server=595.91.07-0ubuntu0.24.04.1
libnvidia-encode-595-server=595.91.07-0ubuntu0.24.04.1
```

检查方式：

```bash
dpkg -l | grep -E 'libnvidia-(gl|encode)-595-server'
ldconfig -p | grep -E 'libGLX_nvidia|libnvidia-encode'
```

`libnvidia-gl-595-server` 提供 Vulkan/GLX 图形驱动库；`libnvidia-encode-595-server` 提供 NVENC 编码库。使用 `runheadless.sh` 的 WebRTC 流还需要 `video` 驱动能力。

## 容器启动命令

容器通过 NVIDIA Container Runtime 暴露全部 GPU，使用 host 网络支持官方 WebRTC headless 流媒体工作流。容器以镜像默认用户 `1234:1234` 运行，不要添加 `--userns=keep-id`：在此主机的 rootless Podman 环境中，该选项与 NVIDIA Runtime 组合会触发 `mount_setattr ... Operation not permitted`，并导致 conmon 创建错误。

```bash
podman run -d \
  --name isaac-sim-620 \
  --hostname isaac-sim-620 \
  --network=host \
  --runtime=/usr/bin/nvidia-container-runtime \
  --security-opt=label=disable \
  --shm-size=16g \
  -e ACCEPT_EULA=Y \
  -e OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1 \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,video \
  -v /home/gaoliang/conspace/robot:/workspace:rw \
  -u 1234:1234 \
  --entrypoint /bin/bash \
  nvcr.io/nvidia/isaac-sim:6.2.0 \
  -lc './runheadless.sh -v'
```

`ACCEPT_EULA=Y` 接受 NVIDIA Omniverse License Agreement；该许可已由用户确认。匿名数据采集通过 `OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1` 显式关闭。`NVIDIA_DRIVER_CAPABILITIES` 的作用：

- `compute`、`utility`：CUDA/OpenCL 及 `nvidia-smi`/NVML。
- `graphics`：Vulkan/GLX 渲染。
- `video`：视频编解码器，包括本工作流使用的 NVENC。

Podman rootless 用户映射中，容器 UID 1234 对应宿主 UID 232305。为让该用户写入 `/workspace`，宿主目录添加了针对 UID 232305 的 access ACL 和 default ACL；目录所有者仍为 `gaoliang`。检查 ACL：

```bash
getfacl -cp /home/gaoliang/conspace/robot
```

工作区挂载是持久的；Isaac Sim 自身的 Kit/cache/config/logs 仍写入容器可写层。宿主机下已存在的 `/home/gaoliang/conspace/robot/isaac-sim/{cache,config,data,logs,pkg}` 子目录目前没有单独映射到 Isaac Sim 的缓存路径。

## 启停和查看状态

```bash
# 查看容器和健康状态
ssh lh202 'podman ps --filter name=isaac-sim-620'
ssh lh202 'podman inspect isaac-sim-620 --format "{{.State.Status}} {{.State.Health.Status}}"'

# 查看启动日志
ssh lh202 'podman logs -f isaac-sim-620'

# 进入容器
ssh -t lh202 'podman exec -it isaac-sim-620 bash'

# 停止/启动
ssh lh202 'podman stop isaac-sim-620'
ssh lh202 'podman start isaac-sim-620'
```

健康检查等待 Kit 日志包含 `App is loaded.`；首次启动和 shader/cache 初始化可能需要数分钟。官方 headless WebRTC 默认使用 TCP `49100`（信令）和 UDP `47998`（媒体），防火墙需允许相应端口。此容器使用 `--network=host`，端口直接绑定主机网络。

## 排错记录

1. **conmon JSON 错误 / `mount_setattr` 失败**：与此主机的 rootless NVIDIA Runtime 和 `--userns=keep-id` 组合有关。移除 `--userns=keep-id`；通过目标目录 ACL 保留工作区写权限。
2. **CDI 设备不可解析**：Toolkit 1.20.2 生成的 `/var/run/cdi/nvidia.yaml` 使用 CDI schema `0.7.0` 并包含 `additionalGids`；Podman 4.9.3 无法解析该字段，报告 `unresolvable CDI devices nvidia.com/gpu=all`。本次容器使用 NVIDIA Runtime，不使用 Podman CDI 参数。
3. **Vulkan `ERROR_INCOMPATIBLE_DRIVER`**：容器最初只有 `compute,utility`，随后发现宿主机缺少匹配版本的 `libnvidia-gl-595-server`。安装图形库并加入 `graphics` 能力后，容器内出现 `libGLX_nvidia.so.0`，Vulkan 初始化错误消失。
4. **WebRTC `NVST_DISCONN_SERVER_VIDEO_ENCODER_INIT_DLL_LOAD_FAILED`**：宿主机缺少 `libnvidia-encode-595-server`，且容器没有 `video` 能力。安装匹配版本编码库并在启动参数加入 `video` 后，编码器错误消失。
5. **健康状态仍为 `starting`**：镜像健康检查设置 180 秒启动宽限期，并在 Kit 日志出现 `App is loaded.` 后才变为 `healthy`。最终容器日志确认 `Isaac Sim Full Streaming App is loaded.`，健康状态为 `healthy`。

排错时创建的旧容器保留为已停止实例：

```text
isaac-sim-620-before-graphics-20261127
isaac-sim-620-failed-graphics-20261127
isaac-sim-620-failed-no-gl-20261127
isaac-sim-620-failed-nvenc-20261127
```

这些诊断容器均已停止；宿主机 `/home/gaoliang/conspace/robot` 工作区未删除。

## 参考资料

- [Isaac Sim 6.2.0 Container Installation](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_container.html)：容器启动、headless livestream、缓存目录、健康日志和端口说明。
- [NVIDIA Container Toolkit: Specialized Configurations](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)：`NVIDIA_DRIVER_CAPABILITIES` 中 `graphics`、`video` 的用途。
- [Isaac Sim Data Collection & Usage](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/common/data-collection.html)：Kit 容器通过 `OMNI_TELEMETRY_DISABLE_ANONYMOUS_DATA=1` 关闭匿名遥测。
- [`lh202-podman-4.9.3-nvidia-gpu.md`](lh202-podman-4.9.3-nvidia-gpu.md)：本机 Podman/NVIDIA Runtime 及 CDI 兼容性记录。
