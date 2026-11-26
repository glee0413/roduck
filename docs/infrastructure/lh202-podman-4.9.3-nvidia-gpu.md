# lh202：Podman 4.9.3 使用 NVIDIA GPU

检查日期：2026-11-25

## 目标与结论

为 `lh202` 上的 rootless Podman 4.9.3 配置 NVIDIA CDI，使后续 GPU 容器可使用 `--device nvidia.com/gpu=all`。Podman 4.9.3 能识别 CDI 设备请求，但当前 Toolkit 自动生成的 CDI schema 为 0.7.0；该版本 Podman 不能解析其中的 `additionalGids` 字段，实际启动测试失败。应让 NVIDIA CDI refresh 服务生成兼容旧版 Podman 的 spec，再做容器验证。

## 已检查状态

- 主机：Ubuntu 24.04，x86_64；Podman 4.9.3，rootless，OCI runtime 为 `crun`。
- GPU：4 × NVIDIA L20；主机驱动 595.91.07，`nvidia-smi` 可列出四张卡。
- NVIDIA Container Toolkit：`nvidia-container-toolkit-base` 1.20.2 已安装，提供 `/usr/bin/nvidia-ctk`；`nvidia-cdi-refresh.service` 已启用，`/usr/bin/nvidia-cdi-hook` 存在。
- 自动刷新目前生成 `/var/run/cdi/nvidia.yaml`，其 `cdiVersion` 是 `0.7.0`。
- 使用 CUDA 冒烟镜像执行 `podman run --rm --device nvidia.com/gpu=all ... nvidia-smi -L`，Podman 日志报告 `unknown field "additionalGids"`，随后报 `unresolvable CDI devices nvidia.com/gpu=all`。这证实当前 GPU 容器尚不能运行。
- `/tmp/nvidia-493-cdi.yaml` 是之前生成的临时兼容文件，schema 为 `0.5.0`。它没有被安装到系统 CDI 搜索目录。
- `roduck_agent` 仍在运行，没有被停止、重建或修改。

## 兼容配置步骤

Toolkit 1.20.x 的 CDI refresh 支持从 `/etc/nvidia-container-toolkit/nvidia-cdi-refresh.env` 读取生成选项。为其添加兼容开关并刷新系统 CDI：

```bash
sudo cp -a /etc/nvidia-container-toolkit/nvidia-cdi-refresh.env \
  "/etc/nvidia-container-toolkit/nvidia-cdi-refresh.env.bak.$(date +%Y%m%d%H%M%S)"
echo 'NVIDIA_CTK_CDI_GENERATE_FEATURE_FLAGS=no-additional-gids-for-device-nodes' \
  | sudo tee -a /etc/nvidia-container-toolkit/nvidia-cdi-refresh.env
sudo systemctl daemon-reload
sudo systemctl restart nvidia-cdi-refresh.service
```

确认生成的 spec 中不再出现 0.7 新增的字段，再以普通用户 `gaoliang` 验证 GPU 容器：

```bash
grep -E 'cdiVersion|additionalGids' /var/run/cdi/nvidia.yaml
nvidia-ctk cdi list
podman run --rm --device nvidia.com/gpu=all \
  docker.io/nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi -L
```

成功标准：`nvidia-smi -L` 在容器中列出宿主机的 4 张 L20。重启 toolkit 或驱动刷新后，检查自动生成文件仍采用兼容格式；env 设置会被 refresh 服务用于后续 CDI 更新。

## 本次执行边界与后续

本次会话的 SSH 用户为 `gaoliang`，`sudo -n true` 返回 1，表示当前没有可用的免密 sudo。因而没有写入 root 管理的 refresh 环境文件、没有重启 systemd 服务，也没有改动 `/var/run/cdi/nvidia.yaml`。Toolkit 已经安装，不需要再次装包；兼容配置和最终 GPU 容器冒烟测试需要有 sudo 权限的管理员执行上述命令。

CUDA 冒烟镜像 `docker.io/nvidia/cuda:12.8.1-base-ubuntu24.04` 已通过服务器代理拉取到 `gaoliang` 的 rootless Podman 镜像存储。失败测试使用 `--rm`，临时容器已自动清理；镜像保留以供后续复测。

## `llm_train` 启动错误排查

2026-11-25 又检查了用户提供的 NVIDIA runtime 启动命令：失败的 `llm_train` 容器留在 `Created` 状态，inspect 中保存着 conmon JSON 解析错误。该错误是外层提示，实际根因来自 NVIDIA runtime。

对命令做单项对照后确认：使用 `--runtime=/usr/bin/nvidia-container-runtime` 和 `NVIDIA_VISIBLE_DEVICES=nvidia.com/gpu=all` 时，移除 `--userns=keep-id` 可以启动并在容器中列出四张 L20；只加回 `--userns=keep-id` 就失败，runtime 给出：

```text
/usr/bin/nvidia-container-runtime: mount_setattr `/run/nvidia-persistenced/socket`: Operation not permitted
```

因此在这台 rootless Podman 4.9.3 主机上，不要把 `--userns=keep-id` 与 NVIDIA runtime 组合使用。后续启动测试应先省略该选项；GPU 之外确实需要特殊用户映射时，再单独评估 CDI 方案。此前记录的原生 Podman CDI schema 0.7.0 与 Podman 4.9.3 不兼容问题仍存在。

## 参考资料

- [NVIDIA Container Toolkit 1.20.0 Release Notes](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.20.0/release-notes.html)：0.7.0 schema 支持版本矩阵列出 Podman 需 5.1.0 或更高；旧版本应生成兼容 spec。
- [NVIDIA Container Toolkit 1.20.2 CDI Support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.20.2/cdi-support.html)：CDI 设备命名、Podman 示例、自动刷新服务及 refresh env 文件。
- [NVIDIA Container Toolkit 1.20.2 Troubleshooting](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.20.2/troubleshooting.html)：`no-additional-gids-for-device-nodes` feature flag 的使用方法。
- [NVIDIA Container Toolkit 1.12.1 Install Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/1.12.1/install-guide.html)：明确说明 Podman 自 4.1.0 起支持通过 `--device` 使用 CDI。
- [Podman 4.9.3 `podman run` 手册](https://docs.podman.io/en/v4.9.3/markdown/podman-run.1.html)：Podman 4.9.3 的设备参数文档。
