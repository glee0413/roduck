# lh202：Unitree G1 Isaac Lab 训练容器

检查日期：2026-11-29

## 当前状态

- 容器：`isaaclab_g1_train`，当前运行中。
- 镜像：`nvcr.io/nvidia/isaac-lab:3.0.0-kitless`。
- 机器人资产：`/home/gaoliang/conspace/robot/assets/robots/unitree_g1`，以只读方式挂载到容器 `/workspace/assets`。
- 训练数据、日志和 UV/Warp 缓存位于 `/mnt/S63UNT0XB06977/.light_workspace/robot` 下的持久化目录。
- 当前容器设置了一个 `CUDA_VISIBLE_DEVICES` UUID，实际只分配 **1 张 GPU**。
- GPU 启动脚本：[start-isaaclab-g1-train.sh](../../scripts/lh202/start-isaaclab-g1-train.sh)。服务器工作区原有脚本与仓库版本一致。

## GPU 数量与选择

`lh202` 有 4 张 NVIDIA L20，主机索引为 `0` 至 `3`。脚本通过逗号分隔的 `GPU_IDS` 指定设备；可选 1 至 4 张，GPU 数量就是列表中的索引数。默认值是 `1`，即选择主机索引 1 的一张卡。容器内的 GPU 会重新编号，通常从 `GPU 0` 开始；训练任务看到的卡号不等于主机索引。

```bash
# 默认：只分配主机 GPU 1（1 张）
ssh lh202 'bash -s' < scripts/lh202/start-isaaclab-g1-train.sh

# 分配主机 GPU 0 和 1（2 张）
ssh lh202 'GPU_IDS=0,1 bash -s' < scripts/lh202/start-isaaclab-g1-train.sh

# 分配全部 4 张卡
ssh lh202 'GPU_IDS=0,1,2,3 bash -s' < scripts/lh202/start-isaaclab-g1-train.sh

# 只检查配置，不启动或修改容器
ssh lh202 'GPU_IDS=0,1 bash -s -- --dry-run' < scripts/lh202/start-isaaclab-g1-train.sh
```

脚本会在主机检查 GPU 设备节点、将索引解析为 UUID，并仅把所选 `/dev/nvidiaN` 设备传入容器。它不删除或替换已有容器：如果 `isaaclab_g1_train` 已存在但 GPU 映射和请求不同，脚本会报错并保留容器原状。**因此当前运行容器仍使用 1 张卡；选择不同数量前需要有计划地重建容器**，这份脚本会拒绝自动重建。训练程序还必须启用相应的多 GPU 并行逻辑；仅暴露多张卡不会自动把工作分摊到多卡。

## 日常使用

```bash
ssh lh202 'podman ps --filter name=isaaclab_g1_train'
ssh -t lh202 'podman exec -it isaaclab_g1_train bash'
ssh lh202 'podman exec isaaclab_g1_train nvidia-smi -L'
ssh lh202 'podman logs --tail 100 isaaclab_g1_train'
```

脚本中的数据盘和项目资产路径按 `lh202` 当前布局固定。更改这些目录、容器名或镜像版本时，应同步更新脚本和本记录。
