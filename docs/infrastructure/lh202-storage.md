# lh202 通用数据盘与仿真工作区

记录日期：2026-11-25

## 磁盘与挂载

- 磁盘：Samsung MZQL23T8HCLS-00B7C，序列号 `S63UNT0XB06977`，约 3.5 TiB。
- 稳定设备标识：`/dev/disk/by-id/nvme-SAMSUNG_MZQL23T8HCLS-00B7C_S63UNT0XB06977`。
- 当前内核设备名：`/dev/nvme2n1`；此名称可能随设备枚举改变，配置应优先使用稳定标识或文件系统 UUID。
- 分区：`/dev/nvme2n1p1`，GPT 单分区，ext4，标签 `S63UNT0XB06977`。
- 文件系统 UUID：`47253b55-3ca9-44ce-bef9-35375ecfbf85`。
- 挂载点：`/mnt/S63UNT0XB06977`。
- `/etc/fstab`：`UUID=47253b55-3ca9-44ce-bef9-35375ecfbf85 /mnt/S63UNT0XB06977 ext4 defaults,nofail 0 2`。
- 验证时文件系统已挂载为读写，约 3.3 TiB 可用；fstab 项已存在。尚未通过重启验证自动挂载。
- 其余三块 NVMe 未更改。本盘目前独立使用，没有 RAID 冗余。

## 共享与私有权限

- 挂载根目录 `/mnt/S63UNT0XB06977`：`root:root`，模式 `1777`。用户可以创建自己的文件；sticky bit 阻止普通用户删除或重命名其他用户拥有的目录项。任何用户仍可能占用磁盘空间。
- 仿真工作区 `/mnt/S63UNT0XB06977/.light_workspace`：`gaoliang:gaoliang`，模式 `0700`。点号名称便于隐藏显示，权限才是限制其他普通用户访问的控制；root 管理员仍可访问。

## 工作区分类

```text
.light_workspace/
├── assets/
│   ├── robots/       # 机器人模型、URDF/MJCF/USD 和网格
│   ├── worlds/       # 仿真场景、环境和纹理
│   └── sensors/      # 传感器配置及相关资源
├── datasets/
│   ├── raw/          # 原始采集数据
│   └── processed/    # 清洗、标注或转换后的数据
├── experiments/
│   ├── runs/         # 实验运行目录
│   ├── checkpoints/  # 中间训练检查点
│   ├── logs/         # 训练和仿真日志
│   └── metrics/      # 指标、评估和汇总结果
├── models/
│   └── exported/     # 导出的策略或部署模型
└── cache/
    ├── isaacsim/     # Isaac Sim 可再生成缓存
    ├── mujoco/       # MuJoCo 可再生成缓存
    └── training/     # 训练框架缓存
```

这些目录由 `gaoliang` 拥有，创建时使用 `umask 077`，权限为 `0700`。可再生成内容应放在 `cache/`；需要长期保留的数据应放入 `datasets/` 或 `assets/`，并按其重要性做独立备份。单盘故障仍会导致该盘数据不可用。

## 容器使用说明

新盘已在宿主机挂载，但 `roduck_agent` 不会自动获得该路径。需要在后续创建或重建仿真容器时，将 `/mnt/S63UNT0XB06977/.light_workspace` 作为 bind mount 映射到容器内的数据目录，并验证容器用户的访问权限。本次没有修改现有容器。
