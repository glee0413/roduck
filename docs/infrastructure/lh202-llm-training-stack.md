# lh202 `llm_train` 大模型训练软件栈建议

检查日期：2026-11-25

## 当前容器状态

- 镜像：`docker.io/nvidia/cuda:12.8.1-base-ubuntu24.04`。
- 容器系统：Ubuntu 24.04.1。
- 容器已能看到 4 张 NVIDIA L20，每卡约 46 GiB；宿主驱动为 595.91.07，`nvidia-smi` 显示 CUDA 13.2。
- 镜像当前没有 `python3`、`pip3`，虽有 CUDA 12.8 runtime 路径，但不是完整训练开发环境。
- 容器目前只绑定 `/home/gaoliang/workspace/`。模型缓存、数据集和 checkpoint 宜放在持久化工作区卷，避免只写入容器可写层。

## 推荐路径

优先用参数高效微调（LoRA/QLoRA）验证训练流程，再根据模型规模决定是否采用全参数微调或分布式切分。4 张 L20 的显存是各 GPU 独立的，不能自动视作一块 184 GiB 显卡。

推荐的基础依赖：

1. Python 3.12、`pip` 或 `uv`、虚拟环境、`git` 和构建工具。
2. 一套 CUDA 兼容的 PyTorch；多卡使用 PyTorch Distributed/`torchrun` 与 NCCL。
3. Hugging Face：`transformers`、`datasets`、`accelerate`、`peft`、`trl`、`safetensors`、`huggingface_hub`、`sentencepiece`。
4. 仅在采用 QLoRA/低比特训练时增加 `bitsandbytes`。
5. 可选：TensorBoard 或 Weights & Biases 做训练监控；JupyterLab 用于交互实验。
6. 进阶可选：FSDP 或 DeepSpeed ZeRO，用于确有模型切分需求时。FlashAttention 等编译型加速组件应在 PyTorch/CUDA 基础验证通过后，再按具体训练代码选择。

不需要在容器里再次安装 NVIDIA 显卡驱动。当前镜像没有 Python；不要把 `apt install nvidia-cuda-toolkit` 当成使用 GPU 的必要步骤。PyTorch 轮子/框架镜像与所选 CUDA 运行时必须配套；编译 CUDA 扩展时还需要相匹配的 CUDA 开发工具链。

## 镜像与版本选择

- 若继续使用当前容器，可安装 Python 3.12 虚拟环境和 PyTorch CUDA wheel。主机驱动报告 CUDA 13.2，PyTorch 官方版本页提供 CUDA 13.2 wheel 示例，例如 PyTorch 2.14.1；安装前仍应按实际训练项目固定、验证 PyTorch 和依赖版本。
- 更可复现的方案是后续基于 NVIDIA NGC PyTorch 镜像重新创建训练容器。NVIDIA PyTorch 26.05 文档列出 Ubuntu 24.04、Python 3.12、CUDA 13.2.1 与预装 PyTorch 2.12.0a0；CUDA 13.2 与该主机驱动报告的能力相符，实际仍应先验证驱动兼容并检查容器内 GPU。
- 当前 `llm_train` 已运行，现阶段若直接在容器内安装，软件留存在容器可写层；删除并重建容器时会丢失。长期使用宜固定 Containerfile/镜像 tag，并挂载模型、数据、缓存、checkpoint 目录。

## 分布式与训练任务

- 单卡能装下模型时，先用单卡 LoRA/QLoRA，方便确认数据、显存和训练脚本。
- 模型可在每张卡完整加载时，可用 DDP/`torchrun` 做数据并行；如果模型或优化器状态放不进单卡，再考虑 FSDP/DeepSpeed 切分。增大卡数不会自动合并显存，训练代码必须启用相应并行策略。
- 从零预训练和对现有基座做微调是不同资源量级。当前主机适合先从开源基座的 SFT/LoRA/QLoRA 开始；能训练多大模型还取决于序列长度、batch size、优化器、并行方案与训练数据。

## NVIDIA PyTorch 26.05 容器

已在 `lh202` 拉取并验证 NVIDIA NGC 镜像 `nvcr.io/nvidia/pytorch:26.05-py3`，并创建独立容器 `llm_train_2605`。容器内 PyTorch 为 `2.12.0a0+5aff3928d8.nv26.05`、CUDA 为 13.2，可见 4 张 NVIDIA L20。原 `llm_train` 容器保留运行。

启动脚本位于 [`scripts/lh202/start-llm-train-2605.sh`](../../scripts/lh202/start-llm-train-2605.sh)。从本地仓库根目录通过 SSH 执行：

```bash
ssh lh202 'bash -s' < scripts/lh202/start-llm-train-2605.sh
ssh -t lh202 'podman exec -it llm_train_2605 bash'
```

脚本会启动已有的 `llm_train_2605`；如果容器尚不存在，则使用该镜像、GPU runtime、代理、代码目录和持久化数据盘配置创建它。默认代理为 `http://127.0.0.1:7890`，可通过 `PROXY_URL` 覆盖；主机目录可分别通过 `HOST_WORKSPACE`、`HOST_DATA` 覆盖。

## 一手参考资料

- [PyTorch 官方 Previous Versions](https://pytorch.org/get-started/previous-versions/)：PyTorch 2.14.1 CUDA 13.2 wheel 命令。
- [NVIDIA PyTorch 26.05 Release Notes](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-05.html)：NGC 镜像的 Ubuntu、CUDA、Python、PyTorch 版本及约束文件说明。
- [Hugging Face Transformers Installation](https://huggingface.co/docs/transformers/installation)：Python 虚拟环境与 CUDA PyTorch 安装路径。
- [Hugging Face TRL PEFT Integration](https://huggingface.co/docs/trl/peft_integration)：TRL、PEFT、LoRA/QLoRA 和 bitsandbytes 依赖。
- [Hugging Face Fine-tune a quantized model](https://huggingface.co/docs/transformers/quantization/finetune)：4-bit QLoRA adapter 训练方式。
- [PyTorch `torchrun`](https://docs.pytorch.org/docs/stable/elastic/run.html)：单机/多机分布式 worker 启动方式；GPU 分布式推荐 NCCL backend。
