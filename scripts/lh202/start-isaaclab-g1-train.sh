#!/usr/bin/env bash
set -Eeuo pipefail

# Explicit GPU allowlist. The number of indices is the number of GPUs exposed.
# Examples: ./start.sh  |  GPU_IDS=1,2 ./start.sh  |  GPU_IDS=1,2 ./start.sh --dry-run
CONTAINER_NAME="isaaclab_g1_train"
IMAGE="nvcr.io/nvidia/isaac-lab:3.0.0-kitless"
GPU_IDS="${GPU_IDS:-1}"
DRY_RUN=0

usage() {
    cat <<'USAGE'
Usage: ./start.sh [--dry-run]

GPU_IDS is a comma-separated list of host GPU indices. Its length is the GPU
count exposed to the container. Default: GPU_IDS=1.

Examples:
  ./start.sh
  GPU_IDS=1,2 ./start.sh
  GPU_IDS=1,2 ./start.sh --dry-run

An existing container is reused only when its GPU UUID mapping matches.
The script never removes or replaces an existing container.
USAGE
}

case "${1:-}" in
    "") ;;
    --dry-run) DRY_RUN=1 ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

if [[ -z "$GPU_IDS" ]]; then
    echo "ERROR: GPU_IDS must contain at least one index." >&2
    exit 2
fi

IFS=',' read -r -a GPU_ID_LIST <<< "$GPU_IDS"
declare -A SEEN=()
GPU_UUIDS=()

for raw_id in "${GPU_ID_LIST[@]}"; do
    id="${raw_id//[[:space:]]/}"
    if [[ ! "$id" =~ ^[0-9]+$ ]]; then
        echo "ERROR: invalid GPU index '$raw_id' in GPU_IDS='$GPU_IDS'." >&2
        exit 2
    fi
    if [[ -n "${SEEN[$id]:-}" ]]; then
        echo "ERROR: GPU index $id is listed more than once." >&2
        exit 2
    fi
    SEEN[$id]=1
    if [[ ! -c "/dev/nvidia$id" ]]; then
        echo "ERROR: /dev/nvidia$id is not present." >&2
        exit 2
    fi
    uuid="$(nvidia-smi --id="$id" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')"
    if [[ ! "$uuid" =~ ^GPU- ]]; then
        echo "ERROR: could not resolve GPU index $id to a UUID." >&2
        exit 2
    fi
    GPU_UUIDS+=("$uuid")
done

GPU_COUNT="${#GPU_ID_LIST[@]}"
GPU_UUID_CSV="$(IFS=,; printf '%s' "${GPU_UUIDS[*]}")"

ASSET_DIR="/home/gaoliang/conspace/robot/assets"
PERSIST_ROOT="/mnt/S63UNT0XB06977/.light_workspace/robot"
LOG_DIR="$PERSIST_ROOT/experiments/isaaclab_g1/logs"
DATA_DIR="$PERSIST_ROOT/experiments/isaaclab_g1/data_storage"
UV_CACHE_DIR="$PERSIST_ROOT/cache/isaaclab_g1/uv"
WARP_CACHE_DIR="$PERSIST_ROOT/cache/isaaclab_g1/warp"

for dir in "$ASSET_DIR" "$LOG_DIR" "$DATA_DIR" "$UV_CACHE_DIR" "$WARP_CACHE_DIR"; do
    [[ -d "$dir" ]] || { echo "ERROR: missing directory: $dir" >&2; exit 2; }
done
for path in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools \
    /usr/bin/nvidia-smi \
    /usr/lib/x86_64-linux-gnu/libcuda.so.1 \
    /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1 \
    /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1 \
    /usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so.4; do
    [[ -e "$path" ]] || { echo "ERROR: missing NVIDIA path: $path" >&2; exit 2; }
done
podman image exists "$IMAGE" || { echo "ERROR: image not found: $IMAGE" >&2; exit 2; }

echo "GPU_IDS=$GPU_IDS"
echo "GPU_COUNT=$GPU_COUNT"
echo "GPU_UUIDS=$GPU_UUID_CSV"
if (( DRY_RUN )); then
    echo "Dry run: no container changes made."
    exit 0
fi

if podman container exists "$CONTAINER_NAME"; then
    existing_gpu_uuids="$(
        podman inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$CONTAINER_NAME" |
            sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | tail -n 1
    )"
    if [[ "$existing_gpu_uuids" != "$GPU_UUID_CSV" ]]; then
        echo "ERROR: '$CONTAINER_NAME' already exists with a different GPU mapping." >&2
        echo "Existing: ${existing_gpu_uuids:-<unset>}" >&2
        echo "Requested: $GPU_UUID_CSV" >&2
        echo "Container left unchanged. GPU mapping changes require intentional recreation." >&2
        exit 3
    fi
    if [[ "$(podman inspect --format '{{.State.Running}}' "$CONTAINER_NAME")" == "true" ]]; then
        echo "Container '$CONTAINER_NAME' is already running with the requested GPUs."
    else
        podman start "$CONTAINER_NAME"
    fi
    exit 0
fi

run_args=(
    run -d
    --name "$CONTAINER_NAME"
    --network=host
    --hostname="$CONTAINER_NAME"
    --userns=keep-id:uid=1000,gid=1000
    --group-add keep-groups
    --security-opt=label=disable
)
for raw_id in "${GPU_ID_LIST[@]}"; do
    id="${raw_id//[[:space:]]/}"
    run_args+=(--device "/dev/nvidia$id")
done
run_args+=(
    --device /dev/nvidiactl
    --device /dev/nvidia-uvm
    --device /dev/nvidia-uvm-tools
    -e NVIDIA_VISIBLE_DEVICES=void
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility
    -e "CUDA_VISIBLE_DEVICES=$GPU_UUID_CSV"
    -e UV_CACHE_DIR=/home/isaaclab/.cache/uv
    -e WARP_CACHE_DIR=/home/isaaclab/.cache/warp
    -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro
    -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro
    -v /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:ro
    -v /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:ro
    -v /usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so.4:/usr/lib/x86_64-linux-gnu/libnvidia-nvvm.so.4:ro
    -v "$ASSET_DIR:/workspace/assets:ro"
    -v "$LOG_DIR:/workspace/isaaclab/logs"
    -v "$DATA_DIR:/workspace/isaaclab/data_storage"
    -v "$UV_CACHE_DIR:/home/isaaclab/.cache/uv"
    -v "$WARP_CACHE_DIR:/home/isaaclab/.cache/warp"
    "$IMAGE"
    bash -lc "sleep infinity"
)
podman "${run_args[@]}"
