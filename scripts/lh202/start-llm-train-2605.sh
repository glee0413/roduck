#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="llm_train_2605"
IMAGE="nvcr.io/nvidia/pytorch:26.05-py3"
HOST_WORKSPACE="${HOST_WORKSPACE:-/home/gaoliang/workspace}"
HOST_DATA="${HOST_DATA:-/mnt/S63UNT0XB06977/.light_workspace}"
PROXY_URL="${PROXY_URL:-http://127.0.0.1:7890}"

# Let Podman use the host proxy when it needs to pull the image, and pass the
# same proxy settings into the container for package/model downloads.
export http_proxy="${http_proxy:-$PROXY_URL}"
export https_proxy="${https_proxy:-$PROXY_URL}"
export HTTP_PROXY="${HTTP_PROXY:-$PROXY_URL}"
export HTTPS_PROXY="${HTTPS_PROXY:-$PROXY_URL}"

if podman container exists "$CONTAINER_NAME"; then
    if [[ "$(podman inspect --format '{{.State.Running}}' "$CONTAINER_NAME")" == "true" ]]; then
        echo "Container $CONTAINER_NAME is already running."
    else
        podman start "$CONTAINER_NAME"
    fi
    exit 0
fi

if [[ ! -d "$HOST_WORKSPACE" ]]; then
    echo "Workspace directory does not exist: $HOST_WORKSPACE" >&2
    exit 1
fi

if [[ ! -d "$HOST_DATA" ]]; then
    echo "Persistent data directory does not exist: $HOST_DATA" >&2
    exit 1
fi

if [[ ! -x /usr/bin/nvidia-container-runtime ]]; then
    echo "NVIDIA runtime not found at /usr/bin/nvidia-container-runtime" >&2
    exit 1
fi

podman run -d \
    --name "$CONTAINER_NAME" \
    --network=host \
    --hostname "$CONTAINER_NAME" \
    --runtime=/usr/bin/nvidia-container-runtime \
    --security-opt=label=disable \
    --shm-size=16g \
    -e NVIDIA_VISIBLE_DEVICES=nvidia.com/gpu=all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -e http_proxy="$http_proxy" \
    -e https_proxy="$https_proxy" \
    -e HTTP_PROXY="$HTTP_PROXY" \
    -e HTTPS_PROXY="$HTTPS_PROXY" \
    -e HF_HOME=/workspace-data/cache/huggingface \
    -v "$HOST_WORKSPACE:/home/agent/workspace" \
    -v "$HOST_DATA:/workspace-data" \
    -w /home/agent/workspace \
    "$IMAGE" \
    /bin/bash -lc 'sleep infinity'
