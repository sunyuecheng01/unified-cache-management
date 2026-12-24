#!/usr/bin/env bash
set -euo pipefail
image=${IMAGE:-quay.io/ascend/vllm-ascend:v0.34.0rc1}
name=${NAME:-syc-test}
model=${MODEL_PATH:-/mnt/model/DeepSeek-V4-Flash-0731-w8a8}
here=$(cd "$(dirname "$0")" && pwd)
[[ -r "$model/config.json" ]] || { echo "Missing $model/config.json" >&2; exit 1; }
docker run -dit --runtime=ascend -e ASCEND_VISIBLE_DEVICES=0-7 \
    --name "$name" --net=host --shm-size=500g \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /usr/local/sbin:/usr/local/sbin:ro \
    -v /etc/hccn.conf:/etc/hccn.conf:ro \
    -v /root/.cache:/root/.cache \
    -v "$model":/mnt/model/DeepSeek-V4-Flash-0731-w8a8:ro \
    -v "$here":/workspace/v2_wa_touch:ro \
    "$image" bash
docker exec "$name" npu-smi info
