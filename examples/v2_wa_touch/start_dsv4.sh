#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
model=${MODEL_PATH:-/mnt/model/DeepSeek-V4-Flash-0731-w8a8}
[[ -r "$model/config.json" ]] || { echo "Missing $model/config.json" >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
opts=()
case "${1:-original}" in
    original)
        opts+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"enforce_eager":true}')
        ;;
    baseline)
        export ENABLE_UCM_PATCH=0
        opts+=(--host 127.0.0.1 --no-enable-prefix-caching)
        ;;
    ucm)
        export ENABLE_UCM_PATCH=1 VLLM_SERVER_DEV_MODE=1 UCM_LOG_LEVEL=info
        config=${UCM_CONFIG_FILE:-$here/ucm_config_v2.yaml}
        kv_config=$(python3 - "$config" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]).resolve(strict=True)
print(json.dumps(dict(
    kv_connector="UCMConnector",
    kv_connector_module_path="ucm.integration.vllm.v2.ucm_connector",
    kv_role="kv_both",
    kv_load_failure_policy="fail",
    kv_connector_extra_config={"UCM_CONFIG_FILE": str(path)},
)))
PY
        )
        opts+=(--host 127.0.0.1 --enable-prefix-caching --kv-transfer-config "$kv_config")
        ;;
    *) echo "Usage: bash $0 [original|baseline|ucm]" >&2; exit 2 ;;
esac

exec vllm serve "$model" \
    --max-model-len "${MAX_MODEL_LEN:-800000}" \
    --max-num-batched-tokens 8192 \
    --served-model-name dsv4 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 32 \
    --data-parallel-size 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --no-disable-hybrid-kv-cache-manager \
    --model-loader-extra-config='{"enable_multithread_load": true, "num_threads": 128}' \
    --quantization ascend \
    --port "${PORT:-8000}" \
    --block-size 128 \
    --attention_config.indexer_kv_dtype int8 \
    "${opts[@]}" \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}'
