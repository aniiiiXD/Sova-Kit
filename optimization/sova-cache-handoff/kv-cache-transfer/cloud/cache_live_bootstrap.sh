#!/usr/bin/env bash
# Entry point inside the pinned vLLM 0.34.0 SageMaker image. Installs nothing.
set -euo pipefail
cd /opt/ml/sova
export HF_HOME=/opt/ml/hf
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
nvidia-smi || true
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)"
# The image ships CUDA 13.0. Older datacenter drivers need the forward-compatibility libraries.
if [ -n "$driver" ] && [ "$driver" -lt 580 ] && [ -d /usr/local/cuda/compat ]; then
  export VLLM_ENABLE_CUDA_COMPATIBILITY=1
  export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-}"
  echo "driver $driver: using CUDA forward compatibility"
fi
# On SIGTERM (spot interruption) the worker finishes its current request and writes its unit files;
# allow it most of the two-minute notice before SIGKILL.
exec timeout --signal=TERM --kill-after=100 "${SOVA_WORKER_TIMEOUT:-3000}" python3 -u cloud/cache_live_worker.py
