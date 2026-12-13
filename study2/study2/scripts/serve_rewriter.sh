#!/usr/bin/env bash
set -euo pipefail
# Serve the snippet rewriter (Qwen3.8-27B, FP8 weights ~28 GB) on port 8001.
# On A100 vLLM runs FP8 as weight-only (Marlin); H100/H200 use native FP8.
# Prefer the env's libstdc++ over older cluster-module copies on LD_LIBRARY_PATH.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
# See serve_vllm.sh: FlashInfer's JIT sampler cannot build in this environment.
export VLLM_USE_FLASHINFER_SAMPLER=0
# Text only: skip the vision encoder's memory profiling.
exec vllm serve Qwen/Qwen3.8-27B-FP8 \
  --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
  --host 127.0.0.1 --port 8001 \
  --max-model-len 8192 \
  --max-num-seqs 128 \
  --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --generation-config auto
