#!/usr/bin/env bash
set -euo pipefail
# Run in a separate environment with vLLM installed, on an allocated GPU.
# Stop the Transformers pilot first so it releases GPU memory.
# Prefer the env's libstdc++ over older cluster-module copies on LD_LIBRARY_PATH.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
# FlashInfer would JIT-compile its sampler with system nvcc 12.8 + conda gcc 16
# (unsupported, and mismatched with torch cu130). Use vLLM's PyTorch sampler.
export VLLM_USE_FLASHINFER_SAMPLER=0
exec vllm serve rl-research/DR-Tulu-8B \
  --revision 80181f15805fe8532efe24ec233717678fd66588 \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 32768 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --generation-config auto
