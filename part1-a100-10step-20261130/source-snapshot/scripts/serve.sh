#!/bin/bash
# One vLLM server for everything: the frozen base model is served as "base", LoRA adapters
# are served under their own names (loaded at start below, or at runtime by train.py).
set -e
cd "$(dirname "$0")/.."
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
MODEL=${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}
GPU_UTIL=${GPU_UTIL:-0.45}   # 0.45 leaves room for train.py on the same 80GB GPU; use 0.9 for eval only
LORAS=()
[ -d ckpt/part1/final ] && LORAS+=("part1=$PWD/ckpt/part1/final")
[ -d ckpt/part2/final ] && LORAS+=("part2=$PWD/ckpt/part2/final")
vllm serve "$MODEL" --served-model-name base --port 8000 --seed 0 \
  --generation-config vllm --enable-lora --max-lora-rank 64 --max-loras 4 \
  --max-model-len 16384 --gpu-memory-utilization "$GPU_UTIL" \
  ${LORAS:+--lora-modules "${LORAS[@]}"}
