#!/bin/bash
# Part 1 end to end. Run scripts/serve.sh in another terminal first (same repo root).
set -ex
cd "$(dirname "$0")/.."
python data/prepare.py bamboogle
python data/prepare.py general
B=data/bamboogle_test.jsonl
python eval.py --data $B --mode direct    --out results/part1/direct                     # A
python eval.py --data $B --mode agentflow --planner base  --out results/part1/agentflow  # B
python train.py --run part1 --data data/general_train.jsonl --val data/general_val.jsonl ${TRAIN_ARGS}
curl -s localhost:8000/v1/load_lora_adapter -H 'Content-Type: application/json' \
  -d "{\"lora_name\": \"part1\", \"lora_path\": \"$PWD/ckpt/part1/final\"}"
python eval.py --data $B --mode agentflow --planner part1 --out results/part1/flow_grpo  # C
python report.py
