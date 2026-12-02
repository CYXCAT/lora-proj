#!/bin/bash
# Part 2: train a separate LoRA on HSH math, then evaluate A/B/C/D on the same fixed test split.
set -ex
cd "$(dirname "$0")/.."
python data/prepare.py part2
python train.py --run part2 --data data/part2_train.jsonl --val data/part2_validation.jsonl --judge numeric ${TRAIN_ARGS}
curl -s localhost:8000/v1/load_lora_adapter -H 'Content-Type: application/json' \
  -d "{\"lora_name\": \"part2\", \"lora_path\": \"$PWD/ckpt/part2/final\"}"
T="--data data/part2_test.jsonl --judge numeric"
python eval.py $T --mode direct                     --out results/part2/A_direct
python eval.py $T --mode agentflow --planner base  --out results/part2/B_agentflow
python eval.py $T --mode agentflow --planner part1 --out results/part2/C_part1_ckpt
python eval.py $T --mode agentflow --planner part2 --out results/part2/D_part2_ckpt
python report.py
