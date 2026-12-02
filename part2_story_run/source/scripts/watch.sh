#!/bin/bash
# Print the latest training metrics of a run stored on the Modal volume:  bash scripts/watch.sh part1
RUN=${1:-part1}
modal volume get agentflow-mini "ckpt/$RUN/metrics.jsonl" - 2>/dev/null | python3 -c '
import json, sys
for l in (l for l in sys.stdin if l.startswith("{")):
    m = json.loads(l); m.pop("question_ids", None)
    print({k: m[k] for k in ["step","reward","val_acc","zero_var_groups","valid_traj","avg_turns","kl","clip_frac","grad_norm","lora_B_norm","rollout_sec","train_sec"] if k in m})'
