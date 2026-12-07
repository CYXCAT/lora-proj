"""Evaluate a candidate weight JSON with the exact PPO policy protocol."""
import argparse, json
from pathlib import Path
import numpy as np
import torch

from train_checkpoint import evaluate
from weight_editor import load_policy_checkpoint, candidate_state_dict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--candidate", required=True, help="GPT response JSON or text file")
    p.add_argument("--output", required=True)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=100000)
    args = p.parse_args()
    data, env, baseline = load_policy_checkpoint(args.checkpoint)
    text = Path(args.candidate).read_text() if Path(args.candidate).exists() else args.candidate
    state = candidate_state_dict(text, baseline.state_dict())
    candidate = type(baseline)(data["obs_dim"], env.action_space, data["hidden"])
    candidate.load_state_dict(state); candidate.eval()
    scores = evaluate(candidate, env, args.seed, args.episodes, deterministic=True)
    result = {"env_id": data["env_id"], "checkpoint": args.checkpoint,
              "episodes": args.episodes, "seed_base": args.seed,
              "returns": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores))}
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))
    env.close()


if __name__ == "__main__":
    main()
