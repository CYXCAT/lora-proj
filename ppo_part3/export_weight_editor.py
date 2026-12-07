"""Export per-environment specs and prompts without making an API call."""
import argparse, json
from pathlib import Path

from weight_editor import load_policy_checkpoint, policy_spec, make_prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", choices=["edit", "sparse_edit", "from_scratch"], default="edit")
    args = p.parse_args()
    data, env, policy = load_policy_checkpoint(args.checkpoint)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    spec = policy_spec(data, env, policy, include_weights=args.mode == "edit")
    (out / "spec.json").write_text(json.dumps(spec, indent=2))
    (out / "prompt.txt").write_text(make_prompt(spec, args.mode))
    print(json.dumps({"env_id": data["env_id"], "output": str(out), "mode": args.mode}, indent=2))
    env.close()


if __name__ == "__main__":
    main()
