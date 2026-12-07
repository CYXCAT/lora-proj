"""Export and optionally call the weight editor for all five PPO environments.

By default this is offline and only creates prompts. Network calls require both
--call-api and a freshly rotated OPENAI_API_KEY in the process environment.
"""
import argparse, json, os
from pathlib import Path

from weight_editor import load_policy_checkpoint, policy_spec, make_prompt, call_openai


ENVS = ["CartPole-v1", "Acrobot-v1", "LunarLander-v3", "InvertedPendulum-v5", "Reacher-v5"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint-root", default="checkpoints")
    p.add_argument("--output-root", default="results/part3")
    p.add_argument("--mode", choices=["edit", "sparse_edit", "from_scratch"], default="edit")
    p.add_argument("--call-api", action="store_true")
    args = p.parse_args()
    if args.call_api and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("--call-api requires OPENAI_API_KEY; do not put the key in source files")

    for env_id in ENVS:
        checkpoint = Path(args.checkpoint_root) / env_id / "seed_0" / "checkpoint.pt"
        out = Path(args.output_root) / env_id / "editor"
        out.mkdir(parents=True, exist_ok=True)
        data, env, policy = load_policy_checkpoint(checkpoint)
        spec = policy_spec(data, env, policy, include_weights=args.mode == "edit")
        prompt = make_prompt(spec, args.mode)
        (out / "spec.json").write_text(json.dumps(spec, indent=2))
        (out / "prompt.txt").write_text(prompt)
        if args.call_api:
            response, usage = call_openai(prompt)
            (out / "response.json").write_text(response)
            if usage is not None:
                usage = usage.model_dump() if hasattr(usage, "model_dump") else str(usage)
                (out / "usage.json").write_text(json.dumps(usage, indent=2, default=str))
        env.close()
        print(json.dumps({"env_id": env_id, "output": str(out), "api_called": args.call_api}), flush=True)


if __name__ == "__main__":
    main()
