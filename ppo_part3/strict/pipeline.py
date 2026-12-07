import json
from pathlib import Path
import gymnasium as gym
import torch
from policy_gradient import Policy

ENVS = ["CartPole-v1", "Acrobot-v1", "LunarLander-v3", "InvertedPendulum-v5", "Reacher-v5"]

def load_baseline(root, env_id):
    data = torch.load(Path(root).parent / "checkpoints" / env_id / "seed_0" / "checkpoint.pt", map_location="cpu", weights_only=False)
    env = gym.make(env_id)
    policy = Policy(data["obs_dim"], env.action_space, data["hidden"])
    policy.load_state_dict(data["policy_state_dict"])
    policy.eval()
    return data, env, policy

def make_spec(data, env, policy):
    action = env.action_space
    if isinstance(action, gym.spaces.Discrete):
        action_spec = {"type": "discrete", "n": int(action.n)}
    else:
        action_spec = {"type": "continuous", "shape": list(action.shape), "low": action.low.tolist(), "high": action.high.tolist()}
    params = {n: list(v.shape) for n, v in policy.state_dict().items() if n not in {"scale", "center"}}
    return {"format": "strict_policy_spec_v1", "env_id": data["env_id"], "obs_dim": int(data["obs_dim"]), "hidden": int(data["hidden"]), "activation": "tanh", "action_space": action_spec, "parameters": params}

def make_prompt(spec):
    return ("Generate a policy from scratch. You cannot access Gymnasium, run rollouts, use rewards, use PPO weights, call tools, request feedback, or use gradient updates. Return only valid JSON with format full_policy_v1, the same env_id, and a complete weights object containing every parameter below. Every shape must match exactly and all values must be finite decimal numbers.\n" + json.dumps(spec, indent=2))

def validate_response(text, spec):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object")
    obj = json.loads(text[start:end + 1])
    if obj.get("format") != "full_policy_v1" or obj.get("env_id") != spec["env_id"]:
        raise ValueError("wrong format or env_id")
    values, expected = obj.get("weights"), spec["parameters"]
    if not isinstance(values, dict) or set(values) != set(expected):
        raise ValueError("parameter names mismatch")
    state = {}
    for name, shape in expected.items():
        tensor = torch.as_tensor(values[name], dtype=torch.float32)
        if list(tensor.shape) != shape:
            raise ValueError(f"{name}: shape mismatch")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name}: non-finite")
        state[name] = tensor
    return state
