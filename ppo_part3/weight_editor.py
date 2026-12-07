"""Weight-editor utilities for the Part 3 Astra/GPT experiment.

The API call is deliberately optional: export/validation/evaluation work offline,
and the key is read only from OPENAI_API_KEY at runtime.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from policy_gradient import Policy


def load_policy_checkpoint(path: str | Path):
    path = Path(path)
    data = torch.load(path, map_location="cpu", weights_only=False)
    env = gym.make(data["env_id"])
    policy = Policy(data["obs_dim"], env.action_space, data["hidden"])
    policy.load_state_dict(data["policy_state_dict"])
    policy.eval()
    return data, env, policy


def _json_value(tensor):
    return tensor.detach().cpu().tolist()


def policy_spec(data, env, policy, include_weights=True):
    space = env.observation_space
    action = env.action_space
    if isinstance(action, gym.spaces.Discrete):
        action_spec = {"type": "discrete", "n": int(action.n), "meaning": "argmax(policy logits)"}
    else:
        action_spec = {"type": "continuous", "shape": list(action.shape),
                       "low": action.low.tolist(), "high": action.high.tolist(),
                       "meaning": "policy Gaussian mean, clipped to bounds"}
    weights = {}
    for name, value in policy.state_dict().items():
        # scale/center are environment constants, not editor parameters.
        item = {"shape": list(value.shape), "dtype": str(value.dtype)}
        if name not in {"scale", "center"} and include_weights:
            item["values"] = _json_value(value)
        weights[name] = item
    return {
        "env_id": data["env_id"], "obs_dim": int(data["obs_dim"]),
        "hidden": int(data["hidden"]), "activation": "tanh",
        "observation_space": {"shape": list(space.shape), "low": space.low.tolist(), "high": space.high.tolist()},
        "action_space": action_spec, "weights": weights,
    }


def make_prompt(spec, mode="edit"):
    if mode == "edit":
        instruction = "Return a complete replacement for every editable policy tensor."
    elif mode == "sparse_edit":
        instruction = ("Return only a sparse edit for the final output layer: net.4.weight and net.4.bias "
                       "(and log_std if present). All other tensors remain unchanged.")
    else:
        instruction = "Generate a complete policy from scratch for this network."
    output = ("{\"weights\": {parameter_name: nested numeric array}}"
              if mode != "sparse_edit" else
              "{\"deltas\": {\"net.4.weight\": nested numeric array, \"net.4.bias\": array}}")
    return (
        "You are a neural-network weight editor for a Gymnasium reinforcement-learning policy.\n"
        f"Environment: {spec['env_id']}\n"
        f"Network: Linear({spec['obs_dim']},{spec['hidden']}) -> Tanh -> "
        f"Linear({spec['hidden']},{spec['hidden']}) -> Tanh -> output\n"
        f"Action space: {json.dumps(spec['action_space'], ensure_ascii=False)}\n"
        f"{instruction}\n"
        f"Output ONLY valid JSON of the form {output}.\n"
        "Keep every shape exactly as specified, use finite decimal numbers, and do not include markdown.\n"
        "Tensor specification follows:\n" + json.dumps(spec, ensure_ascii=False, separators=(",", ":"))
    )


def _extract_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("response does not contain a JSON object")
    return json.loads(text[start:end + 1])


def candidate_state_dict(response_text, baseline_state):
    obj = _extract_json(response_text)
    values = obj.get("weights", obj)
    if "deltas" in obj:
        values = obj["deltas"]
        result = {k: v.detach().clone() for k, v in baseline_state.items()}
        for name, raw in values.items():
            if name not in result or name in {"scale", "center"}:
                raise ValueError(f"invalid delta parameter: {name}")
            tensor = torch.as_tensor(raw, dtype=result[name].dtype)
            if tuple(tensor.shape) != tuple(result[name].shape):
                raise ValueError(f"{name}: shape {tuple(tensor.shape)} != {tuple(result[name].shape)}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{name}: contains NaN or infinity")
            # `deltas` are additive edits; the untouched baseline remains intact.
            result[name] = result[name] + tensor
        if not values:
            raise ValueError("deltas cannot be empty")
        return result
    if not isinstance(values, dict):
        raise ValueError("JSON must contain a weights object")
    result = {k: v.detach().clone() for k, v in baseline_state.items()}
    editable = {k for k in result if k not in {"scale", "center"}}
    if set(values) != editable:
        missing, extra = sorted(editable - set(values)), sorted(set(values) - editable)
        raise ValueError(f"parameter names mismatch; missing={missing}, extra={extra}")
    for name in editable:
        tensor = torch.as_tensor(values[name], dtype=result[name].dtype)
        if tuple(tensor.shape) != tuple(result[name].shape):
            raise ValueError(f"{name}: shape {tuple(tensor.shape)} != {tuple(result[name].shape)}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name}: contains NaN or infinity")
        result[name] = tensor
    return result


def call_openai(prompt, model=None):
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set; refusing to call the API")
    from openai import OpenAI
    client = OpenAI()
    response = client.responses.create(model=model or os.getenv("OPENAI_MODEL", "gpt-6.2-astra"),
                                       input=prompt, reasoning={"effort": "low"})
    return response.output_text, getattr(response, "usage", None)


def estimate_cost(input_tokens, output_tokens, model="gpt-6.2-astra"):
    # Official standard prices as of the project setup; keep this estimate explicit.
    rates = {"gpt-6.2-astra": (8.0, 40.0), "gpt-6-astra": (10.0, 50.0)}
    inp, out = rates.get(model, rates["gpt-6.2-astra"])
    return input_tokens * inp / 1_000_000 + output_tokens * out / 1_000_000
