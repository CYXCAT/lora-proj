"""One paid attempt per environment. Existing attempt directories block replay."""
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from openai import OpenAI
from pipeline import make_spec, make_prompt, validate_response, load_baseline
from policy_gradient import Policy
from train_checkpoint import evaluate

ROOT = Path(__file__).resolve().parent
TASKS = {
    "CartPole-v1": "Balance the pole. Inputs: cart position, velocity, pole angle and angular velocity. Actions 0/1 push left/right.",
    "Acrobot-v1": "Swing the tip above the bar. Inputs: cos/sin of first angle, cos/sin of relative second angle, then joint velocities. Actions 0/1/2 apply negative/zero/positive elbow torque.",
    "InvertedPendulum-v5": "Balance upright using horizontal cart force. Inputs: cart position, pole angle, cart velocity, angular velocity.",
    "Reacher-v5": "Drive fingertip to target with two joint torques. Inputs: cos of both angles, sin of both angles, target xy, joint velocities, fingertip minus target xy.",
}
def run(env_id, task, client):
    env = gym.make(env_id)
    policy = Policy(env.observation_space.shape[0], env.action_space, 64)
    spec = make_spec(dict(env_id=env_id, obs_dim=env.observation_space.shape[0], hidden=64), env, policy)
    prompt = make_prompt(spec) + "\n" + task + " Raw observations. Two tanh hidden layers. Discrete argmax or scaled tanh continuous mean. Use explicit nested arrays, including every zero."
    out = ROOT / "runs" / "full-four" / env_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "prompt.txt").write_text(prompt)
    print("submitted", env_id, flush=True)
    r = client.responses.create(model="gpt-6.2-astra", input=prompt, reasoning={"effort":"low"}, max_output_tokens=40000)
    (out / "response.json").write_text(r.output_text)
    (out / "usage.json").write_text(json.dumps(dict(id=r.id, model=r.model, status=r.status, usage=r.usage.model_dump()), indent=2))
    if r.status != "completed":
        raise ValueError(r.status)
    json.loads(r.output_text)
    state = validate_response(r.output_text, spec)
    policy.load_state_dict({**dict(policy.named_buffers()), **state})
    torch.save(policy.state_dict(), out / "policy.pt")
    _, base_env, baseline = load_baseline(ROOT, env_id)
    scores = {}
    for name, net, simulator in (("astra",policy,env),("ppo",baseline,base_env)):
        scores[name] = evaluate(net.eval(), simulator, 100000, 30, True)
        if not np.isfinite(scores[name]).all():
            raise ValueError("invalid returns")
    (out / "evaluation.json").write_text(json.dumps(dict(seeds=list(range(100000,100030)), **scores),indent=2))
    print(env_id, {k:np.mean(v) for k,v in scores.items()}, r.usage.input_tokens, r.usage.output_tokens, flush=True)
    env.close()
    base_env.close()

if __name__ == "__main__":
    client = OpenAI(base_url="https://api.openai.com/v1", max_retries=0, timeout=600)
    for env_id, task in TASKS.items():
        run(env_id, task, client)
