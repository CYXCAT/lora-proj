import argparse, json
from pathlib import Path
import numpy as np, torch
from pipeline import load_baseline
from policy_gradient import Policy, to_env_action

SEEDS=[100000,100001,100002]
def run(policy,env,seeds):
    scores=[]
    for seed in seeds:
        obs,_=env.reset(seed=seed); total=0.0
        while True:
            with torch.no_grad():
                d=policy.dist(torch.as_tensor(obs,dtype=torch.float32))
                action=d.logits.argmax(-1) if policy.discrete else d.mean
            obs,reward,term,trunc,_=env.step(to_env_action(policy,action,env)); total+=float(reward)
            if term or trunc: scores.append(total); break
    return scores

p=argparse.ArgumentParser(); p.add_argument("--env",required=True); p.add_argument("--root",default="strict"); a=p.parse_args()
root=Path(a.root); data,env,ppo=load_baseline(root,a.env)
state=torch.load(root/"responses"/a.env/"policy.pt",map_location="cpu",weights_only=True)
candidate=Policy(data["obs_dim"],env.action_space,data["hidden"]); candidate.load_state_dict(state); candidate.eval()
ppo_returns=run(ppo,env,SEEDS*10); editor_returns=run(candidate,env,SEEDS*10); env.close()
result={"env_id":a.env,"seeds":SEEDS,"episodes_per_seed":10,"ppo_returns":ppo_returns,"editor_returns":editor_returns,"ppo_mean":float(np.mean(ppo_returns)),"editor_mean":float(np.mean(editor_returns)),"ppo_std":float(np.std(ppo_returns)),"editor_std":float(np.std(editor_returns))}
out=root/"evaluations"/a.env; out.mkdir(parents=True,exist_ok=True); (out/"comparison.json").write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
