"""Train a new PPO baseline and save a portable policy + critic state dict."""
import argparse, json, platform, random, time
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
import ppo
from policy_gradient import Policy, ValueNet, to_env_action


def action(policy, obs, deterministic):
    with torch.no_grad():
        dist = policy.dist(torch.as_tensor(obs,dtype=torch.float32))
        a = (dist.logits.argmax(-1) if policy.discrete else dist.mean) if deterministic else dist.sample()
    return a

def evaluate(policy, env, seed_base, n, deterministic):
    torch.manual_seed(seed_base)
    scores=[]
    for i in range(n):
        obs,_=env.reset(seed=seed_base+i); total=0.0
        while True:
            a=action(policy,obs,deterministic)
            obs,r,terminated,truncated,_=env.step(to_env_action(policy,a,env));total+=float(r)
            if terminated or truncated: break
        scores.append(total)
    return scores

def run(args):
    torch.set_num_threads(1); torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    cfg=ppo.ppo_config(args.env); episodes=args.episodes or cfg['episodes'];cfg['episodes']=episodes
    out=Path(args.output)/args.env/f'seed_{args.seed}'
    if out.exists(): raise FileExistsError(f'Refusing to overwrite {out}')
    out.mkdir(parents=True)
    env=gym.make(args.env); env.reset(seed=args.seed);env.action_space.seed(args.seed)
    try:
        start=time.time()
        def progress(done,total,score,steps):
            print(json.dumps({'env':args.env,'phase':'train','episodes':done,'target':total,'last50':round(score,2),'steps':steps,'elapsed_s':round(time.time()-start)}),flush=True)
        rewards, steps, policy, critic=ppo.ppo(env,cfg,episodes,return_models=True,progress=progress)
        ckpt={'format_version':1,'env_id':args.env,'seed':args.seed,'obs_dim':int(env.observation_space.shape[0]),
              'hidden':int(cfg['hidden']),'config':cfg,'policy_state_dict':policy.state_dict(),'value_state_dict':critic.state_dict(),
              'versions':{'torch':str(torch.__version__),'gymnasium':str(gym.__version__),'numpy':str(np.__version__),'python':platform.python_version()}}
        path=out/'checkpoint.pt';torch.save(ckpt,path)
        loaded=torch.load(path,map_location='cpu',weights_only=True)
        restored=Policy(loaded['obs_dim'],env.action_space,loaded['hidden']);restored.load_state_dict(loaded['policy_state_dict']);restored.eval()
        rv=ValueNet(loaded['obs_dim'],loaded['hidden']);rv.load_state_dict(loaded['value_state_dict'])
        obs,_=env.reset(seed=90000); z=torch.as_tensor(obs,dtype=torch.float32)
        with torch.no_grad():
            x,y=policy.dist(z),restored.dist(z)
            if policy.discrete: assert torch.equal(x.logits,y.logits)
            else: assert torch.equal(x.mean,y.mean) and torch.equal(x.stddev,y.stddev)
            assert torch.equal(critic(z),rv(z))
        np.savez(out/'training_curves.npz',episode_returns=rewards,episode_steps=steps)
        evaluations={}
        for deterministic in (True,False):
            scores=evaluate(restored,env,100000,args.eval_episodes,deterministic)
            evaluations['deterministic' if deterministic else 'stochastic']={'seeds':list(range(100000,100000+args.eval_episodes)), 'returns':scores,'mean':float(np.mean(scores)),'std':float(np.std(scores))}
        result={'env_id':args.env,'seed':args.seed,'episodes':episodes,'training_last50_mean':float(np.mean(rewards[-50:])),
                'environment_steps':int(steps[-1]),'elapsed_seconds':round(time.time()-start,1),'checkpoint':str(path),'reload_exact':True,'evaluation':evaluations}
        (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--env',required=True,choices=ppo.ENV_IDS);p.add_argument('--seed',type=int,default=0);p.add_argument('--episodes',type=int);p.add_argument('--eval-episodes',type=int,default=10);p.add_argument('--output',default='checkpoints');run(p.parse_args())
