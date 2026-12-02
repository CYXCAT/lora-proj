import subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
ENVIRONMENTS=['CartPole-v1','Acrobot-v1','LunarLander-v3','InvertedPendulum-v5','Reacher-v5']
root=Path('checkpoints');root.mkdir(exist_ok=True);logs=Path('logs');logs.mkdir(exist_ok=True)
def run(env):
 p=logs/(env+'.log')
 with p.open('w') as log:
  result=subprocess.run([sys.executable,'-u','train_checkpoint.py','--env',env,'--seed','0','--output',str(root)],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'MPLCONFIGDIR':'/private/tmp/ppo-mpl'},check=False)
 return env,result.returncode
with ThreadPoolExecutor(max_workers=3) as pool:
 fs=[pool.submit(run,e) for e in ENVIRONMENTS]
 for f in as_completed(fs):
  env,rc=f.result();print(f'{env} finished exit={rc}',flush=True)
