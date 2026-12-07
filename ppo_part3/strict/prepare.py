import argparse, json
from pathlib import Path
from pipeline import ENVS, load_baseline, make_spec, make_prompt

p=argparse.ArgumentParser(); p.add_argument("--output",default="strict"); p.add_argument("--only"); a=p.parse_args()
root=Path(a.output)
for env_id in ([a.only] if a.only else ENVS):
    data,env,policy=load_baseline(root,env_id)
    out=root/"specs"/env_id; out.mkdir(parents=True,exist_ok=True)
    spec=make_spec(data,env,policy)
    (out/"spec.json").write_text(json.dumps(spec,indent=2))
    (out/"prompt.txt").write_text(make_prompt(spec))
    env.close()
    print(env_id)
