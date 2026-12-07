import argparse,json,csv
from pathlib import Path
from pipeline import ENVS
p=argparse.ArgumentParser(); p.add_argument("--root",default="strict"); a=p.parse_args(); root=Path(a.root); rows=[]
for env in ENVS:
    f=root/"evaluations"/env/"comparison.json"
    if f.exists():
        x=json.loads(f.read_text()); d=x["editor_mean"]-x["ppo_mean"]
        rows.append({"environment":env,"ppo_mean":x["ppo_mean"],"editor_mean":x["editor_mean"],"difference":d,"editor_wins":d>0})
out=root/"reports"; out.mkdir(parents=True,exist_ok=True)
if rows:
    with (out/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print(json.dumps(rows,indent=2))
