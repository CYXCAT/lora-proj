"""Part 2 validation-only preflight, no training and no test-set access."""
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import requests

RUN = 'story_preflight_a100_20261130_9b22f1'
ROOT = Path('results') / RUN
SELECTED = Path('ckpt/part1_10_a100_20261130_ef82b4/step_5')
ALIAS = 'part1_selected_p2'


def run(label,args,timeout):
 print(f'\n=== {label} ===',flush=True)
 t=time.monotonic(); subprocess.run(args,check=True,timeout=timeout)
 print(f'{label} finished in {time.monotonic()-t:.1f}s',flush=True)


def load_adapter():
 root=os.getenv('LLM_BASE_URL','http://localhost:8000/v1').removesuffix('/v1')
 target=str(SELECTED.resolve())
 for f in ('adapter_config.json','adapter_model.safetensors'):
  if not (SELECTED/f).is_file(): raise RuntimeError(f'Missing selected Part 1 checkpoint file {SELECTED/f}')
 r=requests.post(root+'/v1/load_lora_adapter',json={'lora_name':ALIAS,'lora_path':target},timeout=300);r.raise_for_status()
 r=requests.get(root+'/v1/models',timeout=30);r.raise_for_status()
 matches=[m for m in r.json()['data'] if m['id']==ALIAS]
 if len(matches)!=1 or matches[0].get('root') != target:
  raise RuntimeError(f'Wrong or missing adapter registration: {matches}')
 print('Registered selected Part 1 adapter:',target,flush=True)


def main():
 if ROOT.exists(): raise RuntimeError('Refusing to overwrite existing preflight output')
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip()
 print('Allocated GPU:',gpu,flush=True)
 if 'A100' not in gpu or '81920' not in gpu: raise RuntimeError('Expected A100 80GB')
 ROOT.mkdir(parents=True)
 run('Wikipedia check',[sys.executable,'scripts/check_wikipedia.py'],120)
 load_adapter()
 val=Path('data/story_validation_100.jsonl')
 items=[json.loads(x) for x in val.read_text().splitlines()]
 sample=random.Random(42).sample(items,20)
 f=ROOT/'validation-sample.jsonl';f.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in sample))
 (ROOT/'manifest.json').write_text(json.dumps({'dataset':'azminetoushikwasi/math-story-problems',
    'split':'validation','seed':42,'ids':[x['id'] for x in sample],
    'validation_sha256':hashlib.sha256(val.read_bytes()).hexdigest(),
    'part1_checkpoint':str(SELECTED),'part1_alias':ALIAS},indent=2))
 summaries={}
 for label,mode,planner in [('A_direct','direct','base'),('B_agentflow','agentflow','base'),('C_part1','agentflow',ALIAS)]:
  out=ROOT/label
  run(label,[sys.executable,'-u','eval.py','--data',str(f),'--mode',mode,'--planner',planner,
             '--judge','numeric','--workers','4','--out',str(out)],1800)
  s=json.loads((out/'summary.json').read_text()); rows=[json.loads(x) for x in (out/'preds.jsonl').read_text().splitlines()]
  if s['total']!=20 or len(rows)!=20 or s['config']['planner']!=planner or s['run_errors']:
   raise RuntimeError(f'{label} incomplete or has whole-question errors: {s}')
  if mode=='agentflow':
   for n,st in s.get('tool_steps',{}).items():
    if st.get('errors',0)>0:
     raise RuntimeError(f'{label} has tool errors: {n}: {st}')
  s['reason_counts']=dict(Counter(r['reason'] for r in rows))
  summaries[label]=s
  print(f'{label}: {s["correct"]}/20 reason_counts={s["reason_counts"]}',flush=True)
 (ROOT/'preflight-summary.json').write_text(json.dumps(summaries,indent=2))
 print('Preflight complete. No training or test split was run.',flush=True)

if __name__=='__main__':
 try: main()
 except Exception as exc:
  print('PREFLIGHT FAILED:',type(exc).__name__,str(exc),file=sys.stderr,flush=True)
  raise
