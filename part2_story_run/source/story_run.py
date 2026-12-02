import hashlib,json,os,subprocess,sys,time
from pathlib import Path
import requests
RUN='part2_story_a100_20261130_684d18'
OUT=Path('results')/RUN
CK=Path('ckpt')/RUN
PART1=Path('ckpt/part1_10_a100_20261130_ef82b4/step_5')
URL=os.getenv('LLM_BASE_URL','http://localhost:8000/v1').removesuffix('/v1')
def run(cmd,timeout):
 print('RUN',cmd,flush=True);subprocess.run(cmd,check=True,timeout=timeout)
def load(alias,path):
 path=path.resolve();assert (path/'adapter_config.json').exists() and (path/'adapter_model.safetensors').exists()
 r=requests.post(URL+'/v1/load_lora_adapter',json={'lora_name':alias,'lora_path':str(path)},timeout=300);r.raise_for_status()
 models=requests.get(URL+'/v1/models',timeout=30).json()['data']; got=[m for m in models if m['id']==alias]
 assert len(got)==1 and got[0]['root']==str(path),got
 print('LOADED',alias,str(path),flush=True)
def main():
 assert not CK.exists() and not OUT.exists(), 'Refusing to overwrite earlier run'
 OUT.mkdir(parents=True)
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip();assert 'A100' in gpu and '81920' in gpu,gpu
 run([sys.executable,'scripts/check_wikipedia.py'],120)
 run([sys.executable,'-u','train.py','--run',RUN,'--data','data/story_train.jsonl','--val','data/story_validation.jsonl','--judge','numeric','--steps','10','--batch','16','--group','8','--workers','16','--val-every','5','--val-n','20'],10500)
 metrics=[json.loads(l) for l in (CK/'metrics.jsonl').read_text().splitlines()]
 assert len(metrics)==11 and metrics[-1]['step']==11
 val5=next(m['val_acc'] for m in metrics if m['step']==6);val10=metrics[-1]['val_acc'];selected=5 if val5>=val10 else 10
 assert any(m.get('trained_trajs',0)>0 for m in metrics), 'No training updates'
 manifest={'run':RUN,'gpu':gpu,'part1_checkpoint':str(PART1),'part2_checkpoint':str(CK/f'step_{selected}'),'val_step5':val5,'val_step10':val10,'selection':'highest validation score; step 5 wins ties','dataset_manifest':json.loads(Path('data/story_manifest.json').read_text())}
 (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
 load('part1_selected_story',PART1);load('part2_selected_story',CK/f'step_{selected}')
 data=Path('data/story_test.jsonl');ids=[json.loads(x)['id'] for x in data.read_text().splitlines()]
 for label,mode,planner in [('A_direct','direct','base'),('B_agentflow','agentflow','base'),('C_part1','agentflow','part1_selected_story'),('D_part2','agentflow','part2_selected_story')]:
  out=OUT/label;run([sys.executable,'-u','eval.py','--data',str(data),'--mode',mode,'--planner',planner,'--judge','numeric','--workers','8','--out',str(out)],4200)
  summ=json.loads((out/'summary.json').read_text()); rows=[json.loads(x) for x in (out/'preds.jsonl').read_text().splitlines()]
  assert len(rows)==300 and set(x['id'] for x in rows)==set(ids) and summ['run_errors']==0,(label,summ)
  print('DONE',label,summ['correct'],summ['total'],flush=True)
 print('COMPLETE',RUN,flush=True)
if __name__=='__main__':main()
