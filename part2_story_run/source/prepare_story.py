import concurrent.futures,hashlib,json,random,time
from pathlib import Path
import requests
D='azminetoushikwasi/math-story-problems'; REV='995a5a56a980c30998909ff4c64b1ecd7a5679c2'
s=requests.get('https://huggingface.co/api/datasets/'+D,timeout=30).json()
assert s['sha']==REV
chunks={'train':sorted(random.Random(20261130).sample(range(1310),24)), 'validation':list(range(11)), 'test':list(range(31))}
def get(arg):
 split,chunk=arg
 for i in range(5):
  try:
   r=requests.get('https://datasets-server.huggingface.co/rows',params={'dataset':D,'config':'default','split':split,'offset':chunk*100,'length':100},timeout=90);r.raise_for_status(); return split,r.json()['rows']
  except Exception:
   if i==4: raise
   time.sleep(i+1)
allrows={k:[] for k in chunks}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for split,rows in pool.map(get,[(s,c) for s,cs in chunks.items() for c in cs]): allrows[split].extend(rows)
assert requests.get('https://huggingface.co/api/datasets/'+D,timeout=30).json()['sha']==REV
for split,rows in allrows.items():
 rows.sort(key=lambda x:x['row_idx']); converted=[]
 for x in rows:
  row=x['row']; eq=row['eq_qs']
  import re
  assert re.fullmatch(r'[0-9 +\-]+= \?',eq)
  assert eval(eq.split('=')[0],{'__builtins__':{}},{})==row['answer']
  converted.append({'id':f"story-{split}-{x['row_idx']}",'question':row['story_3_qs']+' Give the final numeric answer.','reference_answer':str(row['answer'])})
 if split=='test': converted=random.Random(20261130).sample(converted,300)
 allrows[split]=converted
p=Path('data'); manifest={'dataset':D,'revision':REV,'created_at':s['createdAt'],'field':'story_3_qs','seed':20261130,'train_chunk_ids':chunks['train'],'test_sampling':'300 randomly sampled from full 3072-row official test split','counts':{},'sha256':{},'duplicates':{}}
for split,rows in allrows.items():
 f=p/f'story_{split}.jsonl';f.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows));manifest['counts'][split]=len(rows);manifest['sha256'][split]=hashlib.sha256(f.read_bytes()).hexdigest()
for a,b in [('train','validation'),('train','test'),('validation','test')]:
 manifest['duplicates'][a+'_'+b]=len({x['question'] for x in allrows[a]}&{x['question'] for x in allrows[b]})
assert not any(manifest['duplicates'].values())
Path('data/story_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
