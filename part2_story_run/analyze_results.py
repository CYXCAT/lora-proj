"""Summarize paired Part 2 outputs without recomputing model answers."""
import json,sys,collections
from pathlib import Path
root=Path(sys.argv[1]); results={}; maps={}
for name in ('A_direct','B_agentflow','C_part1','D_part2'):
 folder=root/name; rows=[json.loads(l) for l in (folder/('preds_regraded.jsonl' if '--regraded' in sys.argv else 'preds.jsonl')).read_text().splitlines()]
 summary=json.loads((folder/'summary.json').read_text());by_id={r['id']:r for r in rows}
 if len(rows)!=len(by_id):raise ValueError('Duplicate question IDs in '+name)
 maps[name]=by_id
 results[name]={'correct':sum(bool(x['correct']) for x in rows),'total':len(rows),'run_errors':summary['run_errors'],'reasons':dict(collections.Counter(x['reason'] for x in rows)),'tool_steps':summary.get('tool_steps',{})}
if len({frozenset(x) for x in maps.values()}) != 1:raise ValueError('Different question lists')
for left,right in [('B_agentflow','C_part1'),('C_part1','D_part2')]:
 a,b=maps[left],maps[right];n=len(a);wins=sum(not a[k]['correct'] and b[k]['correct'] for k in a);loss=sum(a[k]['correct'] and not b[k]['correct'] for k in a)
 results[right+'_minus_'+left]={'percentage_points':100*(wins-loss)/n,'improved_questions':wins,'regressed_questions':loss}
print(json.dumps(results,indent=2,ensure_ascii=False))
