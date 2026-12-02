import csv
import json
import math
from collections import Counter
from pathlib import Path

source = Path('/Users/yingxiao/Documents/final_SelfImprovingAI/results/part1_cont5_a100_20261130_c91d72')
out = Path(__file__).resolve().parent
# AI second review of all 375 stored outputs; changes and ambiguous answers documented below.
changes = {
    ('A','bamboogle-9'): (True, '给出 Darwin 的正确书名，附加副标题不改变答案。', ''),
    ('B','bamboogle-15'): (True, '问题参考答案只要求年份；回答明确包含 1827。', ''),
    ('B','bamboogle-17'): (False, '参考答案 Jane Shirley Smith；回答 Jane Fonda，是不同的人。', ''),
    ('B','bamboogle-48'): (True, 'Onyango Obama 是 Hussein Onyango Obama 的可识别简称。', 'https://archive.amarkfoundation.org/obamainfo/2-PDF-early-years/kenya_republic_govt_website_obama_senior_early_years.pdf'),
    ('C','bamboogle-48'): (True, 'Onyango Obama 是 Hussein Onyango Obama 的可识别简称。', 'https://archive.amarkfoundation.org/obamainfo/2-PDF-early-years/kenya_republic_govt_website_obama_senior_early_years.pdf'),
    ('B','bamboogle-94'): (True, 'Rev. Charles Tupper 指作为 Sir Charles Tupper 之父的牧师。', 'https://academic.oup.com/oxford-dictionary-of-national-biography/reference/63486/reference-article-abstract/582939953'),
    ('C','bamboogle-1'): (True, 'Titan III-E/Centaur 与 Titan IIIE 为同一发射火箭的相容名称。', 'https://science.nasa.gov/mission/voyager/voyager-2/'),
    ('C','bamboogle-108'): (False, '回答 Temür Khan / Ayurbarwada；参考为 Toghon Temür，是不同人物。', 'https://www.cambridge.org/core/books/abs/cambridge-history-of-china/shunti-and-the-end-of-yuan-rule-in-china/9103B8F5F75E8F19C5D17D9221CFCB10'),
}
uncertain = {
    ('A','bamboogle-24'): '问矿物，回答 calcium carbonate 是化学成分而非明确指定 calcite 矿物；评分口径存在歧义。',
    ('A','bamboogle-75'): '在美国语境中给出 Jimmy Fallon，同时给出英国其他答案并要求说明国家；是否接受取决于对多选项和条件答案的规则。',
    ('A','bamboogle-93'): '先说无法确定，又称其父 Andries van Vesalius；姓名可能是参考答案异写，但回答自相矛盾。',
    ('B','bamboogle-12'): '回答铝与钛合金都是主要材料，没有明确指出钛为主要成分。',
    ('C','bamboogle-12'): '回答钛和 Inconel 的组合，但没有明确哪一种为主要成分。',
}
rows=[]
for label,group in [('A','A_direct'),('B','B_agentflow'),('C','C_flow_grpo')]:
    for line in (source/group/'preds.jsonl').read_text().splitlines():
        x=json.loads(line); key=(label,x['id']); original=bool(x['correct'])
        if key in uncertain:
            verdict='uncertain'; reason=uncertain[key]; evidence=''
        elif key in changes:
            value,reason,evidence=changes[key]; verdict='correct' if value else 'incorrect'
            assert value != original, key
        else:
            verdict='correct' if original else 'incorrect'
            reason=('经第二次 AI 复核，核心答案与参考答案相符。' if original else '经第二次 AI 复核，核心答案与参考答案不符、缺失或不完整。')
            evidence=''
        rows.append({'group':label,'id':x['id'],'question':x['question'],
                     'reference':x['reference_answer'],'prediction':x['prediction'],
                     'original_correct':original,'review_verdict':verdict,'review_reason':reason,'evidence_url':evidence})
assert len(rows)==375 and len(changes)==8 and len(uncertain)==5
with (out/'reviewed-predictions.jsonl').open('w') as f:
    for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
with (out/'reviewed-predictions.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader()
    for row in rows: w.writerow({**row,'reference':json.dumps(row['reference'],ensure_ascii=False)})
groups={}
for g in 'ABC':
    a=[x for x in rows if x['group']==g]; c=Counter(x['review_verdict'] for x in a)
    groups[g]={'total':len(a),'original_correct':sum(x['original_correct'] for x in a),
               'confirmed_correct':c['correct'],'confirmed_incorrect':c['incorrect'],
               'uncertain':c['uncertain'],'range': [c['correct'],c['correct']+c['uncertain']]}
assert groups['A']['range']==[23,26] and groups['B']['range']==[53,54] and groups['C']['range']==[45,46],groups
b={x['id']:x for x in rows if x['group']=='B'}; c={x['id']:x for x in rows if x['group']=='C'}
pairs=[(b[i],c[i]) for i in b if b[i]['review_verdict']!='uncertain' and c[i]['review_verdict']!='uncertain']
b_only=sum(x['review_verdict']=='correct' and y['review_verdict']=='incorrect' for x,y in pairs)
c_only=sum(x['review_verdict']=='incorrect' and y['review_verdict']=='correct' for x,y in pairs)
n=b_only+c_only
p=min(1, 2*sum(math.comb(n,i) for i in range(min(b_only,c_only)+1))/(2**n)) if n else 1
summary={'groups':groups,'confirmed_bc_pairs':len(pairs),'B_only':b_only,'C_only':c_only,
         'mcnemar_exact_p_confirmed_pairs':p,'certain_changes':len(changes),'uncertain_rows':len(uncertain),
         'method':'Second AI review against provided references; not blinded and not exhaustive independent fact checking. Five uncertain answers excluded from confirmed counts.'}
(out/'regrade-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
