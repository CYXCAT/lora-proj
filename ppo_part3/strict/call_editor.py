import argparse, json, os
from pathlib import Path
from openai import OpenAI
import torch
from pipeline import validate_response

p=argparse.ArgumentParser(); p.add_argument("--env",required=True); p.add_argument("--root",default="strict"); a=p.parse_args()
root=Path(a.root); spec=json.loads((root/"specs"/a.env/"spec.json").read_text())
if not os.getenv("OPENAI_API_KEY"): raise SystemExit("OPENAI_API_KEY is missing")
r=OpenAI(timeout=300).responses.create(model=os.getenv("OPENAI_MODEL","gpt-6.2-astra"),input=(root/"specs"/a.env/"prompt.txt").read_text(),reasoning={"effort":"low"},max_output_tokens=128000)
out=root/"responses"/a.env; out.mkdir(parents=True,exist_ok=True); (out/"response.json").write_text(r.output_text)
try:
    state=validate_response(r.output_text,spec); torch.save(state,out/"policy.pt"); result={"valid":True}
except Exception as e:
    result={"valid":False,"error":str(e)}
(out/"validation.json").write_text(json.dumps(result,indent=2)); print(json.dumps(result))
