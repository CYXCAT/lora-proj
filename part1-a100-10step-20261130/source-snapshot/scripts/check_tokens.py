"""GPU sanity check that the trainer scores exactly what vLLM sampled (run next to scripts/serve.sh):
  modal run modal_app.py::main --gpu-util 0.4 --cmd "python scripts/check_tokens.py"
For a few real Planner prompts: sample at T=0.7, then compare vLLM's per-token log-probs with
train.response_logps on train.encode(...). vLLM reports raw (T=1) log-probs, so compare at T=1."""
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train  # noqa: E402
from agentflow import prompts as P  # noqa: E402
from agentflow.agent import tool_metadata  # noqa: E402
from agentflow.llm import _create  # noqa: E402

name = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16).to(train.DEVICE).eval()
meta = tool_metadata()
qs = [json.loads(l)["question"] for l in open("data/bamboogle_test.jsonl")][:9]
for q, max_tokens in zip(qs, [1024] * 8 + [20]):  # the last one is cut off -> finish_reason 'length'
    prompt = P.NEXT_STEP.format(question=q + P.ANSWER_FORMAT, analysis="(none)", tools=list(meta), metadata=meta, memory="{}")
    c = _create(prompt, "base", 0.7, max_tokens, None, 3, logprobs=True, top_p=1.0,
                presence_penalty=0.0, frequency_penalty=0.0,
                extra_body={"return_tokens_as_token_ids": True, "top_k": -1, "repetition_penalty": 1.0})
    ids = [int(t.token.removeprefix("token_id:")) for t in c.logprobs.content]
    vllm_lp = torch.tensor([t.logprob for t in c.logprobs.content])
    full, n = train.encode(tok, prompt, ids, c.finish_reason, 16384)
    with torch.no_grad():
        ours = train.response_logps(model, full, n, 1.0).cpu()[: len(ids)]
    diff = (ours - vllm_lp).abs()
    if diff.mean().item() > 0.1:
        raise RuntimeError(f"vLLM and local token log-probs diverged: mean {diff.mean().item():.4f}")
    print(f"finish={c.finish_reason} n_sampled={len(ids)} n_scored={n} last_id_is_eos={ids[-1] == tok.convert_tokens_to_ids('<|im_end|>')} "
          f"decode==text={tok.decode(ids, skip_special_tokens=True) == c.message.content} "
          f"old_retokenize+eos==ids={tok(c.message.content, add_special_tokens=False).input_ids + [tok.convert_tokens_to_ids('<|im_end|>')] == ids} "
          f"|logp diff| mean={diff.mean():.4f} max={diff.max():.4f}", flush=True)
