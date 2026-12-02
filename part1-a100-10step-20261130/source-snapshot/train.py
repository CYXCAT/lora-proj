"""Flow-GRPO with LoRA on the Planner, one GPU shared with a vLLM server.

Each step:
  1. publish the current LoRA to vLLM (save_pretrained + /v1/load_lora_adapter)
  2. roll out `--group` full AgentFlow trajectories per question with that adapter as Planner
     (Executor / Verifier / Generator / tools = frozen base model)
  3. reward = judge(final answer) in {0,1}; group-normalised advantage, broadcast to every Planner turn
  4. old log-probs (current LoRA, no grad) and ref log-probs (LoRA disabled = base model)
  5. clipped Flow-GRPO loss on Planner response tokens only; AdamW on LoRA params only

  python train.py --run part1 --data data/general_train.jsonl --val data/general_val.jsonl
  python train.py --run part2 --data data/part2_train.jsonl  --val data/part2_validation.jsonl --judge numeric
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from agentflow.agent import solve
from agentflow.grpo import group_advantages, turn_loss
from agentflow.judge import judge
from agentflow.tools import TOOLS, require_wikipedia_config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------- model side
def load_policy(model_name, r, alpha, init_adapter=None):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(DEVICE)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0,
                                                 target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.train()  # HF only applies gradient checkpointing in train mode (dropout is 0 in Qwen and LoRA)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable), "only LoRA params may be trainable"
    model.print_trainable_parameters()
    return tok, model


def encode(tok, prompt, response_ids, finish_reason, max_len):
    """Prompt exactly as vLLM templated it + the token ids vLLM actually sampled (no re-tokenizing).
    Score returned ids only: finish_reason alone does not identify a hidden stop token.
    Returns (ids, n_response_tokens)."""
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    p = tok(text, add_special_tokens=False).input_ids
    r = list(response_ids)
    if not r or len(p) + len(r) > max_len:
        return None, 0
    return torch.tensor(p + r), len(r)


def response_logps(model, ids, n, temperature):
    """log pi_T(a_j | prefix) for the n response tokens only (prompt / tool text never gets loss).
    vLLM sampled from softmax(logits / T), so old, ref and new log-probs all use the same T."""
    logits = model(input_ids=ids[None].to(DEVICE), logits_to_keep=n + 1).logits[0, :-1].float() / temperature
    return torch.log_softmax(logits, -1).gather(-1, ids[-n:, None].to(DEVICE)).squeeze(-1)


def lora_b_norm(model):
    return sum(p.detach().float().norm() ** 2 for n, p in model.named_parameters() if "lora_B" in n).item() ** 0.5


# ---------------------------------------------------------------- vLLM side
def publish(model, run_dir, run, step, prev):
    path = (run_dir / f"step_{step}").resolve()
    model.save_pretrained(path)
    root = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1").removesuffix("/v1")
    name = f"{run}-step{step}"
    requests.post(f"{root}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": str(path)},
                  timeout=300).raise_for_status()
    if prev:
        requests.post(f"{root}/v1/unload_lora_adapter", json={"lora_name": prev}, timeout=60)
    return name


def rollout(item, policy, args, temperature):
    try:
        traj = solve(item["question"], planner_model=policy, max_steps=args.max_turns, planner_temperature=temperature)
        ok, reason = judge(args.judge, item["question"], item["reference_answer"], traj["answer"])
        return {"id": item["id"], "traj": traj, "reward": float(ok), "reason": reason}
    except Exception as e:  # counts as reward 0 and as an invalid trajectory
        return {"id": item["id"], "traj": None, "reward": 0.0, "reason": f"run_error: {e!r}"}


# ---------------------------------------------------------------- training loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--judge", choices=["llm", "numeric"], default="llm")
    ap.add_argument("--model", default=os.getenv("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--init-adapter", default=None, help="initialize trainable LoRA from an existing adapter; optimizer starts fresh")
    ap.add_argument("--data-offset", type=int, default=0, help="skip this many items in the deterministically shuffled training list")
    ap.add_argument("--batch", type=int, default=16, help="questions per step (paper: 32)")
    ap.add_argument("--group", type=int, default=8, help="rollouts per question (paper: 8)")
    ap.add_argument("--max-turns", type=int, default=3, help="paper trains with 3")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--mini-batches", type=int, default=2, help="optimizer updates per rollout batch")
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.3)
    ap.add_argument("--kl", type=float, default=0.001)
    ap.add_argument("--max-len", type=int, default=8192, help="longer Planner turns are skipped (memory)")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--val-n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if "Wikipedia_Search_Tool" in TOOLS:
        require_wikipedia_config()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_dir = Path("ckpt") / args.run
    (run_dir / "rollouts").mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    data = [json.loads(l) for l in open(args.data)]
    random.shuffle(data)
    val = [json.loads(l) for l in open(args.val)]
    random.Random(0).shuffle(val)  # val files are grouped by source; mix them before taking val_n
    val = val[: args.val_n]

    tok, model = load_policy(args.model, args.lora_r, args.lora_alpha, args.init_adapter)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    pool = ThreadPoolExecutor(args.workers)
    policy = publish(model, run_dir, args.run, 0, None)  # step 0 adapter == base model (lora_B = 0)
    log = open(run_dir / "metrics.jsonl", "a")

    for step in range(1, args.steps + 1):
        m = {"step": step}
        if (step - 1) % args.val_every == 0:  # greedy validation of the policy that is about to be trained
            val_start = time.time()
            res = list(pool.map(lambda it: rollout(it, policy, args, 0.0), val))
            m["val_sec"] = round(time.time() - val_start)
            m["val_acc"] = sum(r["reward"] for r in res) / len(res)

        # ---- 1-3: rollouts, rewards, group advantages
        t0 = time.time()
        batch = [data[(args.data_offset + (step - 1) * args.batch + i) % len(data)] for i in range(args.batch)]
        jobs = [it for it in batch for _ in range(args.group)]
        results = list(pool.map(lambda it: rollout(it, policy, args, args.temperature), jobs))
        groups = [results[i:i + args.group] for i in range(0, len(results), args.group)]
        for g in groups:
            for r, a in zip(g, group_advantages([r["reward"] for r in g])):
                r["adv"] = a
        m["rollout_sec"] = round(time.time() - t0)
        m["reward"] = sum(r["reward"] for r in results) / len(results)
        m["zero_var_groups"] = sum(all(r["adv"] == 0 for r in g) for g in groups) / len(groups)
        m["valid_traj"] = sum(r["traj"] is not None for r in results) / len(results)
        m["run_errors"] = sum(r["traj"] is None for r in results)
        wiki_steps = [s for r in results if r["traj"] for s in r["traj"]["steps"]
                      if s.get("tool") == "Wikipedia_Search_Tool"]
        m["wiki_steps"] = len(wiki_steps)
        m["wiki_errors"] = sum(bool(s.get("error")) for s in wiki_steps)
        m["wiki_empty"] = sum(not s.get("error") and not s.get("result", "").strip() or
                              (not s.get("error") and s.get("result", "").strip() == "No Wikipedia pages found.")
                              for s in wiki_steps)
        m["avg_turns"] = sum(len(r["traj"]["steps"]) for r in results if r["traj"]) / max(1, sum(r["traj"] is not None for r in results))
        with open(run_dir / "rollouts" / f"step_{step}.jsonl", "w") as f:  # rewards/advantages per group, for the demo
            for r in results:
                f.write(json.dumps({"id": r["id"], "reward": r["reward"], "adv": r["adv"], "reason": r["reason"],
                                    "answer": r["traj"] and r["traj"]["answer"],
                                    "planner_outputs": r["traj"] and [s["planner_output"] for s in r["traj"]["steps"]]}) + "\n")

        # ---- 4: encode every Planner turn of every trajectory with non-zero advantage; old & ref log-probs
        t0 = time.time()
        trajs = []
        for r in results:
            if r["adv"] == 0 or r["traj"] is None:
                continue
            turns = []
            for s in r["traj"]["steps"]:
                ids, n = encode(tok, s["planner_prompt"], s["planner_token_ids"], s["planner_finish"], args.max_len)
                if ids is None:
                    continue
                with torch.no_grad():
                    old = response_logps(model, ids, n, args.temperature)
                    with model.disable_adapter():
                        ref = response_logps(model, ids, n, args.temperature)
                turns.append((ids, n, old, ref))
            if turns:
                trajs.append((r["adv"], turns))

        # ---- 5: Flow-GRPO update: mean over tokens in a turn, over turns in a trajectory, over trajectories
        random.shuffle(trajs)
        stats = {"loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}
        n_turns = sum(len(t) for _, t in trajs)
        mbs = [mb for mb in (trajs[i::args.mini_batches] for i in range(args.mini_batches)) if mb]
        for mb in mbs:
            opt.zero_grad()
            for adv, turns in mb:
                for ids, n, old, ref in turns:
                    loss, st = turn_loss(response_logps(model, ids, n, args.temperature), old, ref, adv,
                                         args.clip_low, args.clip_high, args.kl)
                    (loss / (len(turns) * len(mb))).backward()
                    stats["loss"] += loss.item() / n_turns
                    stats["kl"] += st["kl"] / n_turns
                    stats["clip_frac"] += st["clip_frac"] / n_turns
            stats["grad_norm"] += torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0).item() / len(mbs)
            opt.step()
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
        m.update({k: round(v, 5) for k, v in stats.items()}, trained_trajs=len(trajs), trained_turns=n_turns,
                 train_sec=round(time.time() - t0), lora_B_norm=round(lora_b_norm(model), 4),
                 question_ids=[it["id"] for it in batch])

        policy = publish(model, run_dir, args.run, step, policy)
        log.write(json.dumps(m) + "\n")
        log.flush()
        print({k: v for k, v in m.items() if k != "question_ids"}, flush=True)

    model.save_pretrained(run_dir / "final")
    res = list(pool.map(lambda it: rollout(it, policy, args, 0.0), val))
    log.write(json.dumps({"step": args.steps + 1, "val_acc": sum(r["reward"] for r in res) / len(res)}) + "\n")
    print("saved", run_dir / "final")


if __name__ == "__main__":
    main()
