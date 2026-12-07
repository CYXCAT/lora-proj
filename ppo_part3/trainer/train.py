"""Run a LoRA causal-LM trainer; supports a one-step debug run."""
from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import CausalCollator, encode_row, read_jsonl
from model import load_model, save_adapter

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--train", default="trainer/data/train.jsonl")
    p.add_argument("--eval", default="trainer/data/eval.jsonl")
    p.add_argument("--output", default="checkpoints/trainer_debug")
    p.add_argument("--max-steps", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--target-modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    train_rows, eval_rows = read_jsonl(args.train), read_jsonl(args.eval)
    bundle = load_model(args.model_name, args.lora_r, args.lora_alpha, 0.05, args.target_modules)
    train = [encode_row(x, bundle.tokenizer, args.max_length) for x in train_rows]
    eval_data = [encode_row(x, bundle.tokenizer, args.max_length) for x in eval_rows]
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                        collate_fn=CausalCollator(bundle.tokenizer))
    optimizer = torch.optim.AdamW((p for p in bundle.model.parameters() if p.requires_grad), lr=args.lr)
    before = {n: p.detach().clone() for n, p in bundle.model.named_parameters() if p.requires_grad}
    bundle.model.train(); step = 0; losses = []; t0 = time.time()
    while step < args.max_steps:
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            batch = {k: v.to(bundle.model.device) for k, v in batch.items()}
            loss = bundle.model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step + 1}: {loss}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(bundle.model.parameters(), 1.0)
            optimizer.step(); step += 1; losses.append(float(loss.detach()))
            print(json.dumps({"step": step, "loss": losses[-1], "grad_norm": float(grad_norm)}), flush=True)
            if step >= args.max_steps: break
    changed = sum(not torch.equal(before[n], p.detach()) for n, p in bundle.model.named_parameters() if p.requires_grad)
    save_adapter(bundle, str(out))
    torch.save({"step": step, "model_name": args.model_name, "losses": losses,
                "trainable_tensors_changed": changed, "train_rows": len(train_rows),
                "eval_rows": len(eval_rows), "elapsed_seconds": time.time() - t0}, out / "trainer_state.pt")
    print(json.dumps({"checkpoint_saved": True, "reload_required": str(out),
                      "trainable_tensors_changed": changed, "eval_rows": len(eval_data)}), flush=True)

if __name__ == "__main__": main()
