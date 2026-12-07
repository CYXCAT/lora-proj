"""Small JSONL instruction/target dataset and causal-LM collator."""
from __future__ import annotations
import json
from pathlib import Path
import torch

def read_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"empty dataset: {path}")
    for i, row in enumerate(rows):
        if not row.get("instruction") or "target" not in row:
            raise ValueError(f"row {i} needs instruction and target")
    return rows

def encode_row(row, tokenizer, max_length):
    prompt = f"Environment: {row.get('environment', 'unknown')}\n{row['instruction']}\nAnswer:\n"
    target = str(row["target"])
    p = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_length)
    t = tokenizer(target, add_special_tokens=False, truncation=True,
                  max_length=max(1, max_length - len(p["input_ids"])))
    ids = p["input_ids"] + t["input_ids"] + [tokenizer.eos_token_id]
    labels = [-100] * len(p["input_ids"]) + t["input_ids"] + [tokenizer.eos_token_id]
    return {"input_ids": ids[:max_length], "labels": labels[:max_length]}

class CausalCollator:
    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id
    def __call__(self, features):
        n = max(len(x["input_ids"]) for x in features)
        ids, labels, mask = [], [], []
        for x in features:
            pad = n - len(x["input_ids"])
            ids.append(x["input_ids"] + [self.pad_id] * pad)
            labels.append(x["labels"] + [-100] * pad)
            mask.append([1] * len(x["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}
