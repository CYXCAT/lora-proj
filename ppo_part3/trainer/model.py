"""Model and LoRA construction for the Part 3 trainer."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

@dataclass
class ModelBundle:
    model: torch.nn.Module
    tokenizer: object

def load_model(model_name: str, lora_r: int, lora_alpha: int, lora_dropout: float,
               target_modules: Iterable[str], device: str = "auto") -> ModelBundle:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"torch_dtype": torch.float32}
    if device != "cpu" and torch.cuda.is_available():
        kwargs["torch_dtype"] = torch.bfloat16
        kwargs["device_map"] = device
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=lora_r, lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout, bias="none", target_modules=list(target_modules))
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return ModelBundle(model=model, tokenizer=tokenizer)

def save_adapter(bundle: ModelBundle, output_dir: str):
    bundle.model.save_pretrained(output_dir)
    bundle.tokenizer.save_pretrained(output_dir)
