"""Generate a short output from a saved LoRA adapter."""
import argparse, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from dataset import read_jsonl

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True); p.add_argument("--adapter", required=True)
    p.add_argument("--data", required=True); p.add_argument("--max-new-tokens", type=int, default=64)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.adapter)
    base = AutoModelForCausalLM.from_pretrained(args.base_model)
    model = PeftModel.from_pretrained(base, args.adapter); model.eval()
    outputs = []
    for row in read_jsonl(args.data):
        prompt = f"Environment: {row.get('environment', 'unknown')}\n{row['instruction']}\nAnswer:\n"
        x = tok(prompt, return_tensors="pt")
        y = model.generate(**x, max_new_tokens=args.max_new_tokens, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        outputs.append({"instruction": row["instruction"],
                        "prediction": tok.decode(y[0][x["input_ids"].shape[1]:],
                                                 skip_special_tokens=True)})
    print(json.dumps(outputs, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
