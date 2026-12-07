"""One-step Qwen 7B LoRA trainer smoke test on Modal."""
import os
import subprocess
import modal

app = modal.App("part3-qwen-trainer-debug")
hf = modal.Volume.from_name("part3-qwen-hf", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.56.2",
        "peft==0.17.1",
        "accelerate",
        "safetensors",
        "sentencepiece",
    )
    .add_local_dir(".", "/root/repo", ignore=[
        ".git", ".part3-venv", ".deps", "results", "checkpoints",
        "astra.env", ".env", ".env.*", "**/*secret*", "**/__pycache__",
    ])
)


@app.function(image=image, gpu="H100", timeout=45 * 60, volumes={"/hf": hf})
def run():
    os.chdir("/root/repo/ppo_part3")
    os.environ["HF_HOME"] = "/hf"
    cmd = [
        "python", "trainer/train.py",
        "--model-name", "Qwen/Qwen2.5-7B-Instruct",
        "--train", "trainer/data/train.jsonl",
        "--eval", "trainer/data/eval.jsonl",
        "--output", "/hf/trainer_debug",
        "--max-steps", "1",
        "--batch-size", "1",
        "--max-length", "256",
        "--lora-r", "8",
        "--lora-alpha", "16",
        "--target-modules", "q_proj", "k_proj", "v_proj", "o_proj",
    ]
    subprocess.run(cmd, check=True)
    return "qwen_7b_one_step_complete"


@app.local_entrypoint()
def main():
    print(run.remote())
