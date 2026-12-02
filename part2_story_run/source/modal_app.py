"""Run any repo command on one Modal H100 next to a vLLM server (scripts/serve.sh).

  modal run modal_app.py --cmd "python eval.py --data data/bamboogle_test.jsonl --mode direct --out results/part1/direct"
  modal run --detach modal_app.py --gpu-util 0.45 --cmd "python train.py --run part1 ..."   # survives laptop disconnect

ckpt/, results/ and logs/ live on the Modal Volume "agentflow-mini"; the HF model cache on "agentflow-mini-hf".
Fetch outputs with:  modal volume get agentflow-mini results/part1 .
"""
import os
import subprocess
import threading
import time

import modal

app = modal.App("agentflow-mini")
vol = modal.Volume.from_name("agentflow-mini", create_if_missing=True)
hf_cache = modal.Volume.from_name("agentflow-mini-hf", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl")
    .pip_install("vllm==0.10.1.1", "transformers==4.56.2", "peft==0.17.1", "openai", "datasets", "pandas", "pyarrow",
                 "matplotlib", "requests", "pytest")
    .env({"HF_HOME": "/hf", "LLM_BASE_URL": "http://localhost:8000/v1", "BASE_MODEL": "Qwen/Qwen2.5-7B-Instruct",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(".", "/root/repo", ignore=[".venv", "ckpt", "results", "logs", ".env", ".env.*", "**/__pycache__", "*.md"])
)


def _commit_loop():
    while True:  # make ckpt/metrics visible to `modal volume get` while the job runs
        time.sleep(60)
        try:
            vol.commit()
        except Exception:
            pass


# Forward the caller-provided Wikimedia identity to both remote environments.
_wiki_env = {k: os.environ[k] for k in ("WIKI_USER_AGENT", "WIKI_MIN_INTERVAL_SECONDS") if os.environ.get(k)}
_wiki_secrets = [modal.Secret.from_dict(_wiki_env)] if _wiki_env else []


@app.function(image=image, gpu="A100-80GB", timeout=4 * 60 * 60, volumes={"/vol": vol, "/hf": hf_cache}, secrets=_wiki_secrets)
def run(cmd: str, gpu_util: float = 0.9):
    os.chdir("/root/repo")
    for d in ["ckpt", "results", "logs"]:
        os.makedirs(f"/vol/{d}", exist_ok=True)
        if not os.path.exists(d):
            os.symlink(f"/vol/{d}", d)
    threading.Thread(target=_commit_loop, daemon=True).start()

    log = open(f"logs/vllm_{int(time.time())}.log", "w")
    server = subprocess.Popen(["bash", "scripts/serve.sh"], env={**os.environ, "GPU_UTIL": str(gpu_util)},
                              stdout=log, stderr=subprocess.STDOUT)
    for _ in range(180):  # first run downloads ~15GB of weights
        if server.poll() is not None:
            raise RuntimeError("vLLM exited, see " + log.name)
        if subprocess.run(["curl", "-sf", "localhost:8000/health"], capture_output=True).returncode == 0:
            break
        time.sleep(10)
    print("vLLM ready:", subprocess.run(["curl", "-s", "localhost:8000/v1/models"], capture_output=True, text=True).stdout)

    t0 = time.time()
    rc = subprocess.run(cmd, shell=True).returncode
    print(f"command exited {rc} after {(time.time() - t0) / 60:.1f} min")
    server.terminate()
    vol.commit()
    return rc


@app.local_entrypoint()
def main(cmd: str, gpu_util: float = 0.9):
    print("exit code:", run.remote(cmd, gpu_util))


@app.function(image=image, timeout=120, secrets=_wiki_secrets)
def wiki_probe():
    """Run a no-GPU network check from a Modal container before starting evaluation."""
    os.chdir("/root/repo")
    subprocess.run(["python", "scripts/check_wikipedia.py"], check=True)


@app.local_entrypoint()
def diagnose_wikipedia():
    wiki_probe.remote()
