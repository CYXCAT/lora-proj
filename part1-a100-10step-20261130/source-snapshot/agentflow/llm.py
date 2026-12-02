"""One OpenAI-compatible chat call. All modules (Planner, Executor, Verifier, Generator,
tools, judge) go through here; only the `model` name differs.

vLLM serves the frozen base as "base" and every LoRA adapter under its own name, so
switching the Planner between untrained / Part-1 / Part-2 is just a different model string.
"""
import os
import time

from openai import OpenAI

_clients = {}


def _client(base_url):
    if base_url not in _clients:
        key = os.getenv("OPENAI_API_KEY") if "api.openai.com" in base_url else os.getenv("LLM_API_KEY", "EMPTY")
        _clients[base_url] = OpenAI(base_url=base_url, api_key=key, timeout=300)
    return _clients[base_url]


def _create(prompt, model, temperature, max_tokens, base_url, retries, **extra):
    model = model or os.getenv("BASE_MODEL_NAME", "base")
    base_url = base_url or os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
    for attempt in range(retries):
        try:
            return _client(base_url).chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                temperature=temperature, max_tokens=max_tokens, **extra).choices[0]
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def chat(prompt, model=None, temperature=0.0, max_tokens=2048, base_url=None, retries=3):
    return _create(prompt, model, temperature, max_tokens, base_url, retries).message.content or ""


def chat_tokens(prompt, model=None, temperature=0.0, max_tokens=1024, base_url=None, retries=3):
    """Like chat(), but also returns the exact sampled token ids and finish_reason (vLLM only).
    The trainer scores these ids instead of re-tokenizing the text, so the ratio is over what was sampled."""
    c = _create(prompt, model, temperature, max_tokens, base_url, retries, logprobs=True,
                top_p=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                extra_body={"return_tokens_as_token_ids": True, "top_k": -1, "repetition_penalty": 1.0})
    ids = [int(t.token.removeprefix("token_id:")) for t in c.logprobs.content]
    return c.message.content or "", ids, c.finish_reason
