"""Tools available to the Executor. Each tool is `fn(query: str) -> str` plus metadata
that the Planner reads. Kept to the paper's core set minus the paid ones:

  Base_Generator_Tool   - the base LLM answers a sub-question directly
  Python_Coder_Tool     - the base LLM writes Python, we run it (subprocess, timeout)
  Wikipedia_Search_Tool - free MediaWiki API: search titles, return the most relevant paragraphs
  Google_Search_Tool    - only enabled if SERPER_API_KEY is set (paper uses Gemini-grounded Google search)
"""
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache

import requests

from .llm import chat

WIKI_API = "https://en.wikipedia.org/w/api.php"
_WIKI_LOCK = threading.Lock()
_WIKI_LAST_REQUEST = 0.0
_WIKI_MAX_ATTEMPTS = 3


class WikipediaError(RuntimeError):
    """An HTTP, decoding or MediaWiki API failure with diagnostic context."""


def _wiki_retry_delay(response, attempt):
    """Honor Retry-After; return None when it exceeds the bounded retry budget."""
    value = response.headers.get("Retry-After", "")
    try:
        seconds = max(0.0, float(value))
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            seconds = float(2 ** attempt)
    return seconds if seconds <= 60 else None


def require_wikipedia_config():
    """Fail before expensive model runs if the required Wikimedia identity is missing."""
    user_agent = os.getenv("WIKI_USER_AGENT", "").strip()
    if not user_agent:
        raise WikipediaError("Set WIKI_USER_AGENT to your project name/version and real contact information")
    return user_agent


def _wiki_get(params):
    """Make serialized Wikimedia requests, retry transient failures and report useful errors."""
    global _WIKI_LAST_REQUEST
    user_agent = require_wikipedia_config()
    interval = float(os.getenv("WIKI_MIN_INTERVAL_SECONDS", "1"))
    if interval < 0:
        raise ValueError("WIKI_MIN_INTERVAL_SECONDS must be non-negative")
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    # Lock covers the request and retries, preventing concurrent workers from overwhelming MediaWiki.
    with _WIKI_LOCK:
        for attempt in range(_WIKI_MAX_ATTEMPTS):
            wait = interval - (time.monotonic() - _WIKI_LAST_REQUEST)
            if wait > 0:
                time.sleep(wait)
            try:
                _WIKI_LAST_REQUEST = time.monotonic()
                response = requests.get(WIKI_API, headers=headers, timeout=15, params=params)
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt + 1 == _WIKI_MAX_ATTEMPTS:
                    raise WikipediaError(f"Wikipedia network error after {_WIKI_MAX_ATTEMPTS} attempts: {type(exc).__name__}: {exc}") from exc
                time.sleep(2 ** attempt)
                continue
            if response.status_code == 429 or 500 <= response.status_code < 600:
                delay = _wiki_retry_delay(response, attempt)
                if attempt + 1 < _WIKI_MAX_ATTEMPTS and delay is not None:
                    time.sleep(delay)
                    continue
            if not response.ok:
                raise WikipediaError(f"Wikipedia HTTP {response.status_code}; content-type={response.headers.get('Content-Type', '')}; body={response.text[:200]!r}")
            try:
                payload = response.json()
            except ValueError as exc:
                raise WikipediaError(f"Wikipedia returned non-JSON; HTTP {response.status_code}; content-type={response.headers.get('Content-Type', '')}; body={response.text[:200]!r}") from exc
            if not isinstance(payload, dict):
                raise WikipediaError("Wikipedia returned an unexpected JSON document")
            if "error" in payload:
                raise WikipediaError(f"Wikipedia API error: {payload['error']}")
            return payload
    raise WikipediaError("Wikipedia request failed")


def base_generator(query):
    return chat(query, max_tokens=1024)


def python_coder(query):
    code = chat(
        "Write a short, self-contained Python 3 script that solves the task below and prints the result "
        "with print(). Use only the standard library. Output only the code in one ```python block.\n\n"
        f"Task: {query}",
        max_tokens=1024,
    )
    m = re.search(r"```(?:python)?\n(.*?)```", code, re.S)
    code = m.group(1) if m else code
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
        out = (p.stdout + p.stderr).strip()[-2000:]
    except subprocess.TimeoutExpired:
        out = "Error: execution timed out after 10s"
    return f"Generated code:\n{code}\nExecution output:\n{out}"


@lru_cache(maxsize=4096)
def _wiki_page(title):
    payload = _wiki_get({"action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
                         "format": "json", "redirects": 1})
    page = next(iter(payload["query"]["pages"].values()))
    return page.get("extract", "")


@lru_cache(maxsize=4096)
def wikipedia_search(query, n_pages=3, n_paragraphs=3):
    payload = _wiki_get({"action": "query", "list": "search", "srsearch": query,
                         "srlimit": n_pages, "format": "json"})
    titles = [h["title"] for h in payload["query"]["search"]]
    if not titles:
        return "No Wikipedia pages found."
    words = set(re.findall(r"\w+", query.lower()))
    out = []
    for t in titles:
        paras = [p for p in _wiki_page(t).split("\n") if len(p) > 40]
        if not paras:
            continue
        # intro paragraph + the paragraphs sharing the most words with the query
        best = sorted(paras[1:], key=lambda p: -len(words & set(re.findall(r"\w+", p.lower()))))[:n_paragraphs]
        out.append(f"## {t}\n" + "\n".join([paras[0]] + best)[:2500])
    return "\n\n".join(out)


def google_search(query):
    r = requests.post("https://google.serper.dev/search", timeout=15,
                      headers={"X-API-KEY": os.environ["SERPER_API_KEY"]}, json={"q": query, "num": 5})
    j = r.json()
    out = []
    if "answerBox" in j:
        out.append(str(j["answerBox"].get("answer") or j["answerBox"].get("snippet", "")))
    out += [f"{o['title']}: {o.get('snippet', '')}" for o in j.get("organic", [])[:5]]
    return "\n".join(out) or "No results."


TOOLS = {
    "Base_Generator_Tool": (base_generator, {
        "tool_description": "A generalized tool that takes query from the user, and answers the question step by step to the best of its ability.",
        "input_types": {"query": "str - The query that includes query from the user to guide the agent to generate response."},
        "limitations": "It may hallucinate facts; it has no access to external or up-to-date information."}),
    "Python_Coder_Tool": (python_coder, {
        "tool_description": "A tool that generates and executes simple Python code snippets for basic arithmetical calculations and math-related problems.",
        "input_types": {"query": "str - A clear, specific description of the arithmetic calculation or math problem to be solved, including any necessary numerical inputs."},
        "limitations": "Standard library only; 10 second timeout; no internet access."}),
    "Wikipedia_Search_Tool": (wikipedia_search, {
        "tool_description": "A tool that searches Wikipedia and returns the most relevant paragraphs of the top matching pages.",
        "input_types": {"query": "str - The search query for Wikipedia."},
        "limitations": "Only Wikipedia content. Use specific, targeted queries (e.g. an entity name), one fact per search."}),
}
if os.getenv("SERPER_API_KEY"):
    TOOLS["Google_Search_Tool"] = (google_search, {
        "tool_description": "A web search tool that returns Google search results (titles and snippets) for a query.",
        "input_types": {"query": "str - The search query to find information on the web."},
        "limitations": "Returns short snippets only; use specific queries."})
