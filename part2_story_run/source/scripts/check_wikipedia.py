"""Check both MediaWiki search and page extraction without a GPU or LLM server."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentflow.tools import wikipedia_search

if __name__ == "__main__":
    result = wikipedia_search("Citibank")
    if not result.strip() or result == "No Wikipedia pages found.":
        raise SystemExit("Wikipedia returned no usable page content")
    print("Wikipedia search and page extraction succeeded:\n" + result[:600])
