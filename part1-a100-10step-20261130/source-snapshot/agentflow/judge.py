"""Answer judging, shared by evaluation (all groups) and the training reward.

judge_llm     - Bamboogle / NQ / DeepMath: normalized exact match first, else LLM judge
                (author's GPT-4o prompt; judge model set by JUDGE_MODEL / JUDGE_BASE_URL).
judge_numeric - Part 2 arithmetic: compare the last number in the prediction to the reference.
Both return (correct: bool, reason: str).
"""
import os
import re
import string

from . import prompts as P
from .llm import chat


NUMBER = r"(-?\d+(?:\.\d+)?)"


def normalize(s):
    """SQuAD-style: lowercase, drop punctuation and articles -- but numbers keep their sign and
    decimal point (else '1.2' == '12' and '-1' == '1'). Thousands separators are removed first."""
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(s).lower())
    parts = re.split(NUMBER, s)  # odd indices are numbers, kept verbatim
    s = " ".join(p if i % 2 else "".join(c for c in p if c not in string.punctuation) for i, p in enumerate(parts))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def judge_llm(question, references, prediction):
    if not str(prediction).strip():
        return False, "empty"
    refs = references if isinstance(references, list) else [references]
    if any(normalize(r) == normalize(prediction) for r in refs):
        return True, "exact_match"
    out = chat(P.JUDGE.format(question=question, prediction=prediction, reference="; ".join(map(str, refs))),
               model=os.getenv("JUDGE_MODEL", "base"), base_url=os.getenv("JUDGE_BASE_URL"), max_tokens=512)
    verdict = re.findall(r"\b(true|false)\b", out.lower())
    if not verdict:
        return False, "judge_unparseable"
    return verdict[-1] == "true", f"llm_{verdict[-1]}"


def last_number(text):
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(text).replace(",", "").replace("$", ""))
    return float(nums[-1]) if nums else None


def judge_numeric(question, reference, prediction):
    """References are rounded to 2 decimals, so allow half a cent of rounding difference."""
    if not str(prediction).strip():
        return False, "empty"
    pred = last_number(prediction)
    if pred is None:
        return False, "unparseable"
    ok = abs(pred - float(reference)) <= 0.005 + 1e-9
    return ok, "numeric_match" if ok else "numeric_mismatch"


def judge(kind, question, reference, prediction):
    return (judge_numeric if kind == "numeric" else judge_llm)(question, reference, prediction)
