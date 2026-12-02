"""Answer judging, shared by evaluation (all groups) and the training reward.

judge_llm     - Bamboogle / NQ / DeepMath: normalized exact match first, else LLM judge
                (author's GPT-4o prompt; judge model set by JUDGE_MODEL / JUDGE_BASE_URL).
judge_numeric - Part 2 arithmetic: parse an explicit or unambiguous numeric answer.
Both return (correct: bool, reason: str).
"""
import os
import re
import string
from decimal import Decimal, InvalidOperation, DivisionByZero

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


# A numeric answer may be a signed decimal, a thousands-separated value, or a simple fraction.
_NUM = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+"
_NUMBER_OR_FRACTION = re.compile(rf"(?<![\w.])(?:{_NUM})(?:\s*/\s*(?:{_NUM}))?(?!\w|\.\d)")
_ANSWER = re.compile(r"(?i)\b(?:the\s+)?(?:final\s+)?answer\b(?:\s+is|\s*[:=])?\s*")
_RESULT_CLAUSE = re.compile(rf"(?i)(?:\b(?:is|equals?|resulting in|has|totaling|totalling)\s*|=\s*)\$?\s*({_NUMBER_OR_FRACTION.pattern})")
_REFUSAL = re.compile(r"(?i)\b(?:cannot|can't|could not|couldn't|unable to|insufficient|not enough|not provided|not possible|do not know|don't know|unknown|no answer)\b")


def _numeric_value(token):
    token = token.replace(',', '').replace(' ', '').replace('−', '-')
    try:
        if '/' in token:
            a, b = token.split('/', 1)
            return Decimal(a) / Decimal(b)
        return Decimal(token)
    except (InvalidOperation, DivisionByZero, ZeroDivisionError):
        return None


def parse_numeric_answer(prediction):
    """Prefer an explicit final answer; reject refusals and ambiguous multiple numbers.

    Predictions reaching here were already extracted by the solver. The parser deliberately
    rejects ambiguous multi-number text instead of accidentally rewarding a number in reasoning.
    """
    text = str(prediction).strip().replace('−', '-')
    if not text:
        return None, 'empty'
    # Ignore a trailing formatting note, not a substantive second answer.
    text = re.sub(r"(?i)\s*\([^()]*round(?:ed|ing)?[^()]*\)\s*[.!]?$", '', text)
    anchors = list(_ANSWER.finditer(text))
    if anchors:
        tail = text[anchors[-1].end():].lstrip(' *$\\({[')
        if _REFUSAL.search(tail[:100]):
            return None, 'unparseable'
        candidate = _NUMBER_OR_FRACTION.match(tail)
        if candidate:
            value = _numeric_value(candidate.group(0))
            return (value, 'parsed') if value is not None and value.is_finite() else (None, 'unparseable')
    conclusion = re.split(r'(?i)\b(?:therefore|thus|hence)\b', text)[-1]
    if _REFUSAL.search(conclusion):
        return None, 'unparseable'
    clauses = list(_RESULT_CLAUSE.finditer(conclusion))
    if clauses:
        token = clauses[-1].group(1)
        value = _numeric_value(token)
        return (value, 'parsed') if value is not None and value.is_finite() else (None, 'unparseable')
    tokens = _NUMBER_OR_FRACTION.findall(text)
    if len(tokens) != 1:
        return None, 'unparseable'
    value = _numeric_value(tokens[0])
    return (value, 'parsed') if value is not None and value.is_finite() else (None, 'unparseable')


def judge_numeric(question, reference, prediction):
    """References use two-decimal rounding; allow half a cent of difference."""
    pred, reason = parse_numeric_answer(prediction)
    if pred is None:
        return False, reason
    try:
        gold = Decimal(str(reference).replace(',', ''))
        ok = abs(pred - gold) <= Decimal('0.005000001')
    except (InvalidOperation, ValueError):
        raise ValueError(f'Invalid numeric reference: {reference!r}')
    return ok, 'numeric_match' if ok else 'numeric_mismatch'


def judge(kind, question, reference, prediction):
    return (judge_numeric if kind == "numeric" else judge_llm)(question, reference, prediction)
