"""The AgentFlow loop:  Planner -> Executor -> (tool) -> Verifier -> memory, repeat; then Generator.

Only the Planner's next-step call uses `planner_model` (base or a LoRA adapter name);
every other call uses the frozen base model. `solve()` returns the full trajectory,
including each Planner (prompt, output) pair, which is exactly what Flow-GRPO trains on.
"""
import ast
import json
import re
import time

from . import prompts as P
from .llm import chat, chat_tokens
from .tools import TOOLS


def tool_metadata():
    return {name: meta for name, (_, meta) in TOOLS.items()}


def parse_next_step(text):
    """Author's regex: last 'Context: ... Sub-Goal: ... Tool Name: ...' block."""
    text = text.replace("**", "")
    m = re.findall(r"Context:\s*(.*?)Sub-Goal:\s*(.*?)Tool Name:\s*(.*?)\s*(?:```)?\s*(?=\n\n|\Z)", text, re.S)
    if not m:
        return None, None, None
    context, sub_goal, tool = (s.strip() for s in m[-1])
    canon = lambda s: "_".join(re.split(r"[ _]+", s.strip().strip("`*.").lower()))
    tool = next((t for t in TOOLS if canon(t) == canon(tool)), None)
    return context, sub_goal, tool


def parse_command(text):
    """Extract the query argument(s) of `execution = tool.execute(query=...)` without exec-ing it."""
    code = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    code = code.group(1) if code else text
    queries = []
    try:
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "execute":
                args = [k.value for k in node.keywords if k.arg == "query"] or node.args[:1]
                if args:
                    v = ast.literal_eval(args[0])
                    queries += v if isinstance(v, list) else [v]
    except (SyntaxError, ValueError):
        queries = re.findall(r'query\s*=\s*["\'](.+?)["\']\s*\)', code, re.S)
    return [str(q) for q in queries]


def parse_conclusion(text):
    m = re.findall(r"conclusion\**:?\s*\**\s*(\w+)", text, re.I)
    if m and m[-1].upper() in ("STOP", "CONTINUE"):
        return m[-1].upper()
    return "STOP" if "stop" in text.lower() else "CONTINUE"


def extract_answer(text):
    """<answer>...</answer> if present, else the text after the Generator's last 'Answer:' heading."""
    text = text or ""
    m = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    if m:
        return m[-1].strip()
    parts = re.split(r"\*{0,2}Answer\*{0,2}:\*{0,2}", text)
    return parts[-1].strip()[:500] if len(parts) > 1 else text.strip()[-300:]


def solve(question, planner_model="base", max_steps=10, planner_temperature=0.0):
    t0 = time.time()
    q = question + P.ANSWER_FORMAT
    tools, meta = list(TOOLS), tool_metadata()
    analysis = chat(P.QUERY_ANALYSIS.format(question=q, tools=tools, metadata=meta))
    memory, steps = {}, []

    for step in range(1, max_steps + 1):
        mem = json.dumps(memory, ensure_ascii=False)
        planner_prompt = P.NEXT_STEP.format(question=q, analysis=analysis, tools=tools, metadata=meta, memory=mem)
        plan, plan_ids, finish = chat_tokens(planner_prompt, model=planner_model, temperature=planner_temperature)
        context, sub_goal, tool = parse_next_step(plan)
        rec = {"step": step, "planner_prompt": planner_prompt, "planner_output": plan,
               "planner_token_ids": plan_ids, "planner_finish": finish,  # exactly what was sampled (for training)
               "context": context, "sub_goal": sub_goal, "tool": tool, "error": None}

        if tool is None:  # malformed Planner output: record it and let the Planner try again
            rec["error"] = "planner_format_or_unknown_tool"
            command, result = "No command was generated because the tool was not found.", "No result."
        else:
            command = chat(P.TOOL_COMMAND.format(question=q, sub_goal=sub_goal, tool_name=tool,
                                                 tool_metadata=meta[tool], context=context), max_tokens=512)
            queries = parse_command(command) or [sub_goal]
            try:
                result = "\n\n".join(TOOLS[tool][0](x) for x in queries[:3])
            except Exception as e:  # tool timeout / HTTP error: keep going, the Verifier sees the error
                rec["error"] = f"tool_error: {e!r}"
                result = f"Error: {e!r}"
        memory[f"Action Step {step}"] = {"tool_name": tool, "sub_goal": sub_goal, "command": command,
                                         "result": result[:4000]}

        verdict = chat(P.VERIFIER.format(question=q, tools=tools, metadata=meta, analysis=analysis,
                                         memory=json.dumps(memory, ensure_ascii=False)))
        rec.update(command=command, result=result[:4000], verifier=verdict, conclusion=parse_conclusion(verdict))
        steps.append(rec)
        if rec["conclusion"] == "STOP":
            break

    final = chat(P.GENERATOR.format(question=q, analysis=analysis, memory=json.dumps(memory, ensure_ascii=False)))
    return {"question": question, "planner_model": planner_model, "analysis": analysis, "steps": steps,
            "final_output": final, "answer": extract_answer(final), "seconds": round(time.time() - t0, 1),
            "hit_max_steps": len(steps) == max_steps and steps[-1]["conclusion"] != "STOP"}


def solve_direct(question):
    """Experiment A: plain Qwen, no tools / planning / verification."""
    t0 = time.time()
    out = chat(P.DIRECT.format(question=question + P.ANSWER_FORMAT))
    return {"question": question, "final_output": out, "answer": extract_answer(out),
            "seconds": round(time.time() - t0, 1)}
