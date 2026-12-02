"""Run one experiment group on a fixed question list and score it.

  python eval.py --data data/bamboogle_test.jsonl --mode direct    --out results/part1/direct
  python eval.py --data data/bamboogle_test.jsonl --mode agentflow --planner base  --out results/part1/agentflow
  python eval.py --data data/bamboogle_test.jsonl --mode agentflow --planner part1 --out results/part1/flow_grpo

Writes <out>/preds.jsonl (one row per question, failures included), <out>/traj/<id>.json and
<out>/summary.json. Accuracy = correct / ALL questions; crashed runs count as wrong.
"""
import argparse
import json
import os
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentflow.agent import solve, solve_direct
from agentflow.judge import judge
from agentflow.tools import TOOLS, require_wikipedia_config


def tool_statistics(trajectories):
    """Count recorded tool *steps*, not HTTP requests or individual queries.

    A Planner step can issue up to three queries, so a step is the only unit that
    can be reliably audited in both historical and current trajectory files.
    Empty search results are separate from both usable results and errors.
    """
    counts = defaultdict(Counter)
    searches = {"Wikipedia_Search_Tool", "Google_Search_Tool"}
    no_results = {"", "no wikipedia pages found.", "no results.", "no result."}
    for traj in trajectories:
        for step in traj.get("steps", []):
            name = step.get("tool")
            if not name:  # malformed Planner output did not invoke a tool
                continue
            stats = counts[name]
            stats["steps"] += 1
            result = step.get("result")
            if step.get("error"):
                stats["errors"] += 1
            elif result is None:
                stats["unknown"] += 1
            elif name in searches and (not result.strip() or all(
                    part.strip().lower() in no_results for part in result.split("\n\n"))):
                stats["empty"] += 1
            else:
                stats["success"] += 1
    return {name: {key: vals[key] for key in ("steps", "success", "empty", "errors", "unknown")}
            for name, vals in sorted(counts.items())}


def merge_tool_statistics(rows):
    counts = defaultdict(Counter)
    for row in rows:
        for name, stats in row.get("tool_steps", {}).items():
            counts[name].update(stats)
    return {name: dict(vals) for name, vals in sorted(counts.items())}


def run_one(item, args):
    row = {"id": item["id"], "question": item["question"], "reference_answer": item["reference_answer"]}
    traj = {"steps": []}
    try:
        if args.mode == "direct":
            traj = solve_direct(item["question"])
        else:
            traj = solve(item["question"], planner_model=args.planner, max_steps=args.max_steps)
        correct, reason = judge(args.judge, item["question"], item["reference_answer"], traj["answer"])
        row.update(prediction=traj["answer"], correct=correct, reason=reason, seconds=traj["seconds"],
                   n_steps=len(traj.get("steps", [])), hit_max_steps=traj.get("hit_max_steps", False),
                   errors=[s["error"] for s in traj.get("steps", []) if s["error"]])
    except Exception as e:
        traj["error"] = traceback.format_exc()
        row.update(prediction="", correct=False, reason=f"run_error: {e!r}")
    row["tool_steps"] = tool_statistics([traj])
    path = Path(args.out) / "traj" / f"{item['id']}.json"
    path.write_text(json.dumps({**traj, **row}, indent=2, ensure_ascii=False))
    row["trajectory"] = str(path)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["direct", "agentflow"], required=True)
    ap.add_argument("--planner", default="base", help="vLLM model name for the Planner: base or a LoRA name")
    ap.add_argument("--judge", choices=["llm", "numeric"], default="llm")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (smoke tests)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "agentflow" and "Wikipedia_Search_Tool" in TOOLS:
        require_wikipedia_config()

    items = [json.loads(l) for l in open(args.data)][: args.limit]
    (Path(args.out) / "traj").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(lambda it: run_one(it, args), items))

    with open(Path(args.out) / "preds.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_ok = sum(r["correct"] for r in rows)
    summary = {
        "correct": n_ok, "total": len(rows), "accuracy": round(100 * n_ok / len(rows), 2),
        "run_errors": sum(r["reason"].startswith("run_error") for r in rows),
        "empty_answers": sum(r["reason"] == "empty" for r in rows),
        "hit_max_steps": sum(r.get("hit_max_steps", False) for r in rows),
        "tool_steps": merge_tool_statistics(rows),
        "config": {**vars(args), "llm_base_url": os.getenv("LLM_BASE_URL"), "base_model": os.getenv("BASE_MODEL"),
                   "judge_model": os.getenv("JUDGE_MODEL", "base"), "tools": list(TOOLS)},
    }
    (Path(args.out) / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
