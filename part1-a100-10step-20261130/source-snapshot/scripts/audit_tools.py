"""Audit recorded Planner tool steps, without invoking a model or tool.

From repository root: python scripts/audit_tools.py results/part1/agentflow/traj
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval import tool_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory_dir", type=Path)
    args = parser.parse_args()
    files = sorted(args.trajectory_dir.glob("*.json"))
    if not files:
        parser.error(f"No trajectory JSON files found in {args.trajectory_dir}")
    trajectories = [json.loads(path.read_text()) for path in files]
    print(json.dumps({"trajectory_files": len(files), "tool_steps": tool_statistics(trajectories)}, indent=2))


if __name__ == "__main__":
    main()
