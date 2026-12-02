import json
from argparse import Namespace

import eval as evaluation


def test_tool_statistics_distinguishes_failure_empty_and_missing():
    trajectories = [{"steps": [
        {"tool": "Wikipedia_Search_Tool", "result": "## A\nRelevant article text.", "error": None},
        {"tool": "Wikipedia_Search_Tool", "result": "No Wikipedia pages found.", "error": None},
        {"tool": "Wikipedia_Search_Tool", "result": "", "error": None},
        {"tool": "Wikipedia_Search_Tool", "result": "Error: 403", "error": "tool_error: HTTP 403"},
        {"tool": "Wikipedia_Search_Tool", "error": None},
        {"tool": "Google_Search_Tool", "result": "No results.", "error": None},
        {"tool": "Python_Coder_Tool", "result": "2", "error": None},
        {"tool": None, "error": "planner_format_or_unknown_tool"},
    ]}]
    stats = evaluation.tool_statistics(trajectories)
    assert stats["Wikipedia_Search_Tool"] == {"steps": 5, "success": 1, "empty": 2, "errors": 1, "unknown": 1}
    assert stats["Google_Search_Tool"]["empty"] == 1
    assert stats["Python_Coder_Tool"]["success"] == 1
    assert len(stats) == 3
    assert evaluation.merge_tool_statistics([{"tool_steps": stats}, {"tool_steps": stats}])["Wikipedia_Search_Tool"]["steps"] == 10


def test_run_one_preserves_tool_steps_when_judging_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluation, "solve", lambda *a, **kw: {
        "answer": "A", "seconds": 1, "steps": [
            {"tool": "Wikipedia_Search_Tool", "result": "text", "error": None}]})
    def bad_judge(*args):
        raise ValueError("judge offline")
    monkeypatch.setattr(evaluation, "judge", bad_judge)
    (tmp_path / "traj").mkdir()
    row = evaluation.run_one({"id": "1", "question": "q", "reference_answer": "a"}, Namespace(
        mode="agentflow", planner="base", max_steps=10, judge="llm", out=str(tmp_path)))
    assert row["tool_steps"]["Wikipedia_Search_Tool"]["success"] == 1
    assert row["reason"].startswith("run_error")
    assert json.loads((tmp_path / "traj" / "1.json").read_text())["steps"]
