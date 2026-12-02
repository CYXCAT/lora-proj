"""CPU-only checks, no GPU / server needed:  python -m pytest tests/test_offline.py -q"""
import torch

import agentflow.agent as agent
from agentflow.grpo import group_advantages, turn_loss
from agentflow.judge import judge_llm, judge_numeric, normalize


def test_numeric_judge():
    assert judge_numeric("", "46.17", "so the speed is $46.17 km/h") == (True, "numeric_match")
    assert judge_numeric("", "1200", "The answer is 1,200") == (True, "numeric_match")
    assert judge_numeric("", "46.17", "46.2")[0] is False
    assert judge_numeric("", "3", "") == (False, "empty")
    assert judge_numeric("", "3", "no idea") == (False, "unparseable")


def test_llm_judge_short_circuits():
    # exact match / empty never call the LLM
    assert judge_llm("q", ["James Madison"], "james madison.") == (True, "exact_match")
    assert judge_llm("q", ["James Madison"], "  ") == (False, "empty")


def test_normalize_keeps_numbers():
    assert normalize("1.2") != normalize("12") and normalize("-1") != normalize("1")
    assert normalize("$1,200.") == normalize("1200") and normalize("U.S.") == normalize("us")


def test_parsers():
    plan = "**Justification:** need facts\n**Context:** none\n**Sub-Goal:** find founding year of Citibank\n**Tool Name:** wikipedia search tool"
    assert agent.parse_next_step(plan) == ("none", "find founding year of Citibank", "Wikipedia_Search_Tool")
    assert agent.parse_next_step("I think the answer is 4") == (None, None, None)
    assert agent.parse_next_step(plan.replace("wikipedia search tool", "Calculator")) [2] is None
    cmd = 'Generated Command:\n```python\nexecution = tool.execute(query="Citibank founded")\n```'
    assert agent.parse_command(cmd) == ["Citibank founded"]
    assert agent.parse_command('```python\nexecution = tool.execute(query=["a", "b"])\n```') == ["a", "b"]
    assert agent.parse_conclusion("... Conclusion: **STOP**") == "STOP"
    assert agent.parse_conclusion("more needed. Conclusion: CONTINUE") == "CONTINUE"
    assert agent.extract_answer("blah <answer>1812</answer>") == "1812"
    assert agent.extract_answer("1. **Process Summary:** ...\n2. **Answer:** James Madison.") == "James Madison."


def test_group_advantages():
    a = group_advantages([1, 0, 0, 1])
    assert abs(sum(a)) < 1e-6 and a[0] > 0 > a[1]
    assert group_advantages([1, 1, 1, 1]) == [0.0] * 4  # zero-variance group -> no signal
    assert group_advantages([0, 0]) == [0.0, 0.0]


def test_turn_loss_on_policy():
    logp = torch.log(torch.tensor([0.5, 0.25], requires_grad=True))
    loss, st = turn_loss(logp, logp.detach(), logp.detach(), adv=2.0)
    assert abs(loss.item() + 2.0) < 1e-6 and st["kl"] == 0 and st["clip_frac"] == 0  # ratio=1 -> -A
    logp2 = torch.zeros(3, requires_grad=True)
    turn_loss(logp2, logp2.detach(), logp2.detach(), adv=1.0)[0].backward()
    assert (logp2.grad < 0).all()  # descending the loss raises log-prob of positive-advantage tokens
    # clipping: ratio far above 1+eps with positive advantage gives zero gradient
    logp3 = torch.tensor([1.0], requires_grad=True)
    turn_loss(logp3, torch.tensor([0.0]), torch.tensor([1.0]), adv=1.0, kl_coef=0.0)[0].backward()
    assert logp3.grad.item() == 0


def test_agent_loop_with_errors(monkeypatch):
    """Planner emits garbage, then a tool that raises, then a good search; Verifier stops on step 3."""
    plans = iter(["no format here",
                  "Context: x\nSub-Goal: compute\nTool Name: Python_Coder_Tool",
                  "Context: x\nSub-Goal: look up\nTool Name: Wikipedia_Search_Tool"])
    verdicts = iter(["Conclusion: CONTINUE", "Conclusion: CONTINUE", "Conclusion: STOP"])

    def fake_chat(prompt, model=None, **kw):
        assert model is None
        if "Generate a precise command" in prompt:
            return '```python\nexecution = tool.execute(query="Citibank")\n```'
        if "Evaluate if the current memory" in prompt:
            return next(verdicts)
        if "concise final answer" in prompt:
            return "**Answer:** <answer>James Madison</answer>"
        return "analysis"

    def boom(q):
        raise TimeoutError("tool timed out")

    def fake_chat_tokens(prompt, model=None, **kw):
        assert "optimal next step" in prompt and model == "my-lora"  # only the Planner uses the trainable model
        return next(plans), [1, 2, 3], "stop"

    monkeypatch.setattr(agent, "chat", fake_chat)
    monkeypatch.setattr(agent, "chat_tokens", fake_chat_tokens)
    monkeypatch.setitem(agent.TOOLS, "Python_Coder_Tool", (boom, {}))
    monkeypatch.setitem(agent.TOOLS, "Wikipedia_Search_Tool", (lambda q: f"page about {q}", {}))
    t = agent.solve("Who was president when Citibank was founded?", planner_model="my-lora", max_steps=5)
    assert [s["error"] is not None for s in t["steps"]] == [True, True, False]
    assert t["steps"][0]["error"] == "planner_format_or_unknown_tool"
    assert "tool timed out" in t["steps"][1]["error"]
    assert t["steps"][2]["result"] == "page about Citibank"
    assert t["answer"] == "James Madison" and not t["hit_max_steps"]
    assert t["steps"][0]["planner_token_ids"] == [1, 2, 3] and t["steps"][0]["planner_finish"] == "stop"
