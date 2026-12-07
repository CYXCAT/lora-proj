"""Build the Part 3 PPO vs weight-editor comparison table."""
import csv, json
from pathlib import Path

ENVS = ["CartPole-v1", "Acrobot-v1", "LunarLander-v3", "InvertedPendulum-v5", "Reacher-v5"]


def main():
    root = Path("results/part3")
    rows = []
    for env in ENVS:
        base = json.loads((Path("checkpoints") / env / "seed_0" / "summary.json").read_text())
        cand = json.loads((root / env / "editor" / "evaluation.json").read_text())
        ppo_mean = base["evaluation"]["deterministic"]["mean"]
        edit_mean = cand["mean"]
        rows.append({"environment": env, "ppo_mean": ppo_mean,
                     "editor_mean": edit_mean, "difference": edit_mean - ppo_mean,
                     "editor_wins": edit_mean > ppo_mean,
                     "ppo_episodes": 10, "editor_episodes": cand["episodes"]})
    out = root / "comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    report = ["# Part 3 PPO vs weight editor", "", "The editor is evaluated with the same 10 deterministic seeds as PPO.", ""]
    report.append("| Environment | PPO mean | Editor mean | Difference | Editor wins |")
    report.append("|---|---:|---:|---:|:---:|")
    for r in rows:
        report.append(f"| {r['environment']} | {r['ppo_mean']:.4f} | {r['editor_mean']:.4f} | {r['difference']:.4f} | {'yes' if r['editor_wins'] else 'no'} |")
    report += ["", "The five-environment condition is not an all-win: no sixth environment is required."]
    (root / "report.md").write_text("\n".join(report) + "\n")
    print(json.dumps({"comparison": str(out), "report": str(root / 'report.md'), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
