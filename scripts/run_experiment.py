"""Full experiment: train SARSA(lambda), held-out evaluation, plots, JSON.

Run from the repository root:  python scripts/run_experiment.py
All data are synthetic simulation output (see README disclaimer).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grain_silo_rl.agent import train_agent          # noqa: E402
from grain_silo_rl.baselines import BASELINES, rl_policy  # noqa: E402
from grain_silo_rl.evaluate import evaluate_policies, run_episode  # noqa: E402
from grain_silo_rl.plots import (plot_energy_vs_spoilage,  # noqa: E402
                                 plot_learning_curve, plot_trajectories)
from grain_silo_rl.weather import EVAL_SEASONS, TRAIN_SEASONS  # noqa: E402


def main() -> int:
    started = time.time()
    agent, history = train_agent(episodes=1200, episode_days=14, seed=7)
    policies = {"rl_sarsa_lambda": rl_policy(agent), **BASELINES}
    summary = evaluate_policies(policies, n_silos_per_season=6, episode_days=30)

    # One representative held-out hot-humid silo for trajectory plots.
    traj_policies = {k: policies[k] for k in
                     ("rl_sarsa_lambda", "threshold_rule", "always_on_high",
                      "always_off")}
    trajectories = {
        name: run_episode(policy, seed=900_000, season="hot_humid",
                          episode_days=30, record_trajectory=True)["trajectory"]
        for name, policy in traj_policies.items()
    }
    images = ROOT / "docs" / "images"
    images.mkdir(parents=True, exist_ok=True)
    plot_trajectories(trajectories, images / "trajectories.png")
    plot_energy_vs_spoilage(summary, images / "energy_vs_spoilage.png")
    plot_learning_curve(history, images / "learning_curve.png")

    first25 = sum(h["return"] for h in history[:25]) / 25
    last25 = sum(h["return"] for h in history[-25:]) / 25
    results = {
        "disclaimer": "Synthetic simulation only; not measured silo data.",
        "training": {
            "algorithm": "tabular SARSA(lambda), accumulating traces",
            "episodes": len(history), "episode_days": 14,
            "train_seasons": list(TRAIN_SEASONS),
            "mean_return_first_25_episodes": first25,
            "mean_return_last_25_episodes": last25,
            "alpha": agent.alpha, "gamma": agent.gamma, "lambda": agent.lam,
        },
        "evaluation": {
            "episode_days": 30, "silos_per_season": 6,
            "eval_seasons": list(EVAL_SEASONS),
            "unseen_seasons": ["monsoon", "cool_humid"],
            "controllers": summary,
        },
        "runtime_seconds": time.time() - started,
    }
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, agg in summary.items():
        print(f"{name:22s} cash=${agg['total_cash_cost_usd']:8.2f} "
              f"energy={agg['energy_kwh']:8.1f} kWh "
              f"spoilage={agg['spoilage_pct']:.3f}% "
              f"finalT={agg['final_mean_temp_c']:.1f} C "
              f"finalM={agg['final_mean_moisture_pct']:.2f}% "
              f"return={agg['return']:.1f}")
    print(f"train return first25={first25:.1f} last25={last25:.1f}")
    print(f"wrote results.json and 3 plots in {results['runtime_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
