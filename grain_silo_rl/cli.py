"""Command-line interface: train, evaluate, or simulate one silo."""
from __future__ import annotations

import argparse
import json

from .agent import train_agent
from .baselines import BASELINES, rl_policy
from .evaluate import evaluate_policies, run_episode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grain-silo-rl",
                                     description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train SARSA(lambda) and report")
    p_train.add_argument("--episodes", type=int, default=1200)

    p_eval = sub.add_parser("evaluate", help="train then held-out evaluation")
    p_eval.add_argument("--episodes", type=int, default=1200)
    p_eval.add_argument("--silos-per-season", type=int, default=6)

    p_sim = sub.add_parser("simulate", help="one baseline silo, JSON out")
    p_sim.add_argument("--policy", choices=sorted(BASELINES), default="threshold_rule")
    p_sim.add_argument("--season", default="hot_humid")
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--days", type=int, default=30)

    args = parser.parse_args(argv)
    if args.command == "train":
        _, history = train_agent(episodes=args.episodes)
        first = sum(h["return"] for h in history[:25]) / 25
        last = sum(h["return"] for h in history[-25:]) / 25
        print(json.dumps({"episodes": args.episodes,
                          "mean_return_first_25": first,
                          "mean_return_last_25": last}, indent=2))
    elif args.command == "evaluate":
        agent, _ = train_agent(episodes=args.episodes)
        policies = {"rl_sarsa_lambda": rl_policy(agent), **BASELINES}
        summary = evaluate_policies(policies,
                                    n_silos_per_season=args.silos_per_season)
        print(json.dumps({k: {m: v[m] for m in
                              ("total_cash_cost_usd", "energy_kwh",
                               "spoilage_pct", "final_mean_temp_c")}
                          for k, v in summary.items()}, indent=2))
    else:
        result = run_episode(BASELINES[args.policy], seed=args.seed,
                             season=args.season, episode_days=args.days)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
