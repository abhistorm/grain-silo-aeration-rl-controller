"""Held-out evaluation: every controller on identical silos and weather."""
from __future__ import annotations

import numpy as np

from .env import GrainSiloEnv
from .weather import EVAL_SEASONS


def run_episode(policy, seed: int, season: str, episode_days: int = 30,
                record_trajectory: bool = False) -> dict:
    env = GrainSiloEnv(episode_hours=24 * episode_days)
    state = env.reset(seed=seed, season_name=season)
    total_reward = 0.0
    hours_hot = 0
    traj = {"hour": [], "mean_temp_c": [], "max_temp_c": [],
            "mean_moisture_pct": [], "ambient_temp_c": [], "action": []}
    while not env.done:
        action = policy(env)
        amb_t, _ = env.ambient_now()
        state, reward, _, _ = env.step(action)
        total_reward += reward
        if state.mean_temp_c > 28.0:
            hours_hot += 1
        if record_trajectory:
            traj["hour"].append(state.hour)
            traj["mean_temp_c"].append(state.mean_temp_c)
            traj["max_temp_c"].append(state.max_temp_c)
            traj["mean_moisture_pct"].append(state.mean_moisture_pct)
            traj["ambient_temp_c"].append(amb_t)
            traj["action"].append(action)
    cfg = env.config
    energy_cost = state.energy_kwh * cfg.electricity_usd_per_kwh
    spoilage_cost = state.spoilage_frac * cfg.grain_value_usd
    result = {
        "seed": seed, "season": season,
        "return": total_reward,
        "energy_kwh": state.energy_kwh,
        "energy_cost_usd": energy_cost,
        "spoilage_pct": 100.0 * state.spoilage_frac,
        "spoilage_cost_usd": spoilage_cost,
        "total_cash_cost_usd": energy_cost + spoilage_cost,
        "final_mean_temp_c": state.mean_temp_c,
        "final_max_temp_c": state.max_temp_c,
        "final_mean_moisture_pct": state.mean_moisture_pct,
        "final_max_moisture_pct": state.max_moisture_pct,
        "mould_index": state.mould_index,
        "insect_index": state.insect_index,
        "fan_hours": state.fan_hours,
        "hours_mean_temp_above_28c": hours_hot,
    }
    if record_trajectory:
        result["trajectory"] = traj
    return result


def evaluate_policies(policies: dict, n_silos_per_season: int = 6,
                      episode_days: int = 30, base_seed: int = 900_000) -> dict:
    """Evaluate on held-out seeds; monsoon/cool_humid seasons are unseen."""
    scenarios = []
    for si, season in enumerate(EVAL_SEASONS):
        for k in range(n_silos_per_season):
            scenarios.append((base_seed + si * 10_000 + k * 101, season))
    summary: dict[str, dict] = {}
    for name, policy in policies.items():
        runs = [run_episode(policy, seed, season, episode_days)
                for seed, season in scenarios]
        agg = {"n_episodes": len(runs)}
        for key in runs[0]:
            if key in ("seed", "season"):
                continue
            values = np.array([r[key] for r in runs], dtype=float)
            agg[key] = float(np.mean(values))
            agg[key + "_std"] = float(np.std(values))
        # Per-season cash cost, for the honest breakdown table.
        agg["cash_cost_by_season"] = {
            season: float(np.mean([r["total_cash_cost_usd"] for r in runs
                                   if r["season"] == season]))
            for season in EVAL_SEASONS
        }
        summary[name] = agg
    return summary
