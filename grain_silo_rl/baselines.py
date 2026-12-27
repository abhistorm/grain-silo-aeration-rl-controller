"""Non-RL aeration controllers used as honest baselines.

Each policy is a callable ``(env) -> action`` so evaluation can run every
controller on identical held-out silos/weather.
"""
from __future__ import annotations

from .env import GrainSiloEnv, discretize


def always_off(env: GrainSiloEnv) -> int:
    return 0


def always_on_low(env: GrainSiloEnv) -> int:
    return 1


def always_on_high(env: GrainSiloEnv) -> int:
    return 2


def fixed_timer(env: GrainSiloEnv) -> int:
    """Classic night-aeration timer: low speed 22:00-06:00, off otherwise."""
    hour = env.state.hour % 24
    return 1 if (hour >= 22 or hour < 6) else 0


def threshold_rule(env: GrainSiloEnv) -> int:
    """Hand-tuned rule: aerate only when ambient air actually helps.

    High speed when grain is hot and ambient is clearly cooler and not
    saturated; low speed when grain is wet and ambient air is dry enough
    to pull moisture out (low equilibrium moisture).
    """
    s = env.state
    amb_t, amb_rh = env.ambient_now()
    if s.mean_temp_c > 24.0 and amb_t < s.mean_temp_c - 2.0 and amb_rh < 78.0:
        return 2
    if s.max_moisture_pct > 14.5 and amb_rh < 68.0 and amb_t < s.mean_temp_c + 1.0:
        return 1
    if s.max_temp_c > 31.0 and amb_t < s.max_temp_c - 3.0 and amb_rh < 85.0:
        return 2
    return 0


def greedy_oracle(env: GrainSiloEnv, horizon_hours: int = 48,
                  hold_hours: int = 6) -> int:
    """Foresight oracle: an unfair upper-bound reference, not a fair rival.

    For each candidate action it simulates holding that action for
    ``hold_hours`` then switching off, over a ``horizon_hours`` window under
    the *true future weather* (which no real
    controller knows) using a scalar mean-layer approximation of the
    physics, and picks the action with the lowest simulated cost.  The RL
    agent and the other baselines only ever see current conditions.
    """
    import math

    from .env import MOIST_EXCESS_WEIGHT, TEMP_EXCESS_WEIGHT
    from .physics import AIR_EXCHANGE, FAN_POWER_KW
    from .weather import equilibrium_moisture_pct

    cfg = env.config
    start = env.state.hour
    best_action, best_cost = 0, float("inf")
    for action in (0, 1, 2):
        temp = env.state.mean_temp_c
        moist = env.state.mean_moisture_pct
        exchange_on = float(AIR_EXCHANGE[action]) * 0.72  # mean attenuation
        exchange_off = float(AIR_EXCHANGE[0]) * 0.72
        cost = 0.0
        for h in range(horizon_hours):
            idx = min(start + h, env.episode_hours - 1)
            amb_t = float(env.weather_t[idx])
            amb_rh = float(env.weather_rh[idx])
            emc = equilibrium_moisture_pct(amb_t, amb_rh)
            exchange = exchange_on if h < hold_hours else exchange_off
            temp += exchange * (amb_t - temp)
            moist += 0.55 * exchange * (emc - moist)
            heat = min(0.010 * math.exp((temp - 28.0) / 9.0)
                       * min(max((moist - 12.5) / 3.0, 0.0), 1.6), 0.06)
            temp += heat
            moist += 0.06 * heat
            warmth = min(max((temp - 12.0) / 18.0, 0.0), 1.2)
            wetness = min(max((moist - 13.5) / 3.0, 0.0), 1.5)
            mould = warmth * wetness ** 1.5
            insect_warmth = min(max((temp - 18.0) / 12.0, 0.0), 1.2)
            insect = insect_warmth ** 1.5 * min(max((moist - 11.0) / 5.0, 0.3), 1.2)
            spoilage_cost = (1.6e-5 * mould + 6e-6 * insect) * cfg.grain_value_usd
            discount = 0.995 ** h
            cost += discount * (
                (float(FAN_POWER_KW[action]) if h < hold_hours else 0.0)
                * cfg.electricity_usd_per_kwh
                + spoilage_cost
                + TEMP_EXCESS_WEIGHT * max(0.0, temp - 24.0)
                + MOIST_EXCESS_WEIGHT * max(0.0, moist - 14.5)
            )
        if cost < best_cost:
            best_action, best_cost = action, cost
    return best_action


def rl_policy(agent):
    def policy(env: GrainSiloEnv) -> int:
        return agent.greedy_action(discretize(env.state, *env.ambient_now()))
    return policy


BASELINES = {
    "always_off": always_off,
    "always_on_low": always_on_low,
    "always_on_high": always_on_high,
    "fixed_timer_night": fixed_timer,
    "threshold_rule": threshold_rule,
    "greedy_oracle_foresight": greedy_oracle,
}
