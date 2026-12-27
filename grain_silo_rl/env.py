"""Gym-style environment wrapper and state discretisation for tabular RL."""
from __future__ import annotations

import numpy as np

from .physics import SiloConfig, SiloState, initial_state, step
from .weather import SEASONS, equilibrium_moisture_pct, generate_weather

# Reward weights (per hour).  Costs are in USD; the extra shaping terms keep
# the agent from ignoring a hot/wet silo whose spoilage has not yet accrued.
TEMP_EXCESS_WEIGHT = 0.04     # USD-equivalent per degree-hour above 24 C (mean)
MOIST_EXCESS_WEIGHT = 0.10    # per %-point-hour above 14.5% (max layer)
HOTSPOT_WEIGHT = 0.03         # per degree-hour of hottest layer above 30 C


class GrainSiloEnv:
    """One episode = one silo over ``episode_hours`` of synthetic weather."""

    def __init__(self, config: SiloConfig | None = None, episode_hours: int = 24 * 30):
        self.config = config or SiloConfig()
        self.episode_hours = episode_hours
        self.state: SiloState | None = None
        self.weather_t: np.ndarray | None = None
        self.weather_rh: np.ndarray | None = None
        self.season_name: str | None = None

    def reset(self, seed: int, season_name: str) -> SiloState:
        rng = np.random.default_rng(seed)
        self.weather_t, self.weather_rh = generate_weather(
            SEASONS[season_name], self.episode_hours, rng)
        self.state = initial_state(rng, self.config)
        self.season_name = season_name
        return self.state

    def ambient_now(self) -> tuple[float, float]:
        h = min(self.state.hour, self.episode_hours - 1)
        return float(self.weather_t[h]), float(self.weather_rh[h])

    @property
    def done(self) -> bool:
        return self.state is None or self.state.hour >= self.episode_hours

    def step(self, action: int):
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        amb_t, amb_rh = self.ambient_now()
        info = step(self.state, action, amb_t, amb_rh, self.config)
        reward = reward_from(self.state, info)
        info = {**info, "ambient_temp_c": amb_t, "ambient_rh_pct": amb_rh,
                "reward": reward}
        return self.state, reward, self.done, info


def reward_from(state: SiloState, info: dict) -> float:
    """Negative total cost: energy + spoilage + hot/wet shaping penalties."""
    penalty = (
        info["energy_cost_usd"]
        + info["spoilage_cost_usd"]
        + TEMP_EXCESS_WEIGHT * max(0.0, state.mean_temp_c - 24.0)
        + MOIST_EXCESS_WEIGHT * max(0.0, state.max_moisture_pct - 14.5)
        + HOTSPOT_WEIGHT * max(0.0, state.max_temp_c - 30.0)
    )
    return -float(penalty)


# --- Discretisation for the tabular agent ---------------------------------
TEMP_EDGES = (16.0, 20.0, 24.0, 28.0)        # mean grain temp -> 5 bins
MOIST_EDGES = (13.0, 14.0, 15.0)             # max layer moisture -> 4 bins
DELTA_TEMP_EDGES = (-8.0, -3.0, 0.0)         # ambient minus grain temp -> 4 bins
DELTA_EMC_EDGES = (-3.0, -1.0, 0.5)          # air EMC minus grain moisture -> 4 bins
N_STATES = 5 * 4 * 4 * 4 * 4  # x 4 time-of-day blocks


def discretize(state: SiloState, ambient_temp_c: float, ambient_rh_pct: float) -> int:
    t = int(np.searchsorted(TEMP_EDGES, state.mean_temp_c))
    m = int(np.searchsorted(MOIST_EDGES, state.max_moisture_pct))
    # Relative features generalise across seasons: is the incoming air
    # cooler than the grain, and would it dry or wet the grain?
    at = int(np.searchsorted(DELTA_TEMP_EDGES, ambient_temp_c - state.mean_temp_c))
    emc = equilibrium_moisture_pct(ambient_temp_c, ambient_rh_pct)
    ar = int(np.searchsorted(DELTA_EMC_EDGES, emc - state.mean_moisture_pct))
    # Time of day matters: cooler night air is coming, so waiting can beat
    # running the fan in mediocre afternoon air.
    tod = (state.hour % 24) // 6
    return (((t * 4 + m) * 4 + at) * 4 + ar) * 4 + tod
