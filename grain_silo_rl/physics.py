"""Layered grain-silo physics (synthetic, hourly time step).

The silo is a vertical stack of grain layers (index 0 = bottom, where the
aeration fan pushes air in).  Each hour:

* fan airflow drives each layer toward ambient temperature and toward the
  equilibrium moisture content of the incoming air, with lower layers
  responding first (an aeration front);
* heat diffuses between neighbouring layers;
* respiration / microbial activity self-heats warm, wet grain;
* solar gain warms the top layer by day;
* mould and insect pressure accumulate as functions of temperature and
  moisture, converting a small fraction of grain to spoiled each hour.

All parameters are plausible-order illustrative values for a wheat-like
grain, not calibrated measurements of any real silo.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .weather import equilibrium_moisture_pct

# Fan actions: 0 = off, 1 = low speed, 2 = high speed.
FAN_POWER_KW = np.array([0.0, 2.2, 5.5])
# Fraction of the gap to ambient closed per hour, per action, before the
# layer-position attenuation is applied.
AIR_EXCHANGE = np.array([0.004, 0.055, 0.13])
N_ACTIONS = 3


@dataclass(frozen=True)
class SiloConfig:
    n_layers: int = 6
    grain_value_usd: float = 60_000.0      # value of stored grain
    electricity_usd_per_kwh: float = 0.14
    diffusion: float = 0.02                # inter-layer heat diffusion /h
    solar_gain_c: float = 0.05             # top-layer daytime heating /h


@dataclass
class SiloState:
    temp_c: np.ndarray                     # per layer
    moisture_pct: np.ndarray               # per layer, % wet basis
    spoilage_frac: float = 0.0             # fraction of grain spoiled
    mould_index: float = 0.0               # cumulative mould pressure
    insect_index: float = 0.0              # cumulative insect pressure
    energy_kwh: float = 0.0
    fan_hours: float = 0.0
    hour: int = 0

    def copy(self) -> "SiloState":
        return SiloState(
            temp_c=self.temp_c.copy(),
            moisture_pct=self.moisture_pct.copy(),
            spoilage_frac=self.spoilage_frac,
            mould_index=self.mould_index,
            insect_index=self.insect_index,
            energy_kwh=self.energy_kwh,
            fan_hours=self.fan_hours,
            hour=self.hour,
        )

    @property
    def mean_temp_c(self) -> float:
        return float(np.mean(self.temp_c))

    @property
    def max_temp_c(self) -> float:
        return float(np.max(self.temp_c))

    @property
    def mean_moisture_pct(self) -> float:
        return float(np.mean(self.moisture_pct))

    @property
    def max_moisture_pct(self) -> float:
        return float(np.max(self.moisture_pct))


def initial_state(rng: np.random.Generator, config: SiloConfig,
                  hot: bool = False) -> SiloState:
    """Freshly harvested grain: warm, slightly wet, top layers warmest."""
    base_t = rng.uniform(29.0, 34.0) if hot else rng.uniform(26.0, 32.0)
    base_m = rng.uniform(14.2, 16.2)
    gradient = np.linspace(-1.5, 2.0, config.n_layers)
    temp = base_t + gradient + rng.normal(0.0, 0.5, config.n_layers)
    moist = base_m + np.linspace(-0.4, 0.5, config.n_layers) \
        + rng.normal(0.0, 0.15, config.n_layers)
    return SiloState(temp_c=temp, moisture_pct=np.clip(moist, 11.0, 19.0))


def mould_pressure(temp_c: np.ndarray, moisture_pct: np.ndarray) -> float:
    """Per-hour mould pressure: needs both warmth and moisture."""
    warmth = np.clip((temp_c - 12.0) / 18.0, 0.0, 1.2)
    wetness = np.clip((moisture_pct - 13.5) / 3.0, 0.0, 1.5)
    return float(np.mean(warmth * wetness ** 1.5))


def insect_pressure(temp_c: np.ndarray, moisture_pct: np.ndarray) -> float:
    """Per-hour insect pressure: mainly temperature driven above ~18 C."""
    warmth = np.clip((temp_c - 18.0) / 12.0, 0.0, 1.2)
    wetness = np.clip((moisture_pct - 11.0) / 5.0, 0.3, 1.2)
    return float(np.mean(warmth ** 1.5 * wetness))


def step(state: SiloState, action: int, ambient_temp_c: float,
         ambient_rh_pct: float, config: SiloConfig) -> dict:
    """Advance one hour in place; return per-step diagnostics/costs."""
    if action not in (0, 1, 2):
        raise ValueError(f"invalid action {action}")
    n = config.n_layers
    # Aeration front: bottom layers see fresh air first.
    attenuation = np.linspace(1.0, 0.45, n)
    exchange = AIR_EXCHANGE[action] * attenuation
    emc = equilibrium_moisture_pct(ambient_temp_c, ambient_rh_pct)

    # Air exchange toward ambient conditions.  Moisture moves slower than heat.
    state.temp_c += exchange * (ambient_temp_c - state.temp_c)
    state.moisture_pct += 0.55 * exchange * (emc - state.moisture_pct)

    # Inter-layer heat diffusion.
    lap = np.zeros(n)
    lap[1:-1] = state.temp_c[:-2] - 2.0 * state.temp_c[1:-1] + state.temp_c[2:]
    lap[0] = state.temp_c[1] - state.temp_c[0]
    lap[-1] = state.temp_c[-2] - state.temp_c[-1]
    state.temp_c += config.diffusion * lap

    # Respiration self-heating: exponential-ish in temperature, gated by moisture.
    heat = np.clip(0.010 * np.exp((state.temp_c - 28.0) / 9.0) \
        * np.clip((state.moisture_pct - 12.5) / 3.0, 0.0, 1.6), 0.0, 0.06)
    state.temp_c += heat
    # Respiration also liberates a trace of moisture.
    state.moisture_pct += 0.06 * heat

    # Solar gain on the roof/top layer during daylight.
    hour_of_day = state.hour % 24
    if 9 <= hour_of_day <= 17:
        state.temp_c[-1] += config.solar_gain_c

    state.temp_c = np.clip(state.temp_c, -5.0, 55.0)
    state.moisture_pct = np.clip(state.moisture_pct, 8.0, 24.0)

    mp = mould_pressure(state.temp_c, state.moisture_pct)
    ip = insect_pressure(state.temp_c, state.moisture_pct)
    state.mould_index += mp
    state.insect_index += ip
    # Spoilage converts slowly; mould dominates, insects add damage.
    delta_spoilage = (1.6e-5 * mp + 6e-6 * ip) * (1.0 - state.spoilage_frac)
    state.spoilage_frac = min(1.0, state.spoilage_frac + delta_spoilage)

    energy = float(FAN_POWER_KW[action])  # kW x 1 h
    state.energy_kwh += energy
    if action > 0:
        state.fan_hours += 1.0
    state.hour += 1
    return {
        "energy_kwh": energy,
        "energy_cost_usd": energy * config.electricity_usd_per_kwh,
        "delta_spoilage_frac": float(delta_spoilage),
        "spoilage_cost_usd": float(delta_spoilage * config.grain_value_usd),
        "mould_pressure": mp,
        "insect_pressure": ip,
        "emc_pct": emc,
    }
