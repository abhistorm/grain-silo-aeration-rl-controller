"""Synthetic ambient-weather generation for grain-silo aeration.

Weather is a labelled synthetic simulation: a diurnal cycle plus an AR(1)
synoptic anomaly for temperature and relative humidity.  It is *not* measured
meteorological data and must not be used for operational decisions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Season:
    name: str
    mean_temp_c: float
    diurnal_amp_c: float
    mean_rh_pct: float
    rh_amp_pct: float
    temp_noise_c: float = 1.6
    rh_noise_pct: float = 7.0


SEASONS: dict[str, Season] = {
    "hot_dry": Season("hot_dry", 31.0, 6.0, 42.0, 14.0),
    "hot_humid": Season("hot_humid", 30.0, 4.0, 78.0, 10.0),
    "monsoon": Season("monsoon", 27.0, 3.0, 88.0, 7.0),
    "temperate": Season("temperate", 21.0, 5.0, 62.0, 12.0),
    "cool_dry": Season("cool_dry", 13.0, 5.0, 52.0, 10.0),
    "cool_humid": Season("cool_humid", 15.0, 3.5, 82.0, 8.0),
}

TRAIN_SEASONS = ("hot_dry", "hot_humid", "temperate", "cool_dry")
# Held-out evaluation deliberately includes two seasons never trained on.
EVAL_SEASONS = ("hot_humid", "monsoon", "temperate", "cool_humid")


def generate_weather(season: Season, hours: int, rng: np.random.Generator):
    """Return (temperature_c, relative_humidity_pct) arrays of length ``hours``."""
    if hours <= 0:
        raise ValueError("hours must be positive")
    t = np.arange(hours, dtype=float)
    hour_of_day = t % 24.0
    # Peak temperature mid-afternoon, trough before dawn.
    diurnal = np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0)

    def ar1(scale: float, rho: float = 0.92) -> np.ndarray:
        noise = rng.normal(0.0, scale, size=hours)
        out = np.empty(hours)
        state = 0.0
        innov = np.sqrt(max(1.0 - rho * rho, 1e-9))
        for i in range(hours):
            state = rho * state + innov * noise[i]
            out[i] = state
        return out

    temp = season.mean_temp_c + season.diurnal_amp_c * diurnal + ar1(season.temp_noise_c)
    # Humidity broadly anti-correlates with the diurnal temperature swing.
    rh = season.mean_rh_pct - season.rh_amp_pct * diurnal + ar1(season.rh_noise_pct)
    return temp, np.clip(rh, 18.0, 99.0)


def equilibrium_moisture_pct(temp_c: float, rh_pct: float) -> float:
    """Approximate grain equilibrium moisture content (% wet basis).

    A smooth, monotone surrogate in the spirit of published EMC isotherms:
    moisture rises strongly with relative humidity and falls weakly with
    temperature.  Coefficients are illustrative, not fitted to a cultivar.
    """
    rh = float(np.clip(rh_pct, 5.0, 99.0)) / 100.0
    emc = 4.5 + 13.5 * rh ** 1.7 - 0.035 * (float(temp_c) - 20.0)
    return float(np.clip(emc, 6.0, 24.0))


def dewpoint_c(temp_c: float, rh_pct: float) -> float:
    """Magnus-formula dew point, used for a condensation-risk diagnostic."""
    rh = max(float(rh_pct), 1.0) / 100.0
    a, b = 17.625, 243.04
    gamma = np.log(rh) + a * temp_c / (b + temp_c)
    return float(b * gamma / (a - gamma))
