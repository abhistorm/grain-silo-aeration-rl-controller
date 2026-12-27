import numpy as np
import pytest

from grain_silo_rl.physics import (FAN_POWER_KW, SiloConfig, SiloState,
                                   initial_state, insect_pressure,
                                   mould_pressure, step)
from grain_silo_rl.weather import (SEASONS, dewpoint_c,
                                   equilibrium_moisture_pct, generate_weather)

CFG = SiloConfig()


def flat_state(temp=30.0, moist=15.0):
    return SiloState(temp_c=np.full(CFG.n_layers, temp),
                     moisture_pct=np.full(CFG.n_layers, moist))


def test_weather_length_and_rh_bounds():
    t, rh = generate_weather(SEASONS["monsoon"], 240, np.random.default_rng(1))
    assert len(t) == len(rh) == 240
    assert rh.min() >= 18.0 and rh.max() <= 99.0


def test_weather_rejects_nonpositive_hours():
    with pytest.raises(ValueError):
        generate_weather(SEASONS["temperate"], 0, np.random.default_rng(1))


def test_weather_deterministic_for_seed():
    a = generate_weather(SEASONS["hot_dry"], 72, np.random.default_rng(5))
    b = generate_weather(SEASONS["hot_dry"], 72, np.random.default_rng(5))
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_monsoon_more_humid_than_hot_dry():
    _, rh_m = generate_weather(SEASONS["monsoon"], 720, np.random.default_rng(2))
    _, rh_d = generate_weather(SEASONS["hot_dry"], 720, np.random.default_rng(2))
    assert rh_m.mean() > rh_d.mean() + 20


def test_emc_increases_with_humidity():
    assert equilibrium_moisture_pct(25, 90) > equilibrium_moisture_pct(25, 50)
    assert equilibrium_moisture_pct(25, 50) > equilibrium_moisture_pct(25, 25)


def test_emc_decreases_with_temperature():
    assert equilibrium_moisture_pct(10, 70) > equilibrium_moisture_pct(35, 70)


def test_emc_bounds():
    for rh in (5, 50, 99):
        assert 6.0 <= equilibrium_moisture_pct(20, rh) <= 24.0


def test_dewpoint_below_temperature_and_rises_with_rh():
    assert dewpoint_c(30, 50) < 30
    assert dewpoint_c(30, 90) > dewpoint_c(30, 40)
    assert dewpoint_c(25, 100) == pytest.approx(25, abs=0.5)


def test_initial_state_shapes_and_ranges():
    s = initial_state(np.random.default_rng(3), CFG)
    assert s.temp_c.shape == (CFG.n_layers,)
    assert 20 < s.mean_temp_c < 38
    assert 11 <= s.moisture_pct.min() and s.moisture_pct.max() <= 19
    assert s.spoilage_frac == 0.0 and s.energy_kwh == 0.0


def test_fan_power_ordering():
    assert FAN_POWER_KW[0] == 0 and FAN_POWER_KW[1] < FAN_POWER_KW[2]


def test_cool_dry_air_cools_and_dries_with_fan():
    s = flat_state(30.0, 15.5)
    for _ in range(48):
        step(s, 2, 15.0, 45.0, CFG)
    assert s.mean_temp_c < 22.0
    assert s.mean_moisture_pct < 14.0


def test_hot_humid_air_warms_and_wets_with_fan():
    s = flat_state(22.0, 13.0)
    for _ in range(48):
        step(s, 2, 33.0, 90.0, CFG)
    assert s.mean_temp_c > 26.0
    assert s.mean_moisture_pct > 14.0


def test_bottom_layer_responds_first():
    s = flat_state(30.0, 15.0)
    step(s, 2, 10.0, 40.0, CFG)
    assert s.temp_c[0] < s.temp_c[-1]


def test_fan_off_uses_no_energy():
    s = flat_state()
    info = step(s, 0, 20.0, 60.0, CFG)
    assert info["energy_kwh"] == 0.0 and s.energy_kwh == 0.0 and s.fan_hours == 0


def test_energy_accounting():
    s = flat_state()
    step(s, 1, 20.0, 60.0, CFG)
    step(s, 2, 20.0, 60.0, CFG)
    assert s.energy_kwh == pytest.approx(FAN_POWER_KW[1] + FAN_POWER_KW[2])
    assert s.fan_hours == 2


def test_invalid_action_rejected():
    with pytest.raises(ValueError):
        step(flat_state(), 3, 20.0, 60.0, CFG)


def test_spoilage_accumulates_faster_when_hot_and_wet():
    hot_wet, cool_dry = flat_state(34.0, 17.0), flat_state(16.0, 12.5)
    for _ in range(240):
        step(hot_wet, 0, 30.0, 85.0, CFG)
        step(cool_dry, 0, 14.0, 50.0, CFG)
    assert hot_wet.spoilage_frac > 5 * max(cool_dry.spoilage_frac, 1e-9)
    assert hot_wet.mould_index > cool_dry.mould_index


def test_mould_needs_moisture():
    t = np.full(6, 30.0)
    assert mould_pressure(t, np.full(6, 17.0)) > mould_pressure(t, np.full(6, 12.0))
    assert mould_pressure(t, np.full(6, 12.0)) == 0.0


def test_insects_need_warmth():
    m = np.full(6, 14.0)
    assert insect_pressure(np.full(6, 30.0), m) > insect_pressure(np.full(6, 15.0), m)
    assert insect_pressure(np.full(6, 15.0), m) == 0.0


def test_state_copy_is_independent():
    s = flat_state()
    c = s.copy()
    c.temp_c[0] = -99
    assert s.temp_c[0] != -99


def test_self_heating_without_fan():
    s = flat_state(31.0, 16.0)
    before = s.mean_temp_c
    for _ in range(72):
        step(s, 0, 31.0, 80.0, CFG)
    assert s.mean_temp_c > before


def test_bounds_respected_over_long_run():
    s = flat_state(34.0, 18.0)
    for h in range(24 * 60):
        step(s, h % 3, 35.0, 95.0, CFG)
    assert s.temp_c.max() <= 55.0 and s.moisture_pct.max() <= 24.0
    assert 0.0 <= s.spoilage_frac <= 1.0
