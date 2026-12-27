import numpy as np
import pytest

from grain_silo_rl.agent import SarsaLambdaAgent, train_agent
from grain_silo_rl.baselines import (BASELINES, always_off, fixed_timer,
                                     greedy_oracle, rl_policy, threshold_rule)
from grain_silo_rl.env import N_STATES, GrainSiloEnv, discretize, reward_from
from grain_silo_rl.evaluate import evaluate_policies, run_episode
from grain_silo_rl.physics import SiloState


def test_env_reset_and_step():
    env = GrainSiloEnv(episode_hours=48)
    state = env.reset(seed=1, season_name="temperate")
    assert state.hour == 0 and not env.done
    state, reward, done, info = env.step(1)
    assert state.hour == 1 and reward < 0 and not done
    assert "ambient_temp_c" in info and info["energy_kwh"] > 0


def test_env_done_and_step_after_done_raises():
    env = GrainSiloEnv(episode_hours=3)
    env.reset(seed=1, season_name="cool_dry")
    for _ in range(3):
        env.step(0)
    assert env.done
    with pytest.raises(RuntimeError):
        env.step(0)


def test_env_reproducible():
    a, b = GrainSiloEnv(episode_hours=72), GrainSiloEnv(episode_hours=72)
    sa = a.reset(seed=9, season_name="hot_humid")
    sb = b.reset(seed=9, season_name="hot_humid")
    assert np.allclose(sa.temp_c, sb.temp_c)
    assert np.allclose(a.weather_t, b.weather_t)


def test_discretize_in_range_and_varies():
    hot = SiloState(np.full(6, 33.0), np.full(6, 16.0))
    cool = SiloState(np.full(6, 14.0), np.full(6, 12.0))
    i_hot = discretize(hot, 20.0, 50.0)
    i_cool = discretize(cool, 20.0, 50.0)
    assert 0 <= i_hot < N_STATES and 0 <= i_cool < N_STATES
    assert i_hot != i_cool


def test_discretize_relative_air_features():
    s = SiloState(np.full(6, 28.0), np.full(6, 15.0))
    cool_dry_air = discretize(s, 15.0, 40.0)
    hot_wet_air = discretize(s, 34.0, 92.0)
    assert cool_dry_air != hot_wet_air


def test_reward_penalises_hot_wet_and_energy():
    info = {"energy_cost_usd": 0.0, "spoilage_cost_usd": 0.0}
    good = SiloState(np.full(6, 18.0), np.full(6, 13.0))
    bad = SiloState(np.full(6, 33.0), np.full(6, 17.0))
    assert reward_from(good, info) == pytest.approx(0.0)
    assert reward_from(bad, info) < -0.5
    costly = {**info, "energy_cost_usd": 1.0}
    assert reward_from(good, costly) == pytest.approx(-1.0)


def test_agent_greedy_and_epsilon_schedule():
    agent = SarsaLambdaAgent(seed=0)
    agent.q[5] = [0.0, 2.0, 1.0]
    assert agent.greedy_action(5) == 1
    assert agent.act(5, epsilon=0.0) == 1
    assert agent.epsilon_at(0, 100) == pytest.approx(agent.epsilon_start)
    assert agent.epsilon_at(99, 100) == pytest.approx(agent.epsilon_end)


def test_training_improves_return_and_updates_q():
    agent, history = train_agent(episodes=60, episode_days=7, seed=3)
    assert len(history) == 60
    assert np.any(agent.q != 0.0)
    first = np.mean([h["return"] for h in history[:10]])
    last = np.mean([h["return"] for h in history[-10:]])
    assert last > first


def test_fixed_timer_night_only():
    env = GrainSiloEnv(episode_hours=48)
    env.reset(seed=1, season_name="temperate")
    actions = []
    while not env.done:
        actions.append(fixed_timer(env))
        env.step(actions[-1])
    assert actions[12] == 0          # midday off
    assert actions[23] == 1          # late evening on
    assert sum(actions) == 16        # 8 h per night x 2 days


def test_threshold_rule_aerates_hot_grain_in_cool_air():
    env = GrainSiloEnv(episode_hours=48)
    env.reset(seed=1, season_name="cool_dry")
    env.state.temp_c[:] = 30.0
    env.state.moisture_pct[:] = 15.5
    env.weather_t[:] = 12.0
    env.weather_rh[:] = 45.0
    assert threshold_rule(env) == 2


def test_threshold_rule_stays_off_in_hot_humid_air():
    env = GrainSiloEnv(episode_hours=48)
    env.reset(seed=1, season_name="hot_humid")
    env.state.temp_c[:] = 26.0
    env.state.moisture_pct[:] = 14.0
    env.weather_t[:] = 34.0
    env.weather_rh[:] = 92.0
    assert threshold_rule(env) == 0


def test_greedy_oracle_valid_and_does_not_mutate():
    env = GrainSiloEnv(episode_hours=48)
    env.reset(seed=2, season_name="hot_humid")
    before = env.state.temp_c.copy()
    action = greedy_oracle(env)
    assert action in (0, 1, 2)
    assert np.allclose(env.state.temp_c, before) and env.state.hour == 0


def test_run_episode_metrics_consistent():
    r = run_episode(always_off, seed=5, season="temperate", episode_days=10)
    assert r["energy_kwh"] == 0.0 and r["fan_hours"] == 0
    assert r["total_cash_cost_usd"] == pytest.approx(
        r["energy_cost_usd"] + r["spoilage_cost_usd"])
    assert 0 <= r["spoilage_pct"] <= 100


def test_aeration_beats_always_off_on_spoilage():
    off = run_episode(BASELINES["always_off"], seed=11, season="hot_humid",
                      episode_days=30)
    thr = run_episode(BASELINES["threshold_rule"], seed=11, season="hot_humid",
                      episode_days=30)
    assert thr["spoilage_pct"] < off["spoilage_pct"]
    assert thr["final_mean_temp_c"] < off["final_mean_temp_c"]


def test_evaluate_policies_structure():
    summary = evaluate_policies({"always_off": always_off},
                                n_silos_per_season=1, episode_days=5)
    agg = summary["always_off"]
    assert agg["n_episodes"] == 4  # four eval seasons
    assert set(agg["cash_cost_by_season"]) == {
        "hot_humid", "monsoon", "temperate", "cool_humid"}


def test_rl_policy_returns_valid_action():
    agent = SarsaLambdaAgent(seed=0)
    env = GrainSiloEnv(episode_hours=24)
    env.reset(seed=1, season_name="temperate")
    assert rl_policy(agent)(env) in (0, 1, 2)


def test_all_baselines_present():
    assert set(BASELINES) == {"always_off", "always_on_low", "always_on_high",
                              "fixed_timer_night", "threshold_rule",
                              "greedy_oracle_foresight"}
