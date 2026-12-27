"""Tabular SARSA(lambda) with accumulating eligibility traces, from scratch."""
from __future__ import annotations

import numpy as np

from .env import N_STATES, GrainSiloEnv, discretize
from .physics import N_ACTIONS
from .weather import TRAIN_SEASONS


class SarsaLambdaAgent:
    def __init__(self, n_states: int = N_STATES, n_actions: int = N_ACTIONS,
                 alpha: float = 0.12, gamma: float = 0.995, lam: float = 0.85,
                 epsilon_start: float = 0.35, epsilon_end: float = 0.02,
                 seed: int = 0):
        # Rewards are all negative costs, so zero-initialisation would be
        # optimistic and the greedy policy would favour under-trained
        # actions.  Initialise near the expected discounted return instead.
        self.q = np.full((n_states, n_actions), -60.0)
        self.alpha, self.gamma, self.lam = alpha, gamma, lam
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.rng = np.random.default_rng(seed)

    def act(self, state_idx: int, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.q.shape[1]))
        return int(np.argmax(self.q[state_idx]))

    def greedy_action(self, state_idx: int) -> int:
        return int(np.argmax(self.q[state_idx]))

    def epsilon_at(self, episode: int, total_episodes: int) -> float:
        frac = episode / max(total_episodes - 1, 1)
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)


def train_agent(episodes: int = 700, episode_days: int = 14, seed: int = 7,
                agent: SarsaLambdaAgent | None = None) -> tuple[SarsaLambdaAgent, list[dict]]:
    """Train on rotating training seasons/seeds; return agent + learning curve."""
    agent = agent or SarsaLambdaAgent(seed=seed)
    env = GrainSiloEnv(episode_hours=24 * episode_days)
    history: list[dict] = []
    for ep in range(episodes):
        season = TRAIN_SEASONS[ep % len(TRAIN_SEASONS)]
        state = env.reset(seed=10_000 + ep * 13 + seed, season_name=season)
        eps = agent.epsilon_at(ep, episodes)
        traces = np.zeros_like(agent.q)
        s_idx = discretize(state, *env.ambient_now())
        action = agent.act(s_idx, eps)
        total_reward = 0.0
        while not env.done:
            state, reward, done, _ = env.step(action)
            total_reward += reward
            if done:
                td_target = reward
                next_action = None
                s_next = None
            else:
                s_next = discretize(state, *env.ambient_now())
                next_action = agent.act(s_next, eps)
                td_target = reward + agent.gamma * agent.q[s_next, next_action]
            td_error = td_target - agent.q[s_idx, action]
            traces[s_idx, action] += 1.0  # accumulating traces
            agent.q += agent.alpha * td_error * traces
            traces *= agent.gamma * agent.lam
            if done:
                break
            s_idx, action = s_next, next_action
        history.append({
            "episode": ep, "season": season, "epsilon": eps,
            "return": total_reward,
            "energy_kwh": state.energy_kwh,
            "spoilage_pct": 100.0 * state.spoilage_frac,
            "final_mean_temp_c": state.mean_temp_c,
        })
    return agent, history
