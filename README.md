# Grain Silo Aeration RL Controller

A reinforcement-learning controller that decides, every hour, whether a grain
silo's aeration fan should be **off, low, or high** — balancing electricity
cost against mould/insect spoilage of warm, freshly harvested grain. The RL
agent is tabular **SARSA(λ) with accumulating eligibility traces, implemented
from scratch** (NumPy only), trained inside a layered silo physics simulator
and evaluated on held-out silos and weather seasons against five baselines,
including a foresight oracle that cheats by seeing future weather.

> **Synthetic-data disclaimer:** every number in this repository comes from a
> labelled synthetic simulation with illustrative, plausible-order parameters.
> Nothing was measured on a real silo, and the controller must not be used for
> operational grain-storage decisions without calibration and validation.

## Results (held-out evaluation)

Training: 1,200 episodes × 14 days, rotating through hot-dry, hot-humid,
temperate and cool-dry synthetic seasons (α = 0.12, γ = 0.995, λ = 0.85,
ε decaying 0.35 → 0.02). Mean training return improved from **−171.5**
(first 25 episodes) to **−117.4** (last 25).

Evaluation: 24 held-out silos (6 per season × hot-humid, **monsoon**,
temperate, **cool-humid** — the bold seasons were never seen in training),
30 days each, identical initial grain and weather for every controller.
Grain value USD 60,000, electricity USD 0.14/kWh. Cash cost = electricity +
spoilage value lost. Full machine-readable output: [`results.json`](results.json).

| Controller | Cash cost (USD) | Energy (kWh) | Spoilage (%) | Final temp (°C) | Final moisture (%) | Fan hours | Return |
|---|---|---|---|---|---|---|---|
| **RL SARSA(λ)** | **232.06 ± 184.10** | 667.7 | **0.231** | 23.8 | 13.28 | 186.0 | −322.0 |
| Always off | 385.93 ± 253.27 | 0.0 | 0.643 | 28.3 | 14.23 | 0.0 | −649.2 |
| Always on (low) | 372.23 ± 151.92 | 1,584.0 | 0.251 | 23.9 | 13.14 | 720.0 | −468.6 |
| Always on (high) | 699.11 ± 150.15 | 3,960.0 | 0.241 | 24.0 | 13.03 | 720.0 | −794.9 |
| Fixed timer (night, low) | 314.93 ± 226.44 | 528.0 | 0.402 | 21.6 | 14.39 | 240.0 | −424.0 |
| Threshold rule (hand-tuned) | 184.10 ± 140.53 | 104.6 | 0.282 | 24.5 | 13.34 | 22.7 | −287.8 |
| Greedy oracle (foresight, unfair) | 146.14 ± 98.87 | 160.6 | 0.206 | 24.5 | 13.41 | 45.2 | −237.2 |

### Honest reading of the results

- The RL controller cuts cash cost by **40% vs never aerating** ($232 vs $386)
  and beats always-on and the fixed night timer on cash cost, while achieving
  the **second-lowest spoilage (0.231%)** of any controller.
- **The hand-tuned threshold rule still beats RL on cash cost** ($184 vs $232):
  it waits for the most favourable air and fires short high-speed bursts
  (only 22.7 fan-hours), whereas the tabular agent's coarse state bins make it
  run the fan far more often (186 hours, 668 kWh). RL wins back part of that
  on spoilage (0.231% vs 0.282%) and final grain condition.
- The foresight oracle ($146) is an upper bound, not a fair rival: it
  simulates each action under the *true future weather*, which no real
  controller knows.
- Per-season cash cost for RL: hot-humid $250.5, monsoon (unseen) $523.3,
  temperate $72.3, cool-humid (unseen) $82.2. Monsoon air is so humid that
  aeration often wets the grain; every controller is expensive there, and RL
  still beats always-off ($701.9) by 25% in that unseen season.

![Energy vs spoilage cost](docs/images/energy_vs_spoilage.png)

![Temperature and moisture trajectories](docs/images/trajectories.png)

![SARSA(lambda) learning curve](docs/images/learning_curve.png)

## How it works

### Simulator (`grain_silo_rl/physics.py`, `weather.py`)

- The silo is 6 vertical grain layers (bottom = fan inlet). Hourly steps.
- Fan airflow drives each layer toward ambient temperature and toward the
  equilibrium moisture content (EMC) of the incoming air; lower layers
  respond first, modelling an aeration front. Moisture moves slower than heat.
- Heat diffuses between layers; respiration self-heats warm/wet grain;
  solar gain warms the top layer by day.
- Mould pressure needs warmth **and** moisture; insect pressure is mainly
  temperature-driven. Both convert a small fraction of grain to spoiled
  each hour.
- Weather is synthetic: diurnal cycle + AR(1) synoptic anomalies, six named
  seasons. Running the fan in hot, humid air genuinely *warms and wets* the
  grain in this model — that is the core control dilemma.
- Fan: off / low (2.2 kW) / high (5.5 kW).

### Agent (`agent.py`, `env.py`)

- State (1,280 discrete states): mean grain temperature bin × max layer
  moisture bin × **ambient-minus-grain temperature** bin ×
  **air-EMC-minus-grain-moisture** bin × time-of-day block. The relative
  features ("is this air cooler/drier than the grain?") generalise across
  seasons; time of day lets the agent learn to wait for night air.
- Reward = −(electricity cost + spoilage cost + small hot/wet shaping
  penalties for mean temp > 24 °C, max moisture > 14.5%, hotspot > 30 °C).
- SARSA(λ) with accumulating traces, ε-greedy exploration. Q-values are
  initialised at −60 (near the expected discounted return): with all-negative
  rewards, zero-initialisation is optimistic and the greedy policy ends up
  favouring under-trained actions — fixing this alone cut held-out cash cost
  from $300 to $232 in development runs.

### Baselines (`baselines.py`)

Always off, always on low/high, fixed night timer (22:00–06:00 low),
a hand-tuned threshold rule (aerate only when ambient air is clearly cooler
and dry enough), and the greedy foresight oracle described above.

## Repository layout

```
grain_silo_rl/
  weather.py     synthetic seasons, equilibrium moisture, dew point
  physics.py     layered silo dynamics, mould/insect pressure, spoilage
  env.py         Gym-style environment, reward, state discretisation
  agent.py       SARSA(lambda) from scratch + training loop
  baselines.py   timer / threshold / oracle / always-on-off controllers
  evaluate.py    held-out evaluation on identical silos for all controllers
  plots.py       figures generated from actual experiment data
  cli.py         train / evaluate / simulate commands
scripts/run_experiment.py   full experiment -> results.json + 3 figures
tests/                      39 pytest tests
```

## How to run

```bash
pip install -r requirements.txt

# Full experiment: train, held-out evaluation, results.json, figures (~2-3 min)
python scripts/run_experiment.py

# Tests
python -m pytest -q

# CLI
python -m grain_silo_rl.cli train --episodes 1200
python -m grain_silo_rl.cli evaluate --episodes 1200 --silos-per-season 6
python -m grain_silo_rl.cli simulate --policy threshold_rule --season monsoon --days 30
```

## Assumptions and limitations

- **Synthetic everything:** weather, EMC isotherm, respiration, mould/insect
  and spoilage rates are illustrative, not fitted to any cultivar, silo, or
  dataset. Absolute dollar figures are only meaningful relative to each other
  inside this simulator.
- One grain type, one silo size, no sensor noise, no fan faults, no
  condensation/fines/compaction effects, hourly control only.
- Tabular state bins are coarse; a function-approximation agent (e.g. DQN or
  tile coding) with exact ambient/grain deltas would likely close the gap to
  the threshold rule, which exploits exact comparisons the bins blur.
- Training episodes are 14 days while evaluation is 30 days; longer-horizon
  training and a terminal grain-condition value could change the policy.
- Prices are fixed (no time-of-use tariff); adding peak/off-peak electricity
  pricing is a natural extension the time-of-day state already supports.

## License

MIT — see [LICENSE](LICENSE).
