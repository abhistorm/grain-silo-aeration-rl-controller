"""Grain-silo aeration RL controller (synthetic simulation)."""
from .agent import SarsaLambdaAgent, train_agent
from .baselines import BASELINES, rl_policy
from .env import GrainSiloEnv, discretize
from .evaluate import evaluate_policies, run_episode
from .physics import SiloConfig, SiloState

__all__ = [
    "SarsaLambdaAgent", "train_agent", "BASELINES", "rl_policy",
    "GrainSiloEnv", "discretize", "evaluate_policies", "run_episode",
    "SiloConfig", "SiloState",
]
__version__ = "1.0.0"
