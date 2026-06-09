"""
Evaluation utilities: run pure-exploitation episodes and return statistics.

Protocol:
  - Explore=False is passed to agent.sample_action() — greedy actions only.
  - The Q-network and replay buffer are never modified during evaluation.
  - Each evaluation episode starts from a random feasible initial state.
"""
from typing import Dict, List

import numpy as np
import pyRDDLGym

from .env_utils import obs_to_array, action_to_rddl, reset_random_feasible_state


def run_evaluation_checkpoint(
    env: pyRDDLGym.RDDLEnv,
    agent,
    n_episodes: int,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """
    Run n_episodes greedy evaluation episodes and return summary statistics.

    Args:
        env:        Pre-constructed pyRDDLGym environment.
        agent:      DQNAgent instance (only sample_action(Explore=False) is called).
        n_episodes: Number of evaluation episodes.
        rng:        NumPy random generator for reproducible initial-state sampling.

    Returns:
        Dict with keys 'mean' and 'std' (accumulated episode reward statistics).
    """
    rewards: List[float] = []

    for _ in range(n_episodes):
        state = reset_random_feasible_state(env, rng)
        ep_reward = 0.0
        done = False

        while not done:
            action_id = agent.sample_action(state, Explore=False)
            obs, reward, terminated, truncated, _ = env.step(action_to_rddl(action_id))
            state = obs_to_array(obs)
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)

    return {
        "mean": float(np.mean(rewards)),
        "std": float(np.std(rewards, ddof=0)),
    }
