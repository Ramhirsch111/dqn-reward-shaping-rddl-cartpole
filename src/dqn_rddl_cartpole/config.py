"""
Centralized configuration for DQN training on CartPole environments.

Training protocol:
  - Train for train_episodes completed episodes.
  - Evaluate after every eval_every_episodes completed training episodes.
  - Each checkpoint runs eval_episodes pure-exploitation evaluation episodes.
  - With defaults: 10 000 episodes / 10 = 1 000 evaluation checkpoints.

Epsilon schedule is episode-based:
  - Decay linearly from epsilon_start to epsilon_end over epsilon_decay_episodes.
  - One decay step per completed training episode.
"""
import os
from dataclasses import dataclass
from pathlib import Path

# Project root: three levels up from this file (src/dqn_rddl_cartpole/config.py)
_HERE = Path(__file__).resolve()
BASE_DIR = str(_HERE.parent.parent.parent)


@dataclass
class Config:
    # ---- Reproducibility ----
    seed: int = 42

    # ---- Environment file paths ----
    # Baseline: do-nothing action + original +1/step reward
    domain_original: str = os.path.join(BASE_DIR, "rddl", "baseline", "domain.rddl")
    instance_original: str = os.path.join(BASE_DIR, "rddl", "baseline", "instance.rddl")
    # Modified: do-nothing action + quadratic shaped reward
    domain_shaped: str = os.path.join(BASE_DIR, "rddl", "shaped", "domain.rddl")
    instance_shaped: str = os.path.join(BASE_DIR, "rddl", "shaped", "instance.rddl")

    # ---- State / action dimensions ----
    # State: [pos, ang-pos, vel, ang-vel]
    state_dim: int = 4
    # Actions: 0 = push left, 1 = push right, 2 = do nothing
    action_dim: int = 3

    # ---- Network architecture ----
    # Two-hidden-layer MLP: Linear(4,64)->ReLU -> Linear(64,64)->ReLU -> Linear(64,3)
    hidden_dim: int = 64

    # ---- DQN hyperparameters ----
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    replay_buffer_capacity: int = 10_000
    # Minimum transitions in buffer before gradient updates start
    min_replay_size: int = 200
    # Train the Q-network every N environment steps
    learning_freq: int = 1
    # Copy Q-network weights to target every N gradient updates
    target_update_freq: int = 100

    # ---- Epsilon-greedy schedule (episode-based) ----
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    # Episodes over which epsilon decays linearly from start to end
    epsilon_decay_episodes: int = 4_000

    # ---- Training budget ----
    train_episodes: int = 10_000

    # ---- Evaluation protocol ----
    eval_every_episodes: int = 10   # evaluate after every N completed training episodes
    eval_episodes: int = 10         # evaluation episodes per checkpoint

    # ---- Output directories ----
    results_dir: str = os.path.join(BASE_DIR, "results", "csv")
    plots_dir: str = os.path.join(BASE_DIR, "results", "plots")
