"""
Training loop for DQN on a single CartPole environment variant.

Protocol:
  - Train for cfg.train_episodes completed training episodes.
  - After every cfg.eval_every_episodes completed episodes, run cfg.eval_episodes
    pure-exploitation evaluation episodes (Explore=False).
  - Epsilon is decayed once per completed training episode.

Evaluation guarantees:
  - Evaluation uses sample_action(Explore=False) — greedy policy only.
  - The Q-network, target network, replay buffer, and epsilon are never mutated
    during evaluation.
  - Each training and evaluation episode starts from a random feasible initial state.
"""
import os
import time
from typing import Dict, List

import numpy as np
import torch

from .config import Config
from .dqn_agent import DQNAgent
from .env_utils import make_env, obs_to_array, action_to_rddl, reset_random_feasible_state
from .evaluate import run_evaluation_checkpoint


def train(env_name: str, cfg: Config, device: torch.device) -> List[Dict]:
    """
    Run the full DQN training loop for one environment variant.

    Args:
        env_name: 'original' or 'shaped'.
        cfg:      Config dataclass.
        device:   PyTorch device.

    Returns:
        List of evaluation result dicts (one per checkpoint).
    """
    if env_name == "original":
        domain, instance = cfg.domain_original, cfg.instance_original
    elif env_name == "shaped":
        domain, instance = cfg.domain_shaped, cfg.instance_shaped
    else:
        raise ValueError(f"Unknown env_name '{env_name}'. Choose 'original' or 'shaped'.")

    expected_checkpoints = cfg.train_episodes // cfg.eval_every_episodes

    print(f"\n{'='*62}")
    print(f"  Training  : {env_name} reward environment")
    print(f"  Domain    : {os.path.basename(domain)}")
    print(f"  Episodes  : {cfg.train_episodes}")
    print(f"  Eval every: {cfg.eval_every_episodes} episodes | "
          f"{cfg.eval_episodes} eval eps/ckpt")
    print(f"  Expected checkpoints: {expected_checkpoints}")
    print(f"{'='*62}")

    rng = np.random.default_rng(cfg.seed)

    train_env = make_env(domain, instance)
    eval_env  = make_env(domain, instance)

    agent = DQNAgent(
        state_dim=cfg.state_dim,
        action_dim=cfg.action_dim,
        hidden_dim=cfg.hidden_dim,
        gamma=cfg.gamma,
        learning_rate=cfg.learning_rate,
        batch_size=cfg.batch_size,
        replay_buffer_capacity=cfg.replay_buffer_capacity,
        target_update_freq=cfg.target_update_freq,
        epsilon_start=cfg.epsilon_start,
        epsilon_end=cfg.epsilon_end,
        epsilon_decay_episodes=cfg.epsilon_decay_episodes,
        min_replay_size=cfg.min_replay_size,
        device=device,
    )

    eval_results: List[Dict] = []
    checkpoint_idx = 0
    episode        = 0
    env_steps      = 0
    episode_reward = 0.0
    recent_ep_rewards: List[float] = []

    start_time = time.time()
    state = reset_random_feasible_state(train_env, rng)

    while episode < cfg.train_episodes:
        # ---- Action selection (epsilon-greedy) ----
        action_id = agent.sample_action(state, Explore=True)

        # ---- Environment step ----
        obs, reward, terminated, truncated, _ = train_env.step(action_to_rddl(action_id))
        next_state = obs_to_array(obs)
        done = terminated or truncated

        # ---- Store transition ----
        agent.store_transition(state, action_id, reward, next_state, done)

        # ---- Gradient update ----
        if env_steps % cfg.learning_freq == 0:
            agent.update()

        episode_reward += reward
        env_steps += 1

        # ---- Handle episode end ----
        if done:
            recent_ep_rewards.append(episode_reward)
            episode += 1
            episode_reward = 0.0

            agent.decay_epsilon()

            if episode % cfg.eval_every_episodes == 0:
                eval_record = run_evaluation_checkpoint(
                    eval_env, agent, cfg.eval_episodes, rng
                )
                record = _make_record(
                    env_name, checkpoint_idx, env_steps, episode,
                    eval_record, agent.epsilon, cfg.eval_episodes
                )
                eval_results.append(record)
                checkpoint_idx += 1
                _print_progress(record, recent_ep_rewards, time.time() - start_time)

            state = reset_random_feasible_state(train_env, rng)
        else:
            state = next_state

    train_env.close()
    eval_env.close()

    elapsed = time.time() - start_time
    print(f"\n  Finished  : {episode} training episodes | {env_steps} env steps | "
          f"{checkpoint_idx} eval checkpoints | {elapsed:.1f}s")
    print(f"  Final epsilon : {agent.epsilon:.4f}")
    if recent_ep_rewards:
        print(f"  Mean training reward (last 20 eps) : "
              f"{float(np.mean(recent_ep_rewards[-20:])):.3f}")

    return eval_results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_record(
    env_name: str,
    checkpoint_idx: int,
    env_steps: int,
    episode: int,
    eval_record: Dict,
    epsilon: float,
    n_eval_eps: int,
) -> Dict:
    return {
        "env_name":           env_name,
        "checkpoint_index":   checkpoint_idx,
        "training_episode":   episode,
        "env_steps":          env_steps,
        "mean_reward":        eval_record["mean"],
        "std_reward":         eval_record["std"],
        "epsilon":            round(epsilon, 6),
        "eval_episodes_used": n_eval_eps,
    }


def _print_progress(record: Dict, recent_ep_rewards: List[float], elapsed: float) -> None:
    mean10 = float(np.mean(recent_ep_rewards[-10:])) if recent_ep_rewards else 0.0
    print(
        f"  ep={record['training_episode']:5d} | step={record['env_steps']:7d} | "
        f"eps={record['epsilon']:.3f} | "
        f"eval={record['mean_reward']:+.3f}+/-{record['std_reward']:.3f} | "
        f"train_mean10={mean10:+.2f} | "
        f"elapsed={elapsed:.0f}s"
    )
