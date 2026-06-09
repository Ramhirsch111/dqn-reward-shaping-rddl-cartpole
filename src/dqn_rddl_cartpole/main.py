"""
Entry point for DQN training on CartPole RDDL environments.

Usage (after pip install -e .):
    python -m dqn_rddl_cartpole.main --env both           # full run (10 000 episodes each)
    python -m dqn_rddl_cartpole.main --env baseline       # baseline reward only
    python -m dqn_rddl_cartpole.main --env shaped         # shaped reward only
    python -m dqn_rddl_cartpole.main --env both --episodes 20  # quick smoke test
    python -m dqn_rddl_cartpole.main --sanity-check       # verify environments load

Output files:
    results/csv/original_reward_results.csv
    results/csv/shaped_reward_results.csv
    results/plots/original_reward_plot.png
    results/plots/shaped_reward_plot.png
    results/plots/comparison_plot.png
"""
import argparse
import os
import random

import numpy as np
import torch

from .config import Config
from .env_utils import run_action_sanity_check
from .plotting import plot_comparison, plot_rewards, save_results_csv
from .train import train


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def print_config(cfg: Config, device: torch.device) -> None:
    print("\n" + "="*62)
    print("  DQN CartPole — Hyperparameter Configuration")
    print("="*62)
    print(f"  Seed                   : {cfg.seed}")
    print(f"  Device                 : {device}")
    print(f"  State dim              : {cfg.state_dim}")
    print(f"  Action dim             : {cfg.action_dim}")
    print(f"  Hidden dim (per layer) : {cfg.hidden_dim}")
    print(f"  Gamma                  : {cfg.gamma}")
    print(f"  Learning rate          : {cfg.learning_rate}")
    print(f"  Batch size             : {cfg.batch_size}")
    print(f"  Replay buffer size     : {cfg.replay_buffer_capacity}")
    print(f"  Min replay size        : {cfg.min_replay_size}")
    print(f"  Learning freq          : every {cfg.learning_freq} step(s)")
    print(f"  Target update freq     : every {cfg.target_update_freq} grad updates")
    print(f"  Epsilon start          : {cfg.epsilon_start}")
    print(f"  Epsilon end            : {cfg.epsilon_end}")
    print(f"  Epsilon decay episodes : {cfg.epsilon_decay_episodes}")
    print(f"  Training episodes      : {cfg.train_episodes}")
    print(f"  Eval every (episodes)  : {cfg.eval_every_episodes}")
    print(f"  Eval episodes/ckpt     : {cfg.eval_episodes}")
    expected = cfg.train_episodes // cfg.eval_every_episodes
    print(f"  Expected checkpoints   : {expected}")
    print("="*62 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DQN on CartPole (baseline or shaped reward).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m dqn_rddl_cartpole.main --env both\n"
            "  python -m dqn_rddl_cartpole.main --env both --episodes 20\n"
            "  python -m dqn_rddl_cartpole.main --env baseline\n"
            "  python -m dqn_rddl_cartpole.main --sanity-check\n"
        ),
    )
    parser.add_argument(
        "--env",
        choices=["original", "shaped", "both", "baseline"],
        default="both",
        help="Which environment variant to train on (default: both).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Override training episodes per environment (e.g. 20 for a smoke test).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed (default: 42).",
    )
    parser.add_argument(
        "--sanity-check",
        action="store_true",
        help="Run action sanity checks for both environments and exit.",
    )
    args = parser.parse_args()

    cfg = Config()
    cfg.seed = args.seed
    if args.episodes is not None:
        cfg.train_episodes = args.episodes

    set_global_seeds(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(cfg.results_dir, exist_ok=True)
    os.makedirs(cfg.plots_dir, exist_ok=True)

    # ---- Sanity-check mode ----
    if args.sanity_check:
        print("\n--- Sanity check: baseline reward environment ---")
        run_action_sanity_check(cfg.domain_original, cfg.instance_original)
        print("--- Sanity check: shaped reward environment ---")
        run_action_sanity_check(cfg.domain_shaped, cfg.instance_shaped)
        print("All sanity checks passed.")
        return

    print_config(cfg, device)

    # 'baseline' is an alias for 'original'
    env_arg = args.env
    if env_arg == "baseline":
        env_arg = "original"

    envs_to_train = ["original", "shaped"] if env_arg == "both" else [env_arg]
    all_results = {}

    for env_name in envs_to_train:
        set_global_seeds(cfg.seed)

        eval_results = train(env_name, cfg, device)
        all_results[env_name] = eval_results

        # Save CSV
        csv_path = os.path.join(cfg.results_dir, f"{env_name}_reward_results.csv")
        save_results_csv(eval_results, csv_path)

        # Save per-environment reward plot
        n_ckpt = len(eval_results)
        titles = {
            "original": (
                f"DQN on CartPole — Baseline Reward (+1/step)\n"
                f"Eval every {cfg.eval_every_episodes} episodes "
                f"({cfg.eval_episodes} eval eps/ckpt) | {n_ckpt} checkpoints"
            ),
            "shaped": (
                f"DQN on CartPole — Shaped Reward (quadratic penalties)\n"
                f"Eval every {cfg.eval_every_episodes} episodes "
                f"({cfg.eval_episodes} eval eps/ckpt) | {n_ckpt} checkpoints"
            ),
        }

        plot_path = os.path.join(cfg.plots_dir, f"{env_name}_reward_plot.png")
        plot_rewards(eval_results, titles[env_name], plot_path,
                     x_label="Training Episode")

    # Comparison plot
    if "original" in all_results and "shaped" in all_results:
        comp_path = os.path.join(cfg.plots_dir, "comparison_plot.png")
        plot_comparison(all_results["original"], all_results["shaped"], comp_path)

    print(f"\nDone. Results written to: {cfg.results_dir}")
    print(f"  CSV files : original_reward_results.csv, shaped_reward_results.csv")
    print(f"  Plots     : results/plots/")


if __name__ == "__main__":
    main()
