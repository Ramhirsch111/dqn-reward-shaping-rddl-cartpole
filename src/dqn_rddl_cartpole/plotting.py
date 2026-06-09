"""
Plotting utilities for DQN evaluation results.

Produces:
  - Per-environment reward curves (mean +/- 1 std envelope).
  - Side-by-side comparison plot (dual Y-axis, one per environment).

X-axis is training_episode (completed training episodes at each evaluation checkpoint).
"""
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CSV persistence
# ---------------------------------------------------------------------------

def save_results_csv(results: List[Dict], filepath: str) -> None:
    """Write a list of evaluation-record dicts to a CSV file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df = pd.DataFrame(results)
    cols = [
        "env_name", "checkpoint_index", "training_episode", "env_steps",
        "mean_reward", "std_reward", "epsilon", "eval_episodes_used",
    ]
    existing_cols = [c for c in cols if c in df.columns]
    df = df[existing_cols]
    df.to_csv(filepath, index=False)
    print(f"  CSV  saved -> {filepath}")


# ---------------------------------------------------------------------------
# Single-environment reward plot
# ---------------------------------------------------------------------------

def plot_rewards(
    results: List[Dict],
    title: str,
    filepath: str,
    x_label: str = "Training Episode",
) -> None:
    """
    Plot mean evaluation reward with +/- 1 std shaded envelope.

    Args:
        results:  List of evaluation-record dicts.
        title:    Figure title string.
        filepath: Output PNG path (parent directory is created automatically).
        x_label:  X-axis label.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    episodes = np.array([r["training_episode"] for r in results])
    means    = np.array([r["mean_reward"]       for r in results])
    stds     = np.array([r["std_reward"]        for r in results])

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(episodes, means, linewidth=1.5, color="steelblue",
            marker="o", markersize=3, label="Mean evaluation reward")
    ax.fill_between(
        episodes,
        means - stds,
        means + stds,
        alpha=0.25,
        color="steelblue",
        label="+/- 1 std deviation",
    )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel("Accumulated Episode Reward", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close(fig)
    print(f"  Plot saved -> {filepath}")


# ---------------------------------------------------------------------------
# Comparison plot (both environments, dual Y-axis)
# ---------------------------------------------------------------------------

def plot_comparison(
    results_original: List[Dict],
    results_shaped: List[Dict],
    filepath: str,
) -> None:
    """
    Overlay both mean curves on a dual-Y-axis figure.

    Left  Y-axis (blue)   — baseline +1/step reward.
    Right Y-axis (tomato) — shaped quadratic-penalty reward.
    X-axis: training episode.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    def _unpack(results):
        episodes = np.array([r["training_episode"] for r in results])
        means    = np.array([r["mean_reward"]       for r in results])
        stds     = np.array([r["std_reward"]        for r in results])
        return episodes, means, stds

    eo, mo, so = _unpack(results_original)
    es, ms, ss = _unpack(results_shaped)

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax2 = ax1.twinx()

    ax1.plot(eo, mo, color="steelblue", linewidth=1.2, label="Baseline reward (mean)")
    ax1.fill_between(eo, mo - so, mo + so, alpha=0.20, color="steelblue")
    ax1.set_ylabel("Accumulated Reward — Baseline (+1/step)", color="steelblue", fontsize=10)
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2.plot(es, ms, color="tomato", linewidth=1.2, label="Shaped reward (mean)")
    ax2.fill_between(es, ms - ss, ms + ss, alpha=0.20, color="tomato")
    ax2.set_ylabel("Accumulated Reward — Shaped (penalties)", color="tomato", fontsize=10)
    ax2.tick_params(axis="y", labelcolor="tomato")

    ax1.set_xlabel("Training Episode", fontsize=11)
    ax1.set_title(
        "DQN Learning Curves: Baseline vs. Shaped Reward",
        fontsize=13, fontweight="bold"
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="lower right")
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close(fig)
    print(f"  Plot saved -> {filepath}")
