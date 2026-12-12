"""
plot_training.py

Standalone training curve plotter.

Reads training logs from:
    - W&B export JSON
    - Local JSON logs (from experiment_tracker.py fallback)
    - RLlib result JSON files

Plots:
    - Episode reward (mean/max/min)
    - Training loss
    - Learning rate
    - Curriculum stage transitions
    - League statistics
    - LLM analysis events

Usage:
    python scripts/plot_training.py --input logs/training.json --output plots/training.png
    python scripts/plot_training.py --input checkpoints/rllib_pbt/results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_training_log(path: str) -> List[Dict[str, Any]]:
    """Load training log from JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Handle different formats
    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        # RLlib result format
        if "result" in data:
            return data["result"]
        elif "results" in data:
            return data["results"]
        else:
            return [data]
    else:
        raise ValueError(f"Unknown log format: {type(data)}")


def extract_metrics(log: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Extract metrics from training log."""
    metrics = {
        "iteration": [],
        "episode_reward_mean": [],
        "episode_reward_max": [],
        "episode_reward_min": [],
        "episode_len_mean": [],
        "timesteps_total": [],
    }

    # Optional metrics
    optional_metrics = [
        "train/loss",
        "train/accuracy",
        "learning_rate",
        "curriculum/stage",
        "league/num_historical",
        "league/main_win_rate",
        "llm/analysis_performed",
    ]

    for metric in optional_metrics:
        metrics[metric] = []

    for entry in log:
        if "training_iteration" in entry:
            metrics["iteration"].append(entry["training_iteration"])
        elif "iteration" in entry:
            metrics["iteration"].append(entry["iteration"])
        else:
            metrics["iteration"].append(len(metrics["iteration"]))

        for key in metrics.keys():
            if key == "iteration":
                continue
            if key in entry:
                metrics[key].append(entry[key])
            else:
                metrics[key].append(np.nan)

    return metrics


def plot_training_curves(
    metrics: Dict[str, List[float]],
    output_path: str,
    title: str = "Training Curves",
) -> None:
    """Plot training curves."""
    iterations = metrics["iteration"]

    # Create figure with subplots
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    # 1. Episode reward
    ax = axes[0, 0]
    if metrics["episode_reward_mean"]:
        ax.plot(iterations, metrics["episode_reward_mean"], "b-", label="Mean", linewidth=2)
        if metrics["episode_reward_max"]:
            ax.plot(iterations, metrics["episode_reward_max"], "g-", label="Max", alpha=0.5)
        if metrics["episode_reward_min"]:
            ax.plot(iterations, metrics["episode_reward_min"], "r-", label="Min", alpha=0.5)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Episode Reward")
        ax.set_title("Episode Reward")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # 2. Episode length
    ax = axes[0, 1]
    if metrics["episode_len_mean"]:
        ax.plot(iterations, metrics["episode_len_mean"], "b-", linewidth=2)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Episode Length")
        ax.set_title("Episode Length")
        ax.grid(True, alpha=0.3)

    # 3. Loss
    ax = axes[1, 0]
    if metrics["train/loss"]:
        ax.plot(iterations, metrics["train/loss"], "r-", linewidth=2)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss")
        ax.grid(True, alpha=0.3)

    # 4. Learning rate
    ax = axes[1, 1]
    if metrics["learning_rate"]:
        ax.plot(iterations, metrics["learning_rate"], "g-", linewidth=2)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    # 5. Curriculum stage
    ax = axes[2, 0]
    if metrics["curriculum/stage"]:
        ax.plot(iterations, metrics["curriculum/stage"], "b-", linewidth=2, marker="o")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Stage")
        ax.set_title("Curriculum Stage")
        ax.grid(True, alpha=0.3)

    # 6. League stats
    ax = axes[2, 1]
    if metrics["league/main_win_rate"]:
        ax.plot(iterations, metrics["league/main_win_rate"], "g-", label="Win Rate", linewidth=2)
        if metrics["league/num_historical"]:
            ax2 = ax.twinx()
            ax2.plot(iterations, metrics["league/num_historical"], "r-", label="Historical", alpha=0.5)
            ax2.set_ylabel("Historical Opponents", color="r")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Win Rate")
        ax.set_title("League Statistics")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    logger.info("Saved training curves to %s", output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot training curves")
    parser.add_argument("--input", type=str, required=True, help="Path to training log JSON")
    parser.add_argument("--output", type=str, default="plots/training_curves.png", help="Output path")
    parser.add_argument("--title", type=str, default="Training Curves", help="Plot title")
    args = parser.parse_args()

    try:
        log = load_training_log(args.input)
        metrics = extract_metrics(log)
        plot_training_curves(metrics, args.output, args.title)
        logger.info("✅ Training curves plotted successfully")
        return 0
    except Exception as e:
        logger.error("Failed to plot training curves: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())