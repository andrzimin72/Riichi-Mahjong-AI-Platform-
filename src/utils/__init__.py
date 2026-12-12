"""
src.utils — Utility modules for the Mahjong RL project.

This package provides:
    - ExperimentTracker: Unified W&B + local fallback tracking
    - TrackerConfig: Configuration for experiment tracking
    - LocalTracker: JSON-based tracker for when W&B is unavailable
    - RLlib callbacks: Integration with Ray RLlib training

Features:
    - Automatic backend selection (W&B if available, local fallback otherwise)
    - Offline mode for air-gapped environments
    - Artifact versioning (datasets, models, configs)
    - System metrics (CPU, GPU, memory)
    - Ray RLlib callback for PBT swarm training
    - Mahjong-specific logging (hand results, game results, evaluation summaries)

Usage:
    from src.utils import ExperimentTracker, TrackerConfig

    config = TrackerConfig(
        project="mahjong-rl",
        entity="sara",
        run_name="bc-7dan-v1",
        tags=["behavioral-cloning", "7dan-filter"],
    )

    with ExperimentTracker(config) as tracker:
        tracker.log_config({"lr": 0.001, "batch_size": 512})

        for epoch in range(10):
            # ... training ...
            tracker.log_metrics({"loss": loss, "acc": acc}, step=epoch)

        tracker.log_summary({"final_accuracy": 0.75})
"""

from __future__ import annotations

# ==========================================
# Experiment tracking
# ==========================================
from .experiment_tracker import (
    ExperimentTracker,
    TrackerConfig,
    LocalTracker,
    WANDB_AVAILABLE,
    # RLlib integration
    create_rllib_wandb_callback,
    # Utilities
    get_experiment_tracker,
    is_tracking_enabled,
)


__all__ = [
    "ExperimentTracker",
    "TrackerConfig",
    "LocalTracker",
    "WANDB_AVAILABLE",
    "create_rllib_wandb_callback",
    "get_experiment_tracker",
    "is_tracking_enabled",
]