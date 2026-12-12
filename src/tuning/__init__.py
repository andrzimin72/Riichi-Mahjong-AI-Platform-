"""
src.tuning — Hyperparameter tuning framework for Mahjong RL.

This package provides:
    - Objective functions: BC accuracy, RL reward, Mahjong skill (Tenhou PT)
    - SweepManager: Orchestrates Optuna and W&B Sweeps
    - SweepAnalyzer: Analyzes and visualizes sweep results

Objective types:
    - BCObjective: Maximize validation accuracy (fastest)
    - RLObjective: Maximize episode reward (medium)
    - MahjongObjective: Maximize Tenhou PT (slowest, most meaningful)
    - MultiObjective: Weighted combination of multiple objectives

Search backends:
    - Optuna: TPE, CMA-ES, random search with pruning
    - W&B Sweeps: Bayesian, grid, random search

Pre-configured sweeps:
    - configs/sweeps/bc_sweep.yaml: BC hyperparameters
    - configs/sweeps/architecture_sweep.yaml: CNN vs Transformer
    - configs/sweeps/reward_sweep.yaml: Reward weight tuning

IMPORTANT:
    - Tuning is only meaningful with a REAL game engine (mjx)
    - Mock engine tuning optimizes for the mock, not Mahjong skill
    - Reward sweep is expensive (~200 GPU-hours) but most valuable
    - BC sweep is cheap (~15 GPU-hours) and a good starting point

Usage:
    from src.tuning import SweepManager, SweepConfig, BCObjective

    objective = BCObjective(data_dir="data/processed/")
    config = SweepConfig(
        backend="optuna",
        objective=objective,
        search_space={
            "lr": {"type": "loguniform", "min": 1e-5, "max": 1e-2},
            "batch_size": {"type": "choice", "values": [128, 256, 512]},
        },
        num_trials=30,
    )

    manager = SweepManager(config)
    best_config = manager.run()
"""

from __future__ import annotations

# ==========================================
# Objectives
# ==========================================
from .objectives import (
    BaseObjective,
    ObjectiveResult,
    BCObjective,
    RLObjective,
    MahjongObjective,
    MultiObjective,
)

# ==========================================
# Sweep management
# ==========================================
from .sweep_manager import (
    SweepManager,
    SweepConfig,
    SearchSpace,
)

# ==========================================
# Analysis
# ==========================================
from .analysis import SweepAnalyzer


__all__ = [
    # Objectives
    "BaseObjective",
    "ObjectiveResult",
    "BCObjective",
    "RLObjective",
    "MahjongObjective",
    "MultiObjective",
    # Sweep management
    "SweepManager",
    "SweepConfig",
    "SearchSpace",
    # Analysis
    "SweepAnalyzer",
]