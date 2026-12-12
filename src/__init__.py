"""
src — Mahjong RL Project

A reinforcement learning system for Riichi Mahjong, featuring:
    - Behavioral Cloning (BC) from expert game logs
    - Population-Based Training (PBT) with Ray RLlib
    - Two neural architectures: CNN (Conv2D) and Transformer
    - Curriculum learning, league training, opponent modeling
    - Belief state tracking for defensive reasoning
    - LLM Strategic Director (Mistral Small 3.x) for analysis
    - Comprehensive evaluation with Tenhou PT estimation
    - W&B experiment tracking and hyperparameter sweeps
    - Distributed training infrastructure

Key entry points:
    - src.env.MahjongMultiAgentEnv     # Gymnasium environment
    - src.training.train_bc            # Behavioral Cloning training
    - src.training.train_rl            # PBT swarm training
    - evaluation.evaluate              # Evaluation runner

State Tensor: 34 x 4 x 32 channels
Action Space: 46 discrete actions
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "Sara"
__license__ = "MIT"

# Expose key subpackages for convenient access
from . import env
from . import models
from . import data_pipeline
from . import training
from . import evaluation
from . import utils

# Optional subpackages (may have heavy dependencies)
try:
    from . import llm_director
except ImportError:
    llm_director = None  # type: ignore

try:
    from . import tuning
except ImportError:
    tuning = None  # type: ignore


__all__ = [
    "__version__",
    "__author__",
    "__license__",
    "env",
    "models",
    "data_pipeline",
    "training",
    "evaluation",
    "utils",
    "llm_director",
    "tuning",
]