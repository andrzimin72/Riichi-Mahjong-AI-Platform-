"""
src.training — Training orchestration for Riichi Mahjong RL.

This package provides:
    - Behavioral Cloning (BC): Supervised pre-training from expert logs
    - Population-Based Training (PBT): Evolutionary RL training with Ray RLlib
    - CurriculumManager: Progressive difficulty stages
    - LeagueManager: AlphaStar-style multi-agent league training

Training workflow:
    1. BC pre-training:
       python src/training/train_bc.py --data_dir data/processed/

    2. PBT swarm training:
       python src/training/train_rl.py --config_file configs/pbt_config.yaml

Key features:
    - Two architectures: CNN (Conv2D) or Transformer
    - Curriculum learning (tile efficiency → defense → melds → full game → pressure)
    - League training (main agent + exploiters + historical opponents)
    - W&B experiment tracking
    - LLM progress analysis (optional)
    - Distributed training (single-node, multi-node, SLURM, cloud)

IMPORTANT:
    - BC and RL checkpoints are architecture-specific (CNN ≠ Transformer)
    - League training requires a REAL game engine (not MockEngineBridge)
    - The mock engine is for plumbing tests only, not Mahjong skill measurement
"""

from __future__ import annotations

# ==========================================
# Curriculum learning
# ==========================================
from .curriculum import (
    CurriculumManager,
    CurriculumConfig,
    CurriculumStage,
    TransitionCriteria,
    DEFAULT_STAGES,
    create_curriculum_callback,
    apply_curriculum_to_env_config,
)

# ==========================================
# League training
# ==========================================
from .league import (
    LeagueManager,
    LeagueConfig,
    PolicySpec,
    MatchmakingConfig,
    build_league_policies,
)


__all__ = [
    # Curriculum
    "CurriculumManager",
    "CurriculumConfig",
    "CurriculumStage",
    "TransitionCriteria",
    "DEFAULT_STAGES",
    "create_curriculum_callback",
    "apply_curriculum_to_env_config",
    # League
    "LeagueManager",
    "LeagueConfig",
    "PolicySpec",
    "MatchmakingConfig",
    "build_league_policies",
]