"""
src.models — Neural network models for Riichi Mahjong.

This package provides:
    - MahjongActorCritic: CNN-based Actor-Critic (Conv2D backbone)
    - MahjongTransformerModel: Transformer-based Actor-Critic
    - MahjongRLlibModel: RLlib wrapper supporting both architectures

Both architectures support:
    - 34 x 4 x 32 state tensors
    - 46-action discrete action space
    - Action masking for illegal moves
    - Optional opponent modeling (fuses opponent context)

Architecture selection:
    Set model_config["custom_model_config"]["model_type"] = "cnn" | "transformer"
    when using MahjongRLlibModel.

Weight transfer:
    CNN and Transformer checkpoints are NOT interchangeable. If you switch
    architectures, you must retrain Behavioral Cloning from scratch.
"""

from __future__ import annotations

# ==========================================
# CNN architecture
# ==========================================
from .actor_critic import MahjongActorCritic

# ==========================================
# Transformer architecture
# ==========================================
from .transformer_model import (
    MahjongTransformerModel,
    TileEmbedding,
    ChannelAwarePool,
    CHANNEL_GROUPS,
)

# ==========================================
# RLlib wrapper (supports both architectures)
# ==========================================
from .rllib_model import MahjongRLlibModel

# ==========================================
# Opponent modeling (re-exported for convenience)
# ==========================================
from .opponent_model import (
    OpponentEmbedder,
    OpponentContextFusion,
    OPPONENT_FEATURE_DIM,
    NUM_OPPONENTS,
)


__all__ = [
    # CNN
    "MahjongActorCritic",
    # Transformer
    "MahjongTransformerModel",
    "TileEmbedding",
    "ChannelAwarePool",
    "CHANNEL_GROUPS",
    # RLlib wrapper
    "MahjongRLlibModel",
    # Opponent modeling
    "OpponentEmbedder",
    "OpponentContextFusion",
    "OPPONENT_FEATURE_DIM",
    "NUM_OPPONENTS",
]