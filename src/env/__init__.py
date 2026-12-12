"""
src.env — Environment layer for Riichi Mahjong RL training.

This package provides:
    - MahjongMultiAgentEnv: Gymnasium multi-agent environment
    - EngineBridge: Abstract interface for game engines
    - MockEngineBridge: Mock engine for testing (NOT real Mahjong)
    - MjxEngineBridge: mjx engine bridge (requires mjx installation)
    - MahjongRewardCalculator: 3-layer reward shaping
    - ShantenCalculator: Auto-selecting shanten calculator (Cython > optimized > pure)
    - BeliefTracker: Heuristic defensive reasoning features
    - Opponent modeling: Behavioral features and embeddings

State Tensor: 34 x 4 x 32 channels
    Channels  0-3:   Hand tiles
    Channels  4-7:   Visible discards
    Channels  8-11:  Exposed melds
    Channel   12:    Dora indicators
    Channel   13:    Riichi status
    Channels 14-17:  Response context
    Channels 18-22:  Game context
    Channels 23-25:  Red five tracking
    Channels 26-31:  Belief tracking
"""

from __future__ import annotations

# ==========================================
# Core environment
# ==========================================
from .mahjong_env import MahjongMultiAgentEnv

# ==========================================
# Engine bridges
# ==========================================
from .engine_bridge import (
    # Abstract interface
    EngineBridge,
    # Mock engine (for testing)
    MockEngineBridge,
    # Factory function
    create_engine_bridge,
    # Data structures
    HandResult,
    StepResult,
    # Constants
    NUM_TILE_TYPES,
    NUM_ACTIONS,
    NUM_CHANNELS,
    STATE_SHAPE,
    # Action IDs
    ACT_DISCARD_START,
    ACT_DISCARD_END,
    ACT_PASS,
    ACT_RIICHI,
    ACT_TSUMO,
    ACT_RON,
    ACT_CHI,
    ACT_PON,
    ACT_DAIMINKAN,
    ACT_ANKAN,
    ACT_KAKAN,
    # Tile utilities
    tile_to_id,
    id_to_tile,
    TILE_MAP,
    REVERSE_TILE_MAP,
)

# ==========================================
# Reward shaping
# ==========================================
from .reward_shaping import (
    MahjongRewardCalculator,
    RewardConfig,
)

# ==========================================
# Shanten calculator (auto-selects fastest backend)
# ==========================================
from .shanten import (
    ShantenCalculator,
    calculate_shanten,
    calculate_ukeire,
)

# ==========================================
# Belief tracking
# ==========================================
from .belief_tracker import (
    BeliefTracker,
    NUM_BELIEF_CHANNELS,
    BELIEF_CHANNEL_START,
    SUJI_GROUPS,
)

# ==========================================
# Opponent modeling
# ==========================================
from .opponent_model import (
    OpponentState,
    OpponentFeatureExtractor,
    OpponentEmbedder,
    OpponentContextFusion,
    OPPONENT_FEATURE_DIM,
    NUM_OPPONENTS,
)

# ==========================================
# Lazy import for mjx bridge (optional dependency)
# ==========================================
def _get_mjx_bridge():
    """Lazy import to avoid hard dependency on mjx."""
    from .mjx_bridge import MjxEngineBridge, create_mjx_bridge
    return MjxEngineBridge, create_mjx_bridge


__all__ = [
    # Environment
    "MahjongMultiAgentEnv",
    # Engine bridges
    "EngineBridge",
    "MockEngineBridge",
    "create_engine_bridge",
    "HandResult",
    "StepResult",
    # Constants
    "NUM_TILE_TYPES",
    "NUM_ACTIONS",
    "NUM_CHANNELS",
    "STATE_SHAPE",
    "ACT_DISCARD_START",
    "ACT_DISCARD_END",
    "ACT_PASS",
    "ACT_RIICHI",
    "ACT_TSUMO",
    "ACT_RON",
    "ACT_CHI",
    "ACT_PON",
    "ACT_DAIMINKAN",
    "ACT_ANKAN",
    "ACT_KAKAN",
    # Tile utilities
    "tile_to_id",
    "id_to_tile",
    "TILE_MAP",
    "REVERSE_TILE_MAP",
    # Reward shaping
    "MahjongRewardCalculator",
    "RewardConfig",
    # Shanten
    "ShantenCalculator",
    "calculate_shanten",
    "calculate_ukeire",
    # Belief tracking
    "BeliefTracker",
    "NUM_BELIEF_CHANNELS",
    "BELIEF_CHANNEL_START",
    "SUJI_GROUPS",
    # Opponent modeling
    "OpponentState",
    "OpponentFeatureExtractor",
    "OpponentEmbedder",
    "OpponentContextFusion",
    "OPPONENT_FEATURE_DIM",
    "NUM_OPPONENTS",
]