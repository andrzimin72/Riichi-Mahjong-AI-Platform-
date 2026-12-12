"""
src.data_pipeline — Data processing for Riichi Mahjong RL training.

This package provides:
    - MJAILogParser: Parses MJAI JSONL logs into NumPy arrays
    - MahjongBCDataset: PyTorch Dataset/DataLoader for BC training
    - Chunk merger: Combines chunked outputs into final arrays
    - RankFilter: Filters games by player rank (dan/kyu level)

Typical workflow:
    1. Place Tenhou MJAI logs in data/raw/
    2. Parse: python src/data_pipeline/mjai_parser.py --input data/raw/ --output data/processed/
    3. Merge: python src/data_pipeline/merge_chunks.py --input data/processed/ --cleanup
    4. Train: python src/training/train_bc.py --data_dir data/processed/

Output format:
    states.npy   -> float32, shape (N, 34, 4, 32)
    actions.npy  -> int64,   shape (N,)
    masks.npy    -> int8,    shape (N, 46)

Key features:
    - Full shanten-based action masking (chi, pon, ron, tsumo, kan, riichi)
    - Multi-player response buffering (handles simultaneous responses)
    - Game context channels (honba, kyotaku, wall, seat, wind)
    - Red five (akadora) tracking
    - Belief state tracking (genbutsu, suji, kabe, riichi danger)
    - Rank-aware filtering (only process high-dan games)
"""

from __future__ import annotations

# ==========================================
# MJAI parser
# ==========================================
from .mjai_parser import (
    MJAILogParser,
    GameState,
    PendingResponse,
    parse_file,
    build_dataset,
    # Tile utilities
    tile_to_id,
    is_red_five,
    red_five_index,
    tile_id_to_red_five_index,
    TILE_MAP,
    # Constants
    NUM_TILE_TYPES,
    NUM_SUIT_TILES,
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
    # Priority
    PRIORITY_RON,
    PRIORITY_PON_KAN,
    PRIORITY_CHI,
    PRIORITY_PASS,
    # Red five indices
    RED_FIVE_MAN,
    RED_FIVE_PIN,
    RED_FIVE_SOU,
)

# ==========================================
# Dataset
# ==========================================
from .dataset import (
    MahjongBCDataset,
    DatasetConfig,
    build_bc_dataloaders,
    ValidationMode,
)

# ==========================================
# Chunk merger
# ==========================================
from .merge_chunks import (
    discover_chunks,
    validate_chunk_matching,
)

# ==========================================
# Rank filter
# ==========================================
from .rank_filter import (
    RankFilter,
    RankConfig,
    GameMetadata,
    # Rank constants
    RANK_SHOSHIN,
    RANK_9KYU,
    RANK_1KYU,
    RANK_SHODAN,
    RANK_NIDAN,
    RANK_SANDAN,
    RANK_YONDAN,
    RANK_GODAN,
    RANK_ROKUDAN,
    RANK_NANADAN,
    RANK_HACHIDAN,
    RANK_KYUDAN,
    RANK_JUDAN,
    RANK_TENHOU,
    # Utilities
    rank_to_string,
    string_to_rank,
    RANK_NAMES,
    RANK_ALIASES,
)


__all__ = [
    # Parser
    "MJAILogParser",
    "GameState",
    "PendingResponse",
    "parse_file",
    "build_dataset",
    "tile_to_id",
    "is_red_five",
    "red_five_index",
    "tile_id_to_red_five_index",
    "TILE_MAP",
    "NUM_TILE_TYPES",
    "NUM_SUIT_TILES",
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
    "PRIORITY_RON",
    "PRIORITY_PON_KAN",
    "PRIORITY_CHI",
    "PRIORITY_PASS",
    "RED_FIVE_MAN",
    "RED_FIVE_PIN",
    "RED_FIVE_SOU",
    # Dataset
    "MahjongBCDataset",
    "DatasetConfig",
    "build_bc_dataloaders",
    "ValidationMode",
    # Merger
    "discover_chunks",
    "validate_chunk_matching",
    # Rank filter
    "RankFilter",
    "RankConfig",
    "GameMetadata",
    "RANK_SHOSHIN",
    "RANK_9KYU",
    "RANK_1KYU",
    "RANK_SHODAN",
    "RANK_NIDAN",
    "RANK_SANDAN",
    "RANK_YONDAN",
    "RANK_GODAN",
    "RANK_ROKUDAN",
    "RANK_NANADAN",
    "RANK_HACHIDAN",
    "RANK_KYUDAN",
    "RANK_JUDAN",
    "RANK_TENHOU",
    "rank_to_string",
    "string_to_rank",
    "RANK_NAMES",
    "RANK_ALIASES",
]