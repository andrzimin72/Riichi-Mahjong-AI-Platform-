"""
src.visualization — Visualization tools for Mahjong RL.

Provides:
    - BoardRenderer: Render game state as an image
    - PolicyVisualizer: Overlay action probabilities on the board
    - BeliefVisualizer: Visualize defensive reasoning (genbutsu/suji/kabe)
    - ReplayAnimator: Animate game sequences as GIF/video
    - AttentionVisualizer: Visualize Transformer attention weights
    - TileRenderer: Low-level tile drawing utilities
    - plot_training: Standalone script for training curve visualization

All renderers support:
    - State tensors (34x4x32) — partial info (AI's perspective)
    - Full state dicts — complete info (for debugging)
    - Output to PNG/SVG/GIF, display in window, or return matplotlib Figure
"""

from __future__ import annotations

from .board_renderer import BoardRenderer, render_board
from .policy_visualizer import PolicyVisualizer, visualize_policy
from .belief_visualizer import BeliefVisualizer, visualize_belief
from .replay_animator import ReplayAnimator, animate_mock_game
from .attention_visualizer import AttentionVisualizer, visualize_attention
from .tile_renderer import TileRenderer
from .common import (
    TILE_NAMES,
    SUIT_COLORS,
    SEAT_NAMES,
    WIND_NAMES,
)

__all__ = [
    # Board rendering
    "BoardRenderer",
    "render_board",
    # Policy visualization
    "PolicyVisualizer",
    "visualize_policy",
    # Belief visualization
    "BeliefVisualizer",
    "visualize_belief",
    # Replay animation
    "ReplayAnimator",
    "animate_mock_game",
    # Attention visualization
    "AttentionVisualizer",
    "visualize_attention",
    # Utilities
    "TileRenderer",
    "TILE_NAMES",
    "SUIT_COLORS",
    "SEAT_NAMES",
    "WIND_NAMES",
]