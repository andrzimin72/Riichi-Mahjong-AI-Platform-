"""
belief_visualizer.py

Visualize the AI's belief state (defensive reasoning) overlaid on the board.

Shows:
    - Genbutsu (100% safe tiles) in GREEN
    - Suji-safe tiles in BLUE
    - Kabe-safe tiles in ORANGE
    - Dangerous tiles (riichi wait) in RED
    - Remaining tile probabilities as tile opacity

This helps understand WHY the AI considers certain tiles safe or dangerous,
making the defensive reasoning transparent.

Usage:
    from src.visualization import BeliefVisualizer
    from src.env.belief_tracker import BeliefTracker

    tracker = BeliefTracker()
    tracker.record_discard(1, 4)  # Opponent discards 5m
    tracker.record_riichi(1)      # Opponent declares riichi
    tracker.update_features(ai_hand, agent_seat=0)

    visualizer = BeliefVisualizer()
    fig = visualizer.visualize(state_dict=state_dict, tracker=tracker)
    fig.savefig("belief.png")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .board_renderer import BoardRenderer
from .tile_renderer import TileRenderer
from .common import SEAT_NAMES

logger = logging.getLogger(__name__)


class BeliefVisualizer:
    """
    Visualizes belief state (defensive reasoning) on the board.
    """

    # Color scheme for belief features
    COLORS = {
        "genbutsu": "#4CAF50",      # Green — 100% safe
        "suji": "#2196F3",          # Blue — suji-safe
        "kabe": "#FF9800",          # Orange — kabe-safe
        "danger": "#F44336",        # Red — dangerous
        "neutral": "#9E9E9E",       # Gray — no info
    }

    def __init__(
        self,
        figsize: tuple[float, float] = (16, 10),
        show_opponent_hands: bool = False,
    ):
        self.figsize = figsize
        self.board_renderer = BoardRenderer(
            figsize=(14, 10),
            show_opponent_hands=show_opponent_hands,
        )
        self.tile_renderer = TileRenderer()

    def visualize(
        self,
        state_dict: Optional[Dict[str, Any]] = None,
        state_tensor: Optional[np.ndarray] = None,
        belief_features: Optional[np.ndarray] = None,
        tracker: Optional[Any] = None,
        output_path: Optional[Union[str, Path]] = None,
        show: bool = False,
        title: Optional[str] = None,
    ) -> Figure:
        """
        Visualize belief state.

        Args:
            state_dict: Full state dict
            state_tensor: (34, 4, 32) state tensor
            belief_features: (34, 6) belief features from BeliefTracker
            tracker: BeliefTracker instance (alternative to belief_features)
            output_path: If provided, save figure
            show: If True, display figure
            title: Optional title

        Returns:
            matplotlib Figure
        """
        # Get belief features
        if belief_features is None:
            if tracker is None:
                raise ValueError("Must provide belief_features or tracker")
            belief_features = tracker.get_features()

        # Create figure with board + legend
        fig = plt.figure(figsize=self.figsize)
        gs = fig.add_gridspec(2, 2, width_ratios=[3, 1], height_ratios=[3, 1])

        # Board (top-left, spanning 2 rows)
        ax_board = fig.add_subplot(gs[:, 0])
        self._render_board_with_belief(ax_board, state_dict, state_tensor, belief_features)

        # Legend (top-right)
        ax_legend = fig.add_subplot(gs[0, 1])
        self._render_legend(ax_legend)

        # Tile safety summary (bottom-right)
        ax_summary = fig.add_subplot(gs[1, 1])
        self._render_safety_summary(ax_summary, belief_features)

        if title:
            fig.suptitle(title, fontsize=14, fontweight="bold")

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved belief visualization to %s", output_path)

        if show:
            plt.show()

        return fig

    def _render_board_with_belief(
        self,
        ax: plt.Axes,
        state_dict: Optional[Dict[str, Any]],
        state_tensor: Optional[np.ndarray],
        belief_features: np.ndarray,
    ) -> None:
        """Render board with belief overlays."""
        # Extract state info
        if state_dict is not None:
            state_info = self.board_renderer._extract_from_dict(state_dict)
        elif state_tensor is not None:
            state_info = self.board_renderer._extract_from_tensor(state_tensor)
        else:
            raise ValueError("Must provide state_dict or state_tensor")

        # Render board components
        self.board_renderer._render_center(ax, state_info)
        self.board_renderer._render_opponents(ax, state_info)
        self.board_renderer._render_discard_rivers(ax, state_info)

        # Render AI's hand with belief overlays
        agent_seat = state_info["agent_seat"]
        y = 1.5
        x_start = 1.0

        ax.text(
            x_start,
            y + 1.0,
            f"You ({SEAT_NAMES[agent_seat]})",
            ha="left",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

        # Draw hand tiles with belief overlays
        hand = state_info["ai_hand"]
        for i, tile_id in enumerate(hand):
            x = x_start + i * 0.65

            # Draw tile
            self.tile_renderer.draw_tile(ax, x, y, tile_id)

            # Overlay belief
            overlay = self._get_belief_overlay(tile_id, belief_features)
            if overlay:
                color, label = overlay
                rect = patches.Rectangle(
                    (x - 0.05, y - 0.05),
                    0.7,
                    0.9,
                    facecolor=color,
                    alpha=0.3,
                    edgecolor=color,
                    linewidth=2,
                )
                ax.add_patch(rect)

                # Label
                ax.text(
                    x + 0.3,
                    y + 0.95,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color=color,
                    fontweight="bold",
                )

        # Draw discard river with belief overlays
        if state_info["ai_discards"]:
            self._render_discards_with_belief(ax, state_info["ai_discards"], belief_features, 9, 2.5)

    def _get_belief_overlay(self, tile_id: int, belief_features: np.ndarray) -> Optional[tuple[str, str]]:
        """
        Get the belief overlay for a tile.

        Returns (color, label) or None if no strong belief.
        """
        if tile_id >= len(belief_features):
            return None

        features = belief_features[tile_id]
        genbutsu = features[2] if len(features) > 2 else 0
        suji = features[3] if len(features) > 3 else 0
        kabe = features[4] if len(features) > 4 else 0
        danger = features[5] if len(features) > 5 else 0

        # Priority: genbutsu > danger > suji > kabe
        if genbutsu > 0.8:
            return (self.COLORS["genbutsu"], "SAFE")
        elif danger > 0.4:
            return (self.COLORS["danger"], "DANGER")
        elif suji > 0.3:
            return (self.COLORS["suji"], "suji")
        elif kabe > 0.3:
            return (self.COLORS["kabe"], "kabe")

        return None

    def _render_discards_with_belief(
        self,
        ax: plt.Axes,
        discards: list[int],
        belief_features: np.ndarray,
        x_start: float,
        y_start: float,
    ) -> None:
        """Render discard river with belief overlays."""
        max_per_row = 8
        scale = 0.7

        old_width = self.tile_renderer.tile_width
        old_height = self.tile_renderer.tile_height
        old_font = self.tile_renderer.font_size

        self.tile_renderer.tile_width *= scale
        self.tile_renderer.tile_height *= scale
        self.tile_renderer.font_size = int(self.tile_renderer.font_size * scale)

        for i, tile_id in enumerate(discards):
            row = i // max_per_row
            col = i % max_per_row
            x = x_start + col * (self.tile_renderer.tile_width + 0.03)
            y = y_start - row * (self.tile_renderer.tile_height + 0.03)

            self.tile_renderer.draw_tile(ax, x, y, tile_id)

            # Overlay belief
            overlay = self._get_belief_overlay(tile_id, belief_features)
            if overlay:
                color, _ = overlay
                rect = patches.Rectangle(
                    (x - 0.03, y - 0.03),
                    self.tile_renderer.tile_width + 0.06,
                    self.tile_renderer.tile_height + 0.06,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=2,
                )
                ax.add_patch(rect)

        self.tile_renderer.tile_width = old_width
        self.tile_renderer.tile_height = old_height
        self.tile_renderer.font_size = old_font

    def _render_legend(self, ax: plt.Axes) -> None:
        """Render color legend."""
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.text(0.5, 0.95, "Belief State Legend", ha="center", va="top",
                fontsize=12, fontweight="bold")

        legend_items = [
            ("Genbutsu (100% safe)", self.COLORS["genbutsu"]),
            ("Suji-safe", self.COLORS["suji"]),
            ("Kabe-safe", self.COLORS["kabe"]),
            ("Dangerous", self.COLORS["danger"]),
        ]

        y = 0.8
        for label, color in legend_items:
            rect = patches.Rectangle((0.1, y - 0.05), 0.15, 0.08,
                                     facecolor=color, alpha=0.5, edgecolor=color)
            ax.add_patch(rect)
            ax.text(0.3, y, label, ha="left", va="center", fontsize=10)
            y -= 0.15

    def _render_safety_summary(self, ax: plt.Axes, belief_features: np.ndarray) -> None:
        """Render summary of safe/dangerous tiles."""
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.text(0.5, 0.95, "Tile Safety Summary", ha="center", va="top",
                fontsize=12, fontweight="bold")

        # Count tiles by category
        genbutsu_count = 0
        suji_count = 0
        kabe_count = 0
        danger_count = 0

        for tile_id in range(34):
            if tile_id >= len(belief_features):
                continue
            features = belief_features[tile_id]
            genbutsu = features[2] if len(features) > 2 else 0
            suji = features[3] if len(features) > 3 else 0
            kabe = features[4] if len(features) > 4 else 0
            danger = features[5] if len(features) > 5 else 0

            if genbutsu > 0.8:
                genbutsu_count += 1
            elif danger > 0.4:
                danger_count += 1
            elif suji > 0.3:
                suji_count += 1
            elif kabe > 0.3:
                kabe_count += 1

        y = 0.8
        ax.text(0.1, y, f"Genbutsu (safe):", ha="left", va="center", fontsize=10)
        ax.text(0.9, y, f"{genbutsu_count}", ha="right", va="center", fontsize=10,
                color=self.COLORS["genbutsu"], fontweight="bold")
        y -= 0.15

        ax.text(0.1, y, f"Suji-safe:", ha="left", va="center", fontsize=10)
        ax.text(0.9, y, f"{suji_count}", ha="right", va="center", fontsize=10,
                color=self.COLORS["suji"], fontweight="bold")
        y -= 0.15

        ax.text(0.1, y, f"Kabe-safe:", ha="left", va="center", fontsize=10)
        ax.text(0.9, y, f"{kabe_count}", ha="right", va="center", fontsize=10,
                color=self.COLORS["kabe"], fontweight="bold")
        y -= 0.15

        ax.text(0.1, y, f"Dangerous:", ha="left", va="center", fontsize=10)
        ax.text(0.9, y, f"{danger_count}", ha="right", va="center", fontsize=10,
                color=self.COLORS["danger"], fontweight="bold")


def visualize_belief(
    state_dict: Optional[Dict[str, Any]] = None,
    state_tensor: Optional[np.ndarray] = None,
    belief_features: Optional[np.ndarray] = None,
    tracker: Optional[Any] = None,
    output_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    title: Optional[str] = None,
) -> Figure:
    """
    Convenience function to visualize belief state.

    See BeliefVisualizer.visualize() for details.
    """
    visualizer = BeliefVisualizer()
    return visualizer.visualize(
        state_dict=state_dict,
        state_tensor=state_tensor,
        belief_features=belief_features,
        tracker=tracker,
        output_path=output_path,
        show=show,
        title=title,
    )


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing BeliefVisualizer...")
    print("=" * 70)

    from src.env.belief_tracker import BeliefTracker

    # Create a belief tracker with some state
    tracker = BeliefTracker()
    tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[4])

    # Simulate some discards
    tracker.record_discard(1, 4)  # 5m
    tracker.record_discard(1, 13)  # 5p
    tracker.record_riichi(1)
    tracker.record_discard(1, 5)  # 6m (genbutsu after riichi)

    # Simulate all 5m visible (kabe)
    for _ in range(3):
        tracker.record_discard(2, 4)

    tracker.update_features(own_hand=[0, 1, 2, 3, 4, 5, 6, 7, 8], self_seat=0)

    # Create state dict
    state_dict = {
        "hands": [
            [0, 1, 2, 3, 4, 5, 6, 7, 8],
            [9, 10, 11, 12, 13, 14, 15, 16, 17],
            [18, 19, 20, 21, 22, 23, 24, 25, 26],
            [27, 28, 29, 30, 31, 32, 33, 0, 1],
        ],
        "discards": [
            [],
            [4, 13, 5],
            [4, 4, 4],
            [0, 1, 2],
        ],
        "melds": [[], [], [], []],
        "dora_indicators": [4],
        "riichi_status": [False, True, False, False],
        "honba": 0,
        "kyotaku": 1,
        "wall_remaining": 50,
        "bakaze": 27,
        "agent_seat": 0,
    }

    # Test 1: Visualize with tracker
    print("\n[1/2] Visualizing belief state with tracker...")
    fig = visualize_belief(
        state_dict=state_dict,
        tracker=tracker,
        output_path="test_belief_tracker.png",
        title="Belief State (from tracker)",
    )
    plt.close(fig)
    print("  ✅ Saved to test_belief_tracker.png")

    # Test 2: Visualize with belief features
    print("\n[2/2] Visualizing belief state with features...")
    belief_features = tracker.get_features()
    fig = visualize_belief(
        state_dict=state_dict,
        belief_features=belief_features,
        output_path="test_belief_features.png",
        title="Belief State (from features)",
    )
    plt.close(fig)
    print("  ✅ Saved to test_belief_features.png")

    print("\n" + "=" * 70)
    print("✅ All belief visualizer tests passed!")
    print("=" * 70)