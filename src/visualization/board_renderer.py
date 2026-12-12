"""
board_renderer.py

Render a Mahjong game state as an image.

Supports two input modes:
    1. State tensor (34x4x32) — AI's perspective, partial info
    2. Full state dict — complete info (all players, per-player discards, etc.)

Usage:
    from src.visualization import render_board

    # From state tensor
    fig = render_board(state_tensor=obs["state"])
    fig.savefig("board.png")

    # From full state dict
    state_dict = {
        "hands": [[0, 1, 2, ...], [...], [...], [...]],
        "discards": [[4, 13, ...], [...], [...], [...]],
        "melds": [[], [...], [], []],
        "dora_indicators": [4],
        "riichi_status": [False, True, False, False],
        "honba": 2,
        "kyotaku": 1,
        "wall_remaining": 45,
        "bakaze": 27,
        "agent_seat": 0,
    }
    fig = render_board(state_dict=state_dict)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .tile_renderer import TileRenderer
from .common import SEAT_NAMES, WIND_NAMES

logger = logging.getLogger(__name__)


class BoardRenderer:
    """
    Renders a Mahjong board state as a matplotlib figure.
    """

    def __init__(
        self,
        figsize: tuple[float, float] = (14, 10),
        show_opponent_hands: bool = False,
    ):
        """
        Args:
            figsize: Figure size in inches (width, height)
            show_opponent_hands: If True, show opponent hands (for debugging)
        """
        self.figsize = figsize
        self.show_opponent_hands = show_opponent_hands
        self.tile_renderer = TileRenderer()

    def render(
        self,
        state_tensor: Optional[np.ndarray] = None,
        state_dict: Optional[Dict[str, Any]] = None,
        output_path: Optional[Union[str, Path]] = None,
        show: bool = False,
        title: Optional[str] = None,
    ) -> Figure:
        """
        Render the board state.

        Args:
            state_tensor: (34, 4, 32) state tensor (AI's perspective)
            state_dict: Full state dict (all players, per-player info)
            output_path: If provided, save figure to this path
            show: If True, display the figure
            title: Optional title for the figure

        Returns:
            matplotlib Figure
        """
        if state_tensor is None and state_dict is None:
            raise ValueError("Must provide either state_tensor or state_dict")

        fig, ax = plt.subplots(figsize=self.figsize)
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 10)
        ax.axis("off")

        # Extract state info
        if state_dict is not None:
            state_info = self._extract_from_dict(state_dict)
        else:
            state_info = self._extract_from_tensor(state_tensor)

        # Render components
        self._render_center(ax, state_info)
        self._render_ai_hand(ax, state_info)
        self._render_opponents(ax, state_info)
        self._render_discard_rivers(ax, state_info)

        # Title
        if title:
            ax.set_title(title, fontsize=14, fontweight="bold", pad=20)

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved board to %s", output_path)

        if show:
            plt.show()

        return fig

    def _extract_from_tensor(self, tensor: np.ndarray) -> Dict[str, Any]:
        """Extract state info from a state tensor."""
        info: Dict[str, Any] = {
            "ai_hand": [],
            "ai_discards": [],
            "opponent_hands": [[], [], []],
            "opponent_discards": [[], [], []],
            "opponent_melds": [[], [], []],
            "dora_indicators": [],
            "riichi_status": [False, False, False, False],
            "honba": 0,
            "kyotaku": 0,
            "wall_remaining": 70,
            "bakaze": 27,
            "agent_seat": 0,
        }

        # AI's hand (channels 0-3)
        for tile_id in range(34):
            count = int(tensor[tile_id, :, 0:4].sum())
            info["ai_hand"].extend([tile_id] * count)

        # Aggregate discards (channels 4-7)
        for tile_id in range(34):
            count = int(tensor[tile_id, :, 4:8].sum())
            info["ai_discards"].extend([tile_id] * count)

        # Dora indicators (channel 12)
        for tile_id in range(34):
            count = int(tensor[tile_id, :, 12].sum())
            info["dora_indicators"].extend([tile_id] * count)

        # Riichi status (channel 13)
        if tensor[0, 0, 13] > 0.5:
            info["riichi_status"] = [True, True, True, True]  # Can't distinguish

        # Game context (channels 18-22)
        info["honba"] = int(round(tensor[0, 0, 18] * 5))
        info["kyotaku"] = int(round(tensor[0, 0, 19] * 5))
        info["wall_remaining"] = int(round(tensor[0, 0, 20] * 70))
        info["agent_seat"] = int(round(tensor[0, 0, 21] * 3))
        info["bakaze"] = 28 if tensor[0, 0, 22] > 0.5 else 27

        return info

    def _extract_from_dict(self, state_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Extract state info from a full state dict."""
        info = {
            "ai_hand": state_dict.get("hands", [[]])[state_dict.get("agent_seat", 0)],
            "ai_discards": state_dict.get("discards", [[]])[state_dict.get("agent_seat", 0)],
            "opponent_hands": [],
            "opponent_discards": [],
            "opponent_melds": [],
            "dora_indicators": state_dict.get("dora_indicators", []),
            "riichi_status": state_dict.get("riichi_status", [False] * 4),
            "honba": state_dict.get("honba", 0),
            "kyotaku": state_dict.get("kyotaku", 0),
            "wall_remaining": state_dict.get("wall_remaining", 70),
            "bakaze": state_dict.get("bakaze", 27),
            "agent_seat": state_dict.get("agent_seat", 0),
        }

        # Extract opponent info
        agent_seat = info["agent_seat"]
        hands = state_dict.get("hands", [[] for _ in range(4)])
        discards = state_dict.get("discards", [[] for _ in range(4)])
        melds = state_dict.get("melds", [[] for _ in range(4)])

        for i in range(4):
            if i != agent_seat:
                info["opponent_hands"].append(hands[i])
                info["opponent_discards"].append(discards[i])
                info["opponent_melds"].append(melds[i])

        return info

    def _render_center(self, ax: plt.Axes, info: Dict[str, Any]) -> None:
        """Render the center area (wall, dora, honba, kyotaku)."""
        # Center box
        center_x, center_y = 5, 4
        center_w, center_h = 4, 2

        rect = plt.Rectangle(
            (center_x, center_y),
            center_w,
            center_h,
            facecolor="#F5F5F5",
            edgecolor="black",
            linewidth=2,
        )
        ax.add_patch(rect)

        # Wall remaining
        ax.text(
            center_x + center_w / 2,
            center_y + center_h - 0.3,
            f"Wall: {info['wall_remaining']}/70",
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
        )

        # Dora indicators
        if info["dora_indicators"]:
            ax.text(
                center_x + 0.2,
                center_y + center_h - 0.8,
                "Dora:",
                ha="left",
                va="top",
                fontsize=10,
            )
            x = center_x + 0.8
            for dora in info["dora_indicators"][:5]:  # Limit to 5
                self.tile_renderer.draw_tile(ax, x, center_y + center_h - 1.3, dora)
                x += 0.65

        # Honba and kyotaku
        ax.text(
            center_x + 0.2,
            center_y + 0.6,
            f"Honba: {info['honba']}",
            ha="left",
            va="bottom",
            fontsize=10,
        )
        ax.text(
            center_x + center_w - 0.2,
            center_y + 0.6,
            f"Kyotaku: {info['kyotaku']}",
            ha="right",
            va="bottom",
            fontsize=10,
        )

        # Round wind
        round_name = WIND_NAMES.get(info["bakaze"], "Unknown")
        ax.text(
            center_x + center_w / 2,
            center_y + 0.2,
            round_name,
            ha="center",
            va="bottom",
            fontsize=10,
            style="italic",
        )

    def _render_ai_hand(self, ax: plt.Axes, info: Dict[str, Any]) -> None:
        """Render the AI's hand at the bottom."""
        y = 1.5
        x_start = 1.0

        # Label
        ax.text(
            x_start,
            y + 1.0,
            f"You ({SEAT_NAMES[info['agent_seat']]})",
            ha="left",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

        # Riichi indicator
        if info["riichi_status"][info["agent_seat"]]:
            ax.text(
                x_start + 4,
                y + 1.0,
                "🀄 RIICHI",
                ha="left",
                va="bottom",
                fontsize=12,
                color="red",
                fontweight="bold",
            )

        # Hand tiles
        self.tile_renderer.draw_hand(ax, x_start, y, info["ai_hand"])

    def _render_opponents(self, ax: plt.Axes, info: Dict[str, Any]) -> None:
        """Render opponent areas."""
        agent_seat = info["agent_seat"]

        # Top: toimen (across)
        if len(info["opponent_hands"]) >= 2:
            toimen_idx = (agent_seat + 2) % 4
            self._render_opponent(
                ax, 5, 8.5, toimen_idx, info, orientation="horizontal"
            )

        # Left: kamicha (previous player)
        if len(info["opponent_hands"]) >= 3:
            kamicha_idx = (agent_seat + 3) % 4
            self._render_opponent(
                ax, 0.5, 5, kamicha_idx, info, orientation="vertical"
            )

        # Right: shimocha (next player)
        if len(info["opponent_hands"]) >= 1:
            shimocha_idx = (agent_seat + 1) % 4
            self._render_opponent(
                ax, 12, 5, shimocha_idx, info, orientation="vertical"
            )

    def _render_opponent(
        self,
        ax: plt.Axes,
        x: float,
        y: float,
        seat_idx: int,
        info: Dict[str, Any],
        orientation: str = "horizontal",
    ) -> None:
        """Render a single opponent's area."""
        # Find opponent index in our lists
        agent_seat = info["agent_seat"]
        opp_idx = None
        for i, opp_seat in enumerate([(agent_seat + i) % 4 for i in range(1, 4)]):
            if opp_seat == seat_idx:
                opp_idx = i
                break

        if opp_idx is None:
            return

        # Label
        label = f"{SEAT_NAMES[seat_idx]}"
        if info["riichi_status"][seat_idx]:
            label += " 🀄"

        ax.text(
            x,
            y + 0.8,
            label,
            ha="left" if orientation == "horizontal" else "center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

        # Hand (hidden or shown)
        hand = info["opponent_hands"][opp_idx]
        if self.show_opponent_hands:
            if orientation == "horizontal":
                self.tile_renderer.draw_hand(ax, x, y, hand)
            else:
                # Vertical layout
                for i, tile_id in enumerate(hand):
                    self.tile_renderer.draw_tile(ax, x, y - i * 0.85, tile_id)
        else:
            # Show tile backs
            if orientation == "horizontal":
                for i in range(min(len(hand), 13)):
                    self.tile_renderer.draw_tile_back(ax, x + i * 0.65, y)
            else:
                for i in range(min(len(hand), 13)):
                    self.tile_renderer.draw_tile_back(ax, x, y - i * 0.85)

    def _render_discard_rivers(self, ax: plt.Axes, info: Dict[str, Any]) -> None:
        """Render discard rivers for all players."""
        agent_seat = info["agent_seat"]

        # AI's discards (bottom-right)
        if info["ai_discards"]:
            self.tile_renderer.draw_discard_river(
                ax, 9, 2.5, info["ai_discards"], max_per_row=8
            )

        # Opponent discards
        for i, discards in enumerate(info["opponent_discards"]):
            if not discards:
                continue

            opp_seat = (agent_seat + i + 1) % 4

            if opp_seat == (agent_seat + 2) % 4:  # Toimen (top)
                self.tile_renderer.draw_discard_river(
                    ax, 5, 7.5, discards, max_per_row=8
                )
            elif opp_seat == (agent_seat + 3) % 4:  # Kamicha (left)
                self.tile_renderer.draw_discard_river(
                    ax, 1.5, 4.5, discards, max_per_row=6, scale=0.6
                )
            elif opp_seat == (agent_seat + 1) % 4:  # Shimocha (right)
                self.tile_renderer.draw_discard_river(
                    ax, 11, 4.5, discards, max_per_row=6, scale=0.6
                )


def render_board(
    state_tensor: Optional[np.ndarray] = None,
    state_dict: Optional[Dict[str, Any]] = None,
    output_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    title: Optional[str] = None,
    show_opponent_hands: bool = False,
) -> Figure:
    """
    Convenience function to render a board state.

    Args:
        state_tensor: (34, 4, 32) state tensor
        state_dict: Full state dict
        output_path: If provided, save figure to this path
        show: If True, display the figure
        title: Optional title
        show_opponent_hands: If True, show opponent hands (debug mode)

    Returns:
        matplotlib Figure
    """
    renderer = BoardRenderer(show_opponent_hands=show_opponent_hands)
    return renderer.render(
        state_tensor=state_tensor,
        state_dict=state_dict,
        output_path=output_path,
        show=show,
        title=title,
    )


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing BoardRenderer...")
    print("=" * 70)

    # Test 1: Render from state dict (full info)
    print("\n[1/2] Rendering from state dict...")
    state_dict = {
        "hands": [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],  # AI
            [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25],
            [26, 27, 28, 29, 30, 31, 32, 33, 0, 1, 2, 3, 4],
            [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
        ],
        "discards": [
            [4, 13, 22],  # AI discards
            [0, 1, 2, 3, 5, 6, 7, 8, 9],
            [10, 11, 12, 14, 15],
            [16, 17, 18, 19, 20, 21, 23, 24, 25, 26],
        ],
        "melds": [[], [[9, 10, 11]], [], []],
        "dora_indicators": [4, 13],
        "riichi_status": [False, True, False, False],
        "honba": 2,
        "kyotaku": 1,
        "wall_remaining": 45,
        "bakaze": 27,
        "agent_seat": 0,
    }

    fig = render_board(
        state_dict=state_dict,
        output_path="test_board_dict.png",
        title="Test Board (from state dict)",
        show_opponent_hands=True,
    )
    print("  ✅ Saved to test_board_dict.png")
    plt.close(fig)

    # Test 2: Render from state tensor (partial info)
    print("\n[2/2] Rendering from state tensor...")
    state_tensor = np.zeros((34, 4, 32), dtype=np.float32)

    # AI's hand
    for tile_id in [0, 1, 2, 3, 4, 5, 6, 7, 8]:
        state_tensor[tile_id, 0, 0] = 1.0

    # Some discards
    state_tensor[4, 0, 4] = 1.0
    state_tensor[13, 0, 4] = 1.0

    # Dora
    state_tensor[4, 0, 12] = 1.0

    # Game context
    state_tensor[:, :, 18] = 0.4  # honba = 2
    state_tensor[:, :, 19] = 0.2  # kyotaku = 1
    state_tensor[:, :, 20] = 0.64  # wall = 45
    state_tensor[:, :, 21] = 0.0  # seat = 0
    state_tensor[:, :, 22] = 0.0  # East round

    fig = render_board(
        state_tensor=state_tensor,
        output_path="test_board_tensor.png",
        title="Test Board (from state tensor)",
    )
    print("  ✅ Saved to test_board_tensor.png")
    plt.close(fig)

    print("\n" + "=" * 70)
    print("✅ All board renderer tests passed!")
    print("=" * 70)