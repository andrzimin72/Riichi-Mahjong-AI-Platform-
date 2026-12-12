"""
policy_visualizer.py

Visualize the AI's policy (action probabilities) overlaid on the board.

Shows:
    - Discard probabilities as color intensity on each tile in hand
    - Special actions (riichi, tsumo, ron, etc.) as labeled badges
    - Pass probability as a separate indicator

Usage:
    from src.visualization import visualize_policy

    # From state tensor + model
    fig = visualize_policy(state_tensor=obs["state"], model=model, action_mask=mask)

    # From state tensor + pre-computed probabilities
    fig = visualize_policy(state_tensor=obs["state"], probabilities=probs, action_mask=mask)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure

from .board_renderer import BoardRenderer
from .tile_renderer import TileRenderer
from .common import SEAT_NAMES

logger = logging.getLogger(__name__)

# Action IDs
ACT_DISCARD_END = 33
ACT_PASS = 34
ACT_RIICHI = 35
ACT_TSUMO = 36
ACT_RON = 37
ACT_CHI = 38
ACT_PON = 39
ACT_DAIMINKAN = 40
ACT_ANKAN = 41
ACT_KAKAN = 42

ACTION_NAMES = {
    ACT_PASS: "Pass",
    ACT_RIICHI: "Riichi",
    ACT_TSUMO: "Tsumo (Win)",
    ACT_RON: "Ron (Win)",
    ACT_CHI: "Chi",
    ACT_PON: "Pon",
    ACT_DAIMINKAN: "Daiminkan",
    ACT_ANKAN: "Ankan",
    ACT_KAKAN: "Kakan",
}


class PolicyVisualizer:
    """
    Visualizes the AI's policy overlaid on the board.
    """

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
        state_tensor: Optional[np.ndarray] = None,
        state_dict: Optional[Dict[str, Any]] = None,
        probabilities: Optional[np.ndarray] = None,
        action_mask: Optional[np.ndarray] = None,
        model: Optional[torch.nn.Module] = None,
        output_path: Optional[Union[str, Path]] = None,
        show: bool = False,
        title: Optional[str] = None,
    ) -> Figure:
        """
        Visualize the policy.

        Args:
            state_tensor: (34, 4, 32) state tensor
            state_dict: Full state dict
            probabilities: (46,) action probabilities (if not provided, run model)
            action_mask: (46,) action mask
            model: PyTorch model (if probabilities not provided)
            output_path: If provided, save figure
            show: If True, display figure
            title: Optional title

        Returns:
            matplotlib Figure
        """
        # Get probabilities
        if probabilities is None:
            if model is None:
                raise ValueError("Must provide either probabilities or model")
            if state_tensor is None:
                raise ValueError("Must provide state_tensor to run model")

            probabilities = self._run_model(model, state_tensor, action_mask)

        # Create figure with two subplots: board + policy chart
        fig = plt.figure(figsize=self.figsize)
        gs = fig.add_gridspec(2, 2, width_ratios=[3, 1], height_ratios=[3, 1])

        # Board (top-left, spanning 2 rows)
        ax_board = fig.add_subplot(gs[:, 0])
        self._render_board_with_policy(ax_board, state_tensor, state_dict, probabilities, action_mask)

        # Policy chart (top-right)
        ax_policy = fig.add_subplot(gs[0, 1])
        self._render_policy_chart(ax_policy, probabilities, action_mask)

        # Special actions (bottom-right)
        ax_special = fig.add_subplot(gs[1, 1])
        self._render_special_actions(ax_special, probabilities, action_mask)

        if title:
            fig.suptitle(title, fontsize=14, fontweight="bold")

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved policy visualization to %s", output_path)

        if show:
            plt.show()

        return fig

    def _run_model(
        self,
        model: torch.nn.Module,
        state_tensor: np.ndarray,
        action_mask: Optional[np.ndarray],
    ) -> np.ndarray:
        """Run the model to get action probabilities."""
        model.eval()

        # Prepare input
        state = torch.tensor(state_tensor, dtype=torch.float32).unsqueeze(0)
        if action_mask is None:
            action_mask = np.ones(46, dtype=np.int8)
        mask = torch.tensor(action_mask, dtype=torch.int8).unsqueeze(0)

        obs = {"state": state, "action_mask": mask}

        with torch.no_grad():
            _, _, probs = model(obs)

        return probs.squeeze(0).cpu().numpy()

    def _render_board_with_policy(
        self,
        ax: plt.Axes,
        state_tensor: Optional[np.ndarray],
        state_dict: Optional[Dict[str, Any]],
        probabilities: np.ndarray,
        action_mask: Optional[np.ndarray],
    ) -> None:
        """Render the board with policy overlay."""
        # First render the board
        if state_dict is not None:
            state_info = self.board_renderer._extract_from_dict(state_dict)
            hand = state_info["ai_hand"]
        elif state_tensor is not None:
            state_info = self.board_renderer._extract_from_tensor(state_tensor)
            hand = state_info["ai_hand"]
        else:
            raise ValueError("Must provide state_tensor or state_dict")

        # Render board components
        self.board_renderer._render_center(ax, state_info)
        self.board_renderer._render_opponents(ax, state_info)
        self.board_renderer._render_discard_rivers(ax, state_info)

        # Render AI's hand with probability overlay
        agent_seat = state_info["agent_seat"]
        y = 1.5
        x_start = 1.0

        # Label
        ax.text(
            x_start,
            y + 1.0,
            f"You ({SEAT_NAMES[agent_seat]})",
            ha="left",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

        # Get discard probabilities
        discard_probs = probabilities[:34] if len(probabilities) >= 34 else np.zeros(34)

        # Map hand tiles to probabilities
        hand_probs = []
        for tile_id in hand:
            prob = discard_probs[tile_id] if tile_id < len(discard_probs) else 0.0
            hand_probs.append(prob)

        # Draw hand with probabilities
        hand_probs_array = np.array(hand_probs) if hand_probs else None
        self.tile_renderer.draw_hand(
            ax, x_start, y, hand,
            probabilities=hand_probs_array,
        )

    def _render_policy_chart(
        self,
        ax: plt.Axes,
        probabilities: np.ndarray,
        action_mask: Optional[np.ndarray],
    ) -> None:
        """Render a bar chart of action probabilities."""
        # Get top 10 actions
        if action_mask is not None:
            legal_indices = np.where(action_mask == 1)[0]
        else:
            legal_indices = np.arange(len(probabilities))

        legal_probs = [(i, probabilities[i]) for i in legal_indices]
        legal_probs.sort(key=lambda x: x[1], reverse=True)
        top_10 = legal_probs[:10]

        if not top_10:
            ax.text(0.5, 0.5, "No legal actions", ha="center", va="center")
            return

        actions = [ACTION_NAMES.get(a, f"Discard {a}") if a >= 34 else f"Discard {a}" for a, _ in top_10]
        probs = [p for _, p in top_10]

        # Horizontal bar chart
        y_pos = np.arange(len(actions))
        ax.barh(y_pos, probs, color="steelblue", alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(actions, fontsize=9)
        ax.set_xlabel("Probability", fontsize=10)
        ax.set_title("Top 10 Actions", fontsize=11, fontweight="bold")
        ax.set_xlim(0, max(probs) * 1.2 if probs else 1)
        ax.invert_yaxis()

        # Add probability labels
        for i, prob in enumerate(probs):
            ax.text(prob + 0.01, i, f"{prob:.1%}", va="center", fontsize=8)

    def _render_special_actions(
        self,
        ax: plt.Axes,
        probabilities: np.ndarray,
        action_mask: Optional[np.ndarray],
    ) -> None:
        """Render special actions (riichi, tsumo, ron, etc.)."""
        special_actions = [
            (ACT_PASS, "Pass"),
            (ACT_RIICHI, "Riichi"),
            (ACT_TSUMO, "Tsumo"),
            (ACT_RON, "Ron"),
            (ACT_CHI, "Chi"),
            (ACT_PON, "Pon"),
        ]

        labels = []
        values = []
        colors = []

        for action_id, name in special_actions:
            if action_mask is not None and action_mask[action_id] == 0:
                continue
            if action_id < len(probabilities):
                labels.append(name)
                values.append(probabilities[action_id])
                colors.append("gray" if action_id == ACT_PASS else "darkred")

        if not labels:
            ax.text(0.5, 0.5, "No special actions", ha="center", va="center")
            return

        # Pie chart
        ax.pie(
            values,
            labels=labels,
            colors=colors,
            autopct=lambda pct: f"{pct:.1%}" if pct > 5 else "",
            startangle=90,
        )
        ax.set_title("Special Actions", fontsize=11, fontweight="bold")


def visualize_policy(
    state_tensor: Optional[np.ndarray] = None,
    state_dict: Optional[Dict[str, Any]] = None,
    probabilities: Optional[np.ndarray] = None,
    action_mask: Optional[np.ndarray] = None,
    model: Optional[torch.nn.Module] = None,
    output_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    title: Optional[str] = None,
) -> Figure:
    """
    Convenience function to visualize policy.

    See PolicyVisualizer.visualize() for details.
    """
    visualizer = PolicyVisualizer()
    return visualizer.visualize(
        state_tensor=state_tensor,
        state_dict=state_dict,
        probabilities=probabilities,
        action_mask=action_mask,
        model=model,
        output_path=output_path,
        show=show,
        title=title,
    )


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing PolicyVisualizer...")
    print("=" * 70)

    # Create mock state
    state_dict = {
        "hands": [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],  # AI (14 tiles)
            [14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26],
            [27, 28, 29, 30, 31, 32, 33, 0, 1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
        ],
        "discards": [[], [0, 1, 2], [3, 4], [5, 6, 7, 8]],
        "melds": [[], [], [], []],
        "dora_indicators": [4],
        "riichi_status": [False, False, False, False],
        "honba": 0,
        "kyotaku": 0,
        "wall_remaining": 60,
        "bakaze": 27,
        "agent_seat": 0,
    }

    # Mock probabilities (uniform with some variation)
    probabilities = np.random.dirichlet(np.ones(46))
    action_mask = np.ones(46, dtype=np.int8)

    # Test 1: Visualize with pre-computed probabilities
    print("\n[1/1] Visualizing policy...")
    fig = visualize_policy(
        state_dict=state_dict,
        probabilities=probabilities,
        action_mask=action_mask,
        output_path="test_policy.png",
        title="Test Policy Visualization",
    )
    print("  ✅ Saved to test_policy.png")
    plt.close(fig)

    print("\n" + "=" * 70)
    print("✅ All policy visualizer tests passed!")
    print("=" * 70)