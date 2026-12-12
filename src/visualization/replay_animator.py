"""
replay_animator.py

Animate a sequence of game states as a GIF or video.

Creates frame-by-frame animations of Mahjong games, showing:
    - Hand changes (draws, discards, melds)
    - Discard river progression
    - Riichi declarations
    - Dora reveals
    - Optional: policy overlays at each step

Data sources:
    - mjx bridge (when working) — real game data
    - Mock engine — for testing the animation pipeline
    - Recorded games — from evaluation runs

Output formats:
    - GIF (animated, works everywhere)
    - MP4 (requires ffmpeg)
    - PNG sequence (for manual compilation)

Usage:
    from src.visualization import ReplayAnimator

    # From list of state dicts
    animator = ReplayAnimator(states=game_states)
    animator.animate(output_path="game.gif", fps=2)

    # From mjx game (when bridge is working)
    # states = record_mjx_game(env)
    # animator = ReplayAnimator(states=states)
    # animator.animate(output_path="game.gif")

IMPORTANT:
    This is most useful AFTER the mjx bridge is working.
    With mock engine data, the animation shows plumbing, not Mahjong.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .board_renderer import BoardRenderer
from .policy_visualizer import PolicyVisualizer

logger = logging.getLogger(__name__)


class ReplayAnimator:
    """
    Animates a sequence of game states.

    Each frame is rendered using BoardRenderer, with optional policy overlay.
    Frames are compiled into an animated GIF or video.
    """

    def __init__(
        self,
        states: List[Dict[str, Any]],
        probabilities: Optional[List[np.ndarray]] = None,
        action_masks: Optional[List[np.ndarray]] = None,
        frame_titles: Optional[List[str]] = None,
        figsize: tuple[float, float] = (14, 10),
    ):
        """
        Args:
            states: List of state dicts (one per frame)
            probabilities: Optional list of action probabilities (one per frame)
            action_masks: Optional list of action masks (one per frame)
            frame_titles: Optional list of titles (one per frame)
            figsize: Figure size in inches
        """
        if not states:
            raise ValueError("Must provide at least one state")

        self.states = states
        self.probabilities = probabilities
        self.action_masks = action_masks
        self.frame_titles = frame_titles or [f"Frame {i+1}" for i in range(len(states))]
        self.figsize = figsize

        # Validate lengths
        n = len(states)
        if probabilities is not None and len(probabilities) != n:
            raise ValueError(f"probabilities length ({len(probabilities)}) != states length ({n})")
        if action_masks is not None and len(action_masks) != n:
            raise ValueError(f"action_masks length ({len(action_masks)}) != states length ({n})")
        if len(self.frame_titles) != n:
            raise ValueError(f"frame_titles length ({len(self.frame_titles)}) != states length ({n})")

        self.board_renderer = BoardRenderer(figsize=figsize)

    def animate(
        self,
        output_path: Union[str, Path],
        fps: int = 2,
        show_policy: bool = False,
        dpi: int = 100,
        show_opponent_hands: bool = False,
    ) -> None:
        """
        Create an animated GIF or video.

        Args:
            output_path: Output file path (.gif or .mp4)
            fps: Frames per second
            show_policy: If True, overlay policy on each frame
            dpi: Resolution
            show_opponent_hands: If True, show opponent hands (debug mode)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("Animating %d frames at %d fps...", len(self.states), fps)

        fig, ax = plt.subplots(figsize=self.figsize)
        self.board_renderer.show_opponent_hands = show_opponent_hands

        def update_frame(frame_idx: int):
            """Render a single frame."""
            ax.clear()
            ax.set_xlim(0, 14)
            ax.set_ylim(0, 10)
            ax.axis("off")

            state = self.states[frame_idx]
            title = self.frame_titles[frame_idx]

            # Extract state info
            state_info = self.board_renderer._extract_from_dict(state)

            # Render board
            self.board_renderer._render_center(ax, state_info)
            self.board_renderer._render_ai_hand(ax, state_info)
            self.board_renderer._render_opponents(ax, state_info)
            self.board_renderer._render_discard_rivers(ax, state_info)

            # Optional: policy overlay
            if show_policy and self.probabilities is not None:
                probs = self.probabilities[frame_idx]
                mask = self.action_masks[frame_idx] if self.action_masks else None
                self._overlay_policy(ax, state_info, probs, mask)

            ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

        # Create animation
        anim = FuncAnimation(
            fig,
            update_frame,
            frames=len(self.states),
            interval=1000 // fps,
            blit=False,
        )

        # Save
        suffix = output_path.suffix.lower()
        if suffix == ".gif":
            writer = PillowWriter(fps=fps)
            anim.save(str(output_path), writer=writer, dpi=dpi)
        elif suffix in (".mp4", ".avi", ".mov"):
            try:
                anim.save(str(output_path), writer="ffmpeg", fps=fps, dpi=dpi)
            except Exception as e:
                logger.error("Failed to save video (ffmpeg required): %s", e)
                raise
        else:
            raise ValueError(f"Unsupported format: {suffix}. Use .gif or .mp4")

        plt.close(fig)
        logger.info("✅ Saved animation to %s (%.2f MB)", output_path, output_path.stat().st_size / 1e6)

    def _overlay_policy(
        self,
        ax: plt.Axes,
        state_info: Dict[str, Any],
        probabilities: np.ndarray,
        action_mask: Optional[np.ndarray],
    ) -> None:
        """Overlay policy probabilities on the board."""
        # Get discard probabilities
        discard_probs = probabilities[:34] if len(probabilities) >= 34 else np.zeros(34)

        # Highlight tiles in hand by probability
        hand = state_info["ai_hand"]
        y = 1.5
        x_start = 1.0

        for i, tile_id in enumerate(hand):
            prob = discard_probs[tile_id] if tile_id < len(discard_probs) else 0.0
            x = x_start + i * 0.65

            # Color based on probability
            if prob > 0.3:
                color = "red"
                alpha = 0.3 + prob * 0.5
            elif prob > 0.1:
                color = "orange"
                alpha = 0.2 + prob * 0.3
            else:
                color = "gray"
                alpha = 0.1

            rect = plt.Rectangle(
                (x - 0.05, y - 0.05),
                0.7,
                0.9,
                facecolor=color,
                alpha=alpha,
                edgecolor="none",
            )
            ax.add_patch(rect)

            # Probability text
            if prob > 0.05:
                ax.text(
                    x + 0.3,
                    y - 0.2,
                    f"{prob:.0%}",
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="darkred",
                )

    def save_frames(self, output_dir: Union[str, Path], prefix: str = "frame") -> List[Path]:
        """
        Save individual frames as PNG files.

        Useful for manual compilation or inspection.

        Args:
            output_dir: Directory to save frames
            prefix: Filename prefix

        Returns:
            List of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_paths = []
        for i, state in enumerate(self.states):
            output_path = output_dir / f"{prefix}_{i:04d}.png"
            title = self.frame_titles[i]

            fig = self.board_renderer.render(
                state_dict=state,
                output_path=output_path,
                title=title,
            )
            plt.close(fig)
            saved_paths.append(output_path)

        logger.info("Saved %d frames to %s", len(saved_paths), output_dir)
        return saved_paths


def record_mock_game(num_turns: int = 20) -> List[Dict[str, Any]]:
    """
    Record a mock game for testing the animator.

    This creates a sequence of state dicts showing a simplified game flow.
    NOT real Mahjong — just for testing the animation pipeline.

    Args:
        num_turns: Number of turns to simulate

    Returns:
        List of state dicts (one per turn)
    """
    states = []

    # Initial state
    state = {
        "hands": [
            list(range(13)),  # AI: 1m-9m, 1p-4p
            list(range(13, 26)),  # Opponent 1
            list(range(26, 34)) + list(range(5)),  # Opponent 2
            list(range(5, 18)),  # Opponent 3
        ],
        "discards": [[], [], [], []],
        "melds": [[], [], [], []],
        "dora_indicators": [4],
        "riichi_status": [False, False, False, False],
        "honba": 0,
        "kyotaku": 0,
        "wall_remaining": 70,
        "bakaze": 27,
        "agent_seat": 0,
    }
    states.append(state.copy())

    # Simulate turns
    rng = np.random.default_rng(42)
    for turn in range(num_turns):
        state = {k: [list(v) if isinstance(v, list) else v for v in state.values()] for k, v in state.items()}

        # AI discards a random tile
        if state["hands"][0]:
            discard_idx = rng.integers(0, len(state["hands"][0]))
            discard = state["hands"][0].pop(discard_idx)
            state["discards"][0].append(discard)

        # Opponents discard
        for i in range(1, 4):
            if state["hands"][i]:
                discard_idx = rng.integers(0, len(state["hands"][i]))
                discard = state["hands"][i].pop(discard_idx)
                state["discards"][i].append(discard)

        # Random riichi
        if turn == num_turns // 2 and rng.random() < 0.3:
            state["riichi_status"][1] = True

        # Update wall
        state["wall_remaining"] = max(0, state["wall_remaining"] - 4)

        states.append(state)

    return states


def animate_mock_game(output_path: str = "mock_game.gif", num_turns: int = 20, fps: int = 2) -> None:
    """
    Convenience function to animate a mock game.

    Args:
        output_path: Output file path
        num_turns: Number of turns to simulate
        fps: Frames per second
    """
    states = record_mock_game(num_turns)
    titles = [f"Turn {i+1}/{len(states)}" for i in range(len(states))]

    animator = ReplayAnimator(states=states, frame_titles=titles)
    animator.animate(output_path=output_path, fps=fps)


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing ReplayAnimator...")
    print("=" * 70)

    # Test 1: Animate mock game
    print("\n[1/2] Animating mock game...")
    animate_mock_game(output_path="test_replay.gif", num_turns=10, fps=2)
    print("  ✅ Saved to test_replay.gif")

    # Test 2: Save individual frames
    print("\n[2/2] Saving individual frames...")
    states = record_mock_game(num_turns=5)
    animator = ReplayAnimator(states=states)
    frames = animator.save_frames("test_frames", prefix="frame")
    print(f"  ✅ Saved {len(frames)} frames to test_frames/")

    print("\n" + "=" * 70)
    print("✅ All replay animator tests passed!")
    print("=" * 70)
    print("\nNOTE: These are mock games, not real Mahjong.")
    print("      For meaningful animations, use the mjx bridge.")