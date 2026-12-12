"""
tile_renderer.py

Low-level tile rendering utilities.

Draws individual Mahjong tiles as matplotlib patches.
"""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .common import tile_id_to_color, tile_id_to_label, is_red_five


class TileRenderer:
    """
    Renders individual Mahjong tiles.

    Each tile is a rounded rectangle with:
        - Background color based on suit
        - Text label in the center
        - Optional red border for red fives
        - Optional probability overlay for policy visualization
    """

    def __init__(
        self,
        tile_width: float = 0.6,
        tile_height: float = 0.8,
        corner_radius: float = 0.05,
        font_size: int = 10,
    ):
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.corner_radius = corner_radius
        self.font_size = font_size

    def draw_tile(
        self,
        ax: plt.Axes,
        x: float,
        y: float,
        tile_id: int,
        is_red: bool = False,
        alpha: float = 1.0,
        probability: Optional[float] = None,
        highlight: bool = False,
    ) -> None:
        """
        Draw a single tile at position (x, y).

        Args:
            ax: Matplotlib axes
            x, y: Bottom-left corner of the tile
            tile_id: Tile ID (0-33)
            is_red: Whether this is a red five
            alpha: Transparency (0-1)
            probability: Optional probability overlay (0-1)
            highlight: Whether to highlight the tile
        """
        # Background color
        bg_color = tile_id_to_color(tile_id)

        # Adjust alpha for probability overlay
        if probability is not None:
            # Blend with red based on probability
            prob_color = plt.cm.RdYlGn_r(probability)
            bg_color = prob_color
            alpha = 0.3 + 0.7 * probability

        # Draw rounded rectangle
        rect = patches.FancyBboxPatch(
            (x, y),
            self.tile_width,
            self.tile_height,
            boxstyle=f"round,pad=0,rounding_size={self.corner_radius}",
            facecolor=bg_color,
            edgecolor="black" if not highlight else "gold",
            linewidth=2 if highlight else 1,
            alpha=alpha,
        )
        ax.add_patch(rect)

        # Red five indicator
        if is_red or (is_red_five(tile_id) and is_red):
            rect_red = patches.FancyBboxPatch(
                (x, y),
                self.tile_width,
                self.tile_height,
                boxstyle=f"round,pad=0,rounding_size={self.corner_radius}",
                facecolor="none",
                edgecolor="red",
                linewidth=2,
                alpha=0.8,
            )
            ax.add_patch(rect_red)

        # Text label
        label = tile_id_to_label(tile_id)
        text_color = "white" if tile_id_to_color(tile_id) in ["#1976D2", "#388E3C", "#2E7D32", "#C62828"] else "black"
        ax.text(
            x + self.tile_width / 2,
            y + self.tile_height / 2,
            label,
            ha="center",
            va="center",
            fontsize=self.font_size,
            fontweight="bold",
            color=text_color,
        )

        # Probability text (if provided)
        if probability is not None:
            ax.text(
                x + self.tile_width / 2,
                y - 0.15,
                f"{probability:.0%}",
                ha="center",
                va="top",
                fontsize=self.font_size - 2,
                color="darkred",
            )

    def draw_tile_back(
        self,
        ax: plt.Axes,
        x: float,
        y: float,
        alpha: float = 1.0,
    ) -> None:
        """Draw the back of a tile (for hidden opponent hands)."""
        rect = patches.FancyBboxPatch(
            (x, y),
            self.tile_width,
            self.tile_height,
            boxstyle=f"round,pad=0,rounding_size={self.corner_radius}",
            facecolor="#424242",
            edgecolor="black",
            linewidth=1,
            alpha=alpha,
        )
        ax.add_patch(rect)

        # Pattern on the back
        ax.text(
            x + self.tile_width / 2,
            y + self.tile_height / 2,
            "?",
            ha="center",
            va="center",
            fontsize=self.font_size,
            color="white",
            alpha=0.5,
        )

    def draw_hand(
        self,
        ax: plt.Axes,
        x_start: float,
        y: float,
        hand: list[int],
        is_hidden: bool = False,
        probabilities: Optional[np.ndarray] = None,
        highlight_tiles: Optional[list[int]] = None,
    ) -> float:
        """
        Draw a hand of tiles horizontally.

        Args:
            ax: Matplotlib axes
            x_start: Starting x position
            y: y position
            hand: List of tile IDs
            is_hidden: Whether to show tile backs
            probabilities: Optional probability for each tile
            highlight_tiles: Optional list of tile IDs to highlight

        Returns:
            x position after the last tile
        """
        x = x_start
        highlight_tiles = highlight_tiles or []

        for i, tile_id in enumerate(hand):
            prob = probabilities[i] if probabilities is not None else None
            highlight = tile_id in highlight_tiles

            if is_hidden:
                self.draw_tile_back(ax, x, y)
            else:
                self.draw_tile(
                    ax, x, y, tile_id,
                    probability=prob,
                    highlight=highlight,
                )

            x += self.tile_width + 0.05

        return x

    def draw_discard_river(
        self,
        ax: plt.Axes,
        x_start: float,
        y_start: float,
        discards: list[int],
        max_per_row: int = 6,
        scale: float = 0.7,
    ) -> None:
        """
        Draw a discard river in a grid pattern.

        Args:
            ax: Matplotlib axes
            x_start, y_start: Starting position
            discards: List of discarded tile IDs
            max_per_row: Max tiles per row
            scale: Scale factor for tile size
        """
        old_width = self.tile_width
        old_height = self.tile_height
        old_font = self.font_size

        self.tile_width *= scale
        self.tile_height *= scale
        self.font_size = int(self.font_size * scale)

        for i, tile_id in enumerate(discards):
            row = i // max_per_row
            col = i % max_per_row
            x = x_start + col * (self.tile_width + 0.03)
            y = y_start - row * (self.tile_height + 0.03)
            self.draw_tile(ax, x, y, tile_id)

        self.tile_width = old_width
        self.tile_height = old_height
        self.font_size = old_font