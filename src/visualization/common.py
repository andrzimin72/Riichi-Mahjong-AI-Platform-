"""
common.py

Shared constants and utilities for visualization.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# ==========================================
# Tile names (MJAI notation)
# ==========================================
TILE_NAMES: List[str] = [
    # Man (0-8)
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    # Pin (9-17)
    "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    # Sou (18-26)
    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    # Winds (27-30)
    "E", "S", "W", "N",
    # Dragons (31-33)
    "P", "F", "C",
]

# ==========================================
# Suit colors (matplotlib color names)
# ==========================================
SUIT_COLORS: Dict[str, str] = {
    "man": "#D32F2F",     # Red
    "pin": "#1976D2",     # Blue
    "sou": "#388E3C",     # Green
    "wind": "#616161",    # Gray
    "dragon_white": "#F5F5F5",  # White
    "dragon_green": "#2E7D32",  # Green
    "dragon_red": "#C62828",    # Red
}

# ==========================================
# Seat and wind names
# ==========================================
SEAT_NAMES: List[str] = ["East (dealer)", "South", "West", "North"]
WIND_NAMES: Dict[int, str] = {27: "East round", 28: "South round"}


def tile_id_to_suit(tile_id: int) -> str:
    """Get the suit of a tile ID."""
    if 0 <= tile_id <= 8:
        return "man"
    elif 9 <= tile_id <= 17:
        return "pin"
    elif 18 <= tile_id <= 26:
        return "sou"
    elif 27 <= tile_id <= 30:
        return "wind"
    elif tile_id == 31:
        return "dragon_white"
    elif tile_id == 32:
        return "dragon_green"
    elif tile_id == 33:
        return "dragon_red"
    return "unknown"


def tile_id_to_label(tile_id: int) -> str:
    """Get the display label for a tile ID."""
    if 0 <= tile_id < len(TILE_NAMES):
        return TILE_NAMES[tile_id]
    return f"?{tile_id}"


def tile_id_to_color(tile_id: int) -> str:
    """Get the background color for a tile ID."""
    suit = tile_id_to_suit(tile_id)
    return SUIT_COLORS.get(suit, "#9E9E9E")


def is_red_five(tile_id: int) -> bool:
    """Check if a tile ID is a five (potential red five)."""
    return tile_id in (4, 13, 22)