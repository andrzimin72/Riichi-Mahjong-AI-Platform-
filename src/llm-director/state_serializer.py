"""
state_serializer.py

Converts Mahjong game state into human-readable text for LLM consumption.

The serialization is CRITICAL — it determines what the LLM can reason about.
We use MJAI notation for tiles, structured sections for clarity, and include
only the information the LLM actually needs to reason strategically.

Design principles:
    - Compact: LLMs have context limits; be efficient
    - Structured: Use clear sections the LLM can parse
    - Complete: Include all strategically relevant information
    - Consistent: Same state → same serialization (for caching)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ==========================================
# Tile ID → MJAI string mapping
# ==========================================
TILE_ID_TO_MJAI = {
    0: "1m", 1: "2m", 2: "3m", 3: "4m", 4: "5m",
    5: "6m", 6: "7m", 7: "8m", 8: "9m",
    9: "1p", 10: "2p", 11: "3p", 12: "4p", 13: "5p",
    14: "6p", 15: "7p", 16: "8p", 17: "9p",
    18: "1s", 19: "2s", 20: "3s", 21: "4s", 22: "5s",
    23: "6s", 24: "7s", 25: "8s", 26: "9s",
    27: "E", 28: "S", 29: "W", 30: "N",
    31: "P", 32: "F", 33: "C",
}

SEAT_NAMES = ["dealer (East)", "South", "West (shimocha)", "North (kamicha)"]
WIND_NAMES = {27: "East round", 28: "South round"}


def tile_id_to_str(tile_id: int) -> str:
    """Convert tile ID to MJAI string."""
    return TILE_ID_TO_MJAI.get(tile_id, f"?{tile_id}")


def hand_to_str(hand: List[int]) -> str:
    """Convert hand (list of tile IDs) to sorted MJAI string."""
    tiles = sorted(hand)
    # Group by suit for readability: 123m456p789sEEPPP
    groups: Dict[str, List[str]] = {"m": [], "p": [], "s": [], "h": []}
    for t in tiles:
        s = tile_id_to_str(t)
        if s.endswith("m"):
            groups["m"].append(s[:-1])
        elif s.endswith("p"):
            groups["p"].append(s[:-1])
        elif s.endswith("s"):
            groups["s"].append(s[:-1])
        else:
            groups["h"].append(s)

    parts = []
    for suit in ["m", "p", "s"]:
        if groups[suit]:
            parts.append("".join(groups[suit]) + suit)
    if groups["h"]:
        parts.append("".join(groups["h"]))

    return " ".join(parts) if parts else "(empty)"


# ==========================================
# State snapshot dataclass
# ==========================================
@dataclass
class StateSnapshot:
    """
    A snapshot of the game state at a decision point.

    This is what gets serialized to text for the LLM.
    """
    # Agent's hand
    hand: List[int]
    # Visible information
    discards: List[List[int]]  # discards[player_idx]
    melds: List[List[List[int]]]  # melds[player_idx][meld_idx]
    dora_indicators: List[int]
    # Game state
    riichi_players: List[bool]
    honba: int
    kyotaku: int
    wall_remaining: int
    bakaze: int  # 27=East, 28=South
    agent_seat: int
    # Derived features
    shanten: int
    ukeire: int
    has_red_five: List[bool]  # [5mr, 5pr, 5sr]
    # Belief state summary
    safe_tiles: List[int]
    dangerous_tiles: List[int]
    # Optional: last discard context
    last_discard: Optional[int] = None
    last_discard_seat: Optional[int] = None
    is_response_phase: bool = False
    # Optional: legal actions
    legal_actions: Optional[List[int]] = None

    @classmethod
    def from_observation(
        cls,
        obs: Dict[str, Any],
        extra_info: Optional[Dict[str, Any]] = None,
    ) -> StateSnapshot:
        """
        Build a StateSnapshot from an observation dict.

        The observation dict contains:
            - 'state': (34, 4, 32) tensor
            - 'action_mask': (46,) array
            - 'opponent_context': (3, 16) array (optional)
        """
        state = obs["state"]  # (34, 4, 32)
        action_mask = obs["action_mask"]

        # Extract hand from channels 0-3
        hand = []
        for tile_id in range(34):
            for copy_idx in range(4):
                if state[tile_id, copy_idx, 0] > 0.5:
                    hand.append(tile_id)

        # Extract discards from channels 4-7
        discards = [[] for _ in range(4)]  # Simplified: aggregate across players
        for tile_id in range(34):
            count = 0
            for copy_idx in range(4):
                for ch in range(4, 8):
                    if state[tile_id, copy_idx, ch] > 0.5:
                        count += 1
            for _ in range(count):
                discards[0].append(tile_id)  # Aggregate into player 0 for simplicity

        # Extract melds from channels 8-11
        melds = [[[] for _ in range(4)]]  # Simplified

        # Extract dora from channel 12
        dora = []
        for tile_id in range(34):
            for copy_idx in range(4):
                if state[tile_id, copy_idx, 12] > 0.5:
                    dora.append(tile_id)

        # Riichi status from channel 13
        any_riichi = state[0, 0, 13] > 0.5
        riichi_players = [any_riichi, False, False, False]  # Simplified

        # Game context from channels 18-22
        honba = int(round(state[0, 0, 18] * 5))
        kyotaku = int(round(state[0, 0, 19] * 5))
        wall_remaining = int(round(state[0, 0, 20] * 70))
        agent_seat = int(round(state[0, 0, 21] * 3))
        bakaze = 28 if state[0, 0, 22] > 0.5 else 27

        # Red fives from channels 23-25
        has_red_five = [
            state[0, 0, 23] > 0.5,
            state[0, 0, 24] > 0.5,
            state[0, 0, 25] > 0.5,
        ]

        # Belief features from channels 26-31
        safe_tiles = []
        dangerous_tiles = []
        for tile_id in range(34):
            genbutsu = state[tile_id, 0, 28]
            riichi_danger = state[tile_id, 0, 31]
            if genbutsu > 0.8:
                safe_tiles.append(tile_id)
            if riichi_danger > 0.4:
                dangerous_tiles.append(tile_id)

        # Response context from channels 14-17
        is_response_phase = state[0, 0, 17] > 0.5
        last_discard = None
        last_discard_seat = None
        if is_response_phase:
            for tile_id in range(34):
                if state[tile_id, 0, 14] > 0.5:
                    last_discard = tile_id
                    break
            discarder_encoded = state[0, 0, 15]
            if discarder_encoded > 0:
                last_discard_seat = int(round(discarder_encoded / 0.25)) - 1

        # Legal actions
        legal_actions = [int(a) for a in np.where(action_mask == 1)[0]]

        # Shanten/ukeire from extra_info if provided
        shanten = extra_info.get("shanten", -1) if extra_info else -1
        ukeire = extra_info.get("ukeire", 0) if extra_info else 0

        return cls(
            hand=hand,
            discards=discards,
            melds=melds,
            dora_indicators=dora,
            riichi_players=riichi_players,
            honba=honba,
            kyotaku=kyotaku,
            wall_remaining=wall_remaining,
            bakaze=bakaze,
            agent_seat=agent_seat,
            shanten=shanten,
            ukeire=ukeire,
            has_red_five=has_red_five,
            safe_tiles=safe_tiles,
            dangerous_tiles=dangerous_tiles,
            last_discard=last_discard,
            last_discard_seat=last_discard_seat,
            is_response_phase=is_response_phase,
            legal_actions=legal_actions,
        )


# ==========================================
# Serialization
# ==========================================
class StateSerializer:
    """
    Serializes StateSnapshot into text for LLM consumption.

    The output format is designed to be:
        - Readable by the LLM
        - Compact (to fit in context window)
        - Structured (for reliable parsing)
    """

    def __init__(self, include_reasoning_hints: bool = True):
        self.include_reasoning_hints = include_reasoning_hints

    def serialize(self, snapshot: StateSnapshot) -> str:
        """Serialize a state snapshot to text."""
        parts = []

        # Header
        parts.append(f"## Game State")
        parts.append(f"- Round: {WIND_NAMES.get(snapshot.bakaze, '?')}")
        parts.append(f"- Seat: {SEAT_NAMES[snapshot.agent_seat]}")
        parts.append(f"- Honba: {snapshot.honba}, Kyotaku: {snapshot.kyotaku}")
        parts.append(f"- Wall remaining: {snapshot.wall_remaining}/70")

        # Hand
        parts.append(f"\n## Your Hand ({len(snapshot.hand)} tiles)")
        parts.append(hand_to_str(snapshot.hand))
        if snapshot.shanten >= 0:
            parts.append(f"- Shanten: {snapshot.shanten}")
            parts.append(f"- Ukeire: {snapshot.ukeire} tiles")

        # Red fives
        red_fives_str = []
        if snapshot.has_red_five[0]:
            red_fives_str.append("5mr")
        if snapshot.has_red_five[1]:
            red_fives_str.append("5pr")
        if snapshot.has_red_five[2]:
            red_fives_str.append("5sr")
        if red_fives_str:
            parts.append(f"- Red fives: {', '.join(red_fives_str)}")

        # Dora
        if snapshot.dora_indicators:
            dora_str = ", ".join(tile_id_to_str(d) for d in snapshot.dora_indicators)
            parts.append(f"\n## Dora indicators: {dora_str}")

        # Riichi status
        riichi_players = [i for i, r in enumerate(snapshot.riichi_players) if r]
        if riichi_players:
            names = [SEAT_NAMES[i] for i in riichi_players]
            parts.append(f"\n## Riichi: {', '.join(names)}")

        # Discards (summarized)
        parts.append(f"\n## Discard Rivers")
        for i in range(4):
            if i == snapshot.agent_seat:
                continue
            river = snapshot.discards[i] if i < len(snapshot.discards) else []
            if river:
                # Show last 10 discards for brevity
                recent = river[-10:]
                parts.append(f"- {SEAT_NAMES[i]}: ...{hand_to_str(recent)}")
            else:
                parts.append(f"- {SEAT_NAMES[i]}: (no discards)")

        # Response phase context
        if snapshot.is_response_phase and snapshot.last_discard is not None:
            parts.append(f"\n## Current Decision")
            discarder = SEAT_NAMES[snapshot.last_discard_seat] if snapshot.last_discard_seat is not None else "?"
            parts.append(f"- {discarder} just discarded: {tile_id_to_str(snapshot.last_discard)}")
            parts.append(f"- You can: call (chi/pon/kan), ron, or pass")

        # Belief state
        if snapshot.safe_tiles:
            safe_str = ", ".join(tile_id_to_str(t) for t in snapshot.safe_tiles[:10])
            parts.append(f"\n## Defensive Analysis")
            parts.append(f"- Safe tiles (genbutsu): {safe_str}")
        if snapshot.dangerous_tiles:
            danger_str = ", ".join(tile_id_to_str(t) for t in snapshot.dangerous_tiles[:10])
            parts.append(f"- Dangerous tiles: {danger_str}")

        # Legal actions
        if snapshot.legal_actions:
            action_names = []
            for a in snapshot.legal_actions[:15]:  # Limit for brevity
                if a < 34:
                    action_names.append(f"discard {tile_id_to_str(a)}")
                elif a == 34:
                    action_names.append("pass")
                elif a == 35:
                    action_names.append("riichi")
                elif a == 36:
                    action_names.append("tsumo (win)")
                elif a == 37:
                    action_names.append("ron (win)")
                elif a == 38:
                    action_names.append("chi")
                elif a == 39:
                    action_names.append("pon")
                elif a in (40, 41, 42):
                    action_names.append("kan")
            parts.append(f"\n## Legal actions: {', '.join(action_names)}")

        # Reasoning hints (optional)
        if self.include_reasoning_hints:
            parts.append("\n## Strategic Considerations")
            hints = self._generate_hints(snapshot)
            for hint in hints:
                parts.append(f"- {hint}")

        return "\n".join(parts)

    def _generate_hints(self, snapshot: StateSnapshot) -> List[str]:
        """Generate strategic hints based on the state."""
        hints = []

        # Wall remaining
        if snapshot.wall_remaining < 20:
            hints.append("Endgame: wall nearly exhausted. Defense priority increases.")
        elif snapshot.wall_remaining > 50:
            hints.append("Early game: many tiles remain. Aggressive play viable.")

        # Honba pressure
        if snapshot.honba >= 3:
            hints.append(f"High honba ({snapshot.honba}): winning this hand is very valuable.")

        # Riichi opponents
        riichi_count = sum(snapshot.riichi_players)
        if riichi_count >= 2:
            hints.append(f"{riichi_count} opponents in riichi: play defensively.")
        elif riichi_count == 1:
            hints.append("One opponent in riichi: identify safe tiles, avoid dealing in.")

        # Shanten
        if snapshot.shanten == 0:
            hints.append("Tenpai: consider riichi if hand value is good and defense is safe.")
        elif snapshot.shanten >= 5:
            hints.append("Far from tenpai: consider defensive play if threatened.")

        # Red fives
        red_count = sum(snapshot.has_red_five)
        if red_count > 0:
            hints.append(f"You have {red_count} red five(s): hand has extra value potential.")

        # Ukeire
        if snapshot.ukeire >= 20:
            hints.append(f"Good ukeire ({snapshot.ukeire}): many tiles improve your hand.")
        elif snapshot.ukeire <= 4 and snapshot.shanten > 0:
            hints.append(f"Poor ukeire ({snapshot.ukeire}): hand is hard to improve.")

        return hints


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing StateSerializer...")
    print("=" * 70)

    # Create a sample state
    snapshot = StateSnapshot(
        hand=[0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31],
        discards=[[], [4, 13, 22], [5, 14], [6, 15]],
        melds=[[], [], [], []],
        dora_indicators=[4],
        riichi_players=[False, True, False, False],
        honba=2,
        kyotaku=1,
        wall_remaining=45,
        bakaze=27,
        agent_seat=0,
        shanten=2,
        ukeire=15,
        has_red_five=[True, False, False],
        safe_tiles=[4, 13],
        dangerous_tiles=[5, 14, 22],
    )

    serializer = StateSerializer()
    text = serializer.serialize(snapshot)
    print(text)
    print("\n" + "=" * 70)
    print(f"Serialized length: {len(text)} chars, ~{len(text.split())} words")
    print("=" * 70)