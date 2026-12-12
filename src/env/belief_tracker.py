"""
belief_tracker.py

Heuristic-based belief tracking for Riichi Mahjong.

Provides defensive reasoning features:
    - Tile visibility tracking (how many copies are known)
    - Genbutsu safety (100% safe tiles)
    - Suji safety (1-4-7, 2-5-8, 3-6-9 patterns)
    - Kabe safety (wall-based reasoning)
    - Riichi wait danger estimation

These features are encoded as 6 additional channels (26-31) in the
observation tensor, bringing the total from 26 to 32 channels.

Design philosophy:
    This is a PRACTICAL belief tracker, not a full probabilistic inference
    system. It encodes the core defensive heuristics that expert human
    players use, without attempting to maintain full probability distributions
    over opponent hands (which would be computationally expensive).

    For more sophisticated belief tracking (e.g., particle filters, neural
    belief networks), this module can be extended later.

Usage:
    from src.env.belief_tracker import BeliefTracker

    tracker = BeliefTracker()
    tracker.update_from_state(game_state)
    belief_features = tracker.get_features()  # shape (34, 6)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ==========================================
# Constants
# ==========================================
NUM_TILE_TYPES = 34
NUM_SUIT_TILES = 27

# Belief feature channel indices (relative to start of belief channels)
BELIEF_VISIBLE_COUNT = 0
BELIEF_REMAINING_PROB = 1
BELIEF_GENBUTSU = 2
BELIEF_SUJI = 3
BELIEF_KABE = 4
BELIEF_RIICHI_DANGER = 5
NUM_BELIEF_CHANNELS = 6

# Absolute channel indices in the full observation tensor
BELIEF_CHANNEL_START = 26

# Suji groups: tiles that are "related" for defensive reasoning
# If 4m is discarded, 1m and 7m are safer (suji pattern)
SUJI_GROUPS = [
    [0, 3, 6],    # 1m, 4m, 7m
    [1, 4, 7],    # 2m, 5m, 8m
    [2, 5, 8],    # 3m, 6m, 9m
    [9, 12, 15],  # 1p, 4p, 7p
    [10, 13, 16], # 2p, 5p, 8p
    [11, 14, 17], # 3p, 6p, 9p
    [18, 21, 24], # 1s, 4s, 7s
    [19, 22, 25], # 2s, 5s, 8s
    [20, 23, 26], # 3s, 6s, 9s
]


# ==========================================
# Belief Tracker
# ==========================================
class BeliefTracker:
    """
    Heuristic-based belief tracker for Mahjong defensive reasoning.

    Maintains:
        - Visible tile counts (hand + discards + melds + dora)
        - Genbutsu safety (tiles that are 100% safe)
        - Suji safety (tiles safe via suji reasoning)
        - Kabe safety (tiles safe via wall reasoning)
        - Riichi wait danger (estimated danger from riichi opponents)
    """

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        """Reset tracker state for a new game."""
        # Visible counts: how many copies of each tile are known
        self.visible_counts = np.zeros(NUM_TILE_TYPES, dtype=int)

        # Per-player discards (for genbutsu and riichi wait estimation)
        self.player_discards: List[List[int]] = [[] for _ in range(4)]

        # Riichi status
        self.riichi_players: List[bool] = [False] * 4

        # Riichi discard snapshots (discards at time of riichi declaration)
        self.riichi_discard_snapshots: List[Optional[List[int]]] = [None] * 4

        # Melds (for visibility tracking)
        self.player_melds: List[List[int]] = [[] for _ in range(4)]

        # Dora indicators
        self.dora_indicators: List[int] = []

        # Computed features (updated by update_features())
        self.remaining_prob = np.zeros(NUM_TILE_TYPES, dtype=float)
        self.genbutsu_safe = np.zeros(NUM_TILE_TYPES, dtype=float)
        self.suji_safe = np.zeros(NUM_TILE_TYPES, dtype=float)
        self.kabe_safe = np.zeros(NUM_TILE_TYPES, dtype=float)
        self.riichi_danger = np.zeros(NUM_TILE_TYPES, dtype=float)

    # ------------------------------------------------------------------
    # State updates
    # ------------------------------------------------------------------
    def record_hand_start(
        self,
        hands: List[List[int]],
        dora_indicators: List[int],
    ) -> None:
        """Record the start of a hand (initial visibility)."""
        self.reset()

        # Add own hand to visible counts
        # Note: we don't know opponents' hands, so we only count our own
        # The "visible_counts" will be updated as tiles are revealed

        # Dora indicators are visible to everyone
        self.dora_indicators = list(dora_indicators)
        for tile in dora_indicators:
            if 0 <= tile < NUM_TILE_TYPES:
                self.visible_counts[tile] += 1

    def record_discard(self, player: int, tile: int) -> None:
        """Record a discard by a player."""
        if not (0 <= player < 4):
            return
        if not (0 <= tile < NUM_TILE_TYPES):
            return

        self.player_discards[player].append(tile)
        self.visible_counts[tile] += 1

    def record_riichi(self, player: int) -> None:
        """Record a riichi declaration."""
        if not (0 <= player < 4):
            return
        self.riichi_players[player] = True
        # Snapshot the discards at time of riichi
        self.riichi_discard_snapshots[player] = list(self.player_discards[player])

    def record_meld(self, player: int, tiles: List[int]) -> None:
        """Record an exposed meld by a player."""
        if not (0 <= player < 4):
            return
        self.player_melds[player].extend(tiles)
        for tile in tiles:
            if 0 <= tile < NUM_TILE_TYPES:
                self.visible_counts[tile] += 1

    def record_own_hand(self, hand: List[int]) -> None:
        """
        Record the agent's own hand for visibility tracking.

        This should be called at the start of each decision point.
        """
        # Reset own-hand contribution to visible counts
        # (we'll recompute it)
        # Note: this is a simplification — in a full implementation,
        # we'd track visibility more carefully.

        # For now, we just update visible_counts with the hand
        # This is called by the environment at each observation
        pass  # Visibility is handled via the state tensor directly

    # ------------------------------------------------------------------
    # Feature computation
    # ------------------------------------------------------------------
    def update_features(self, own_hand: List[int], self_seat: int) -> None:
        """
        Update all belief features based on current state.

        Args:
            own_hand: The agent's current hand (list of tile IDs)
            self_seat: The agent's seat (0-3)
        """
        # Update visible counts with own hand
        hand_counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for tile in own_hand:
            if 0 <= tile < NUM_TILE_TYPES:
                hand_counts[tile] += 1

        # Total visible = hand + discards + melds + dora
        # (dora was already added in record_hand_start)
        total_visible = hand_counts.copy()
        for player in range(4):
            for tile in self.player_discards[player]:
                total_visible[tile] += 1
            for tile in self.player_melds[player]:
                total_visible[tile] += 1

        self.visible_counts = total_visible

        # Compute features
        self._compute_remaining_prob()
        self._compute_genbutsu(self_seat)
        self._compute_suji()
        self._compute_kabe()
        self._compute_riichi_danger(self_seat)

    def _compute_remaining_prob(self) -> None:
        """Compute probability each tile is still available."""
        # remaining = max(0, 4 - visible)
        # probability = remaining / 4
        remaining = np.maximum(0, 4 - self.visible_counts)
        self.remaining_prob = remaining / 4.0

    def _compute_genbutsu(self, self_seat: int) -> None:
        """
        Compute genbutsu safety (100% safe tiles).

        A tile is genbutsu if:
            - It was discarded by a riichi player AFTER their riichi declaration
            - It's the same tile that was just discarded by any player
              (for the next turn only — "fresh genbutsu")

        Genbutsu tiles are 100% safe because:
            - A riichi player can't change their wait, so if they passed on
              a tile before, they'll pass on it again
            - A tile just discarded can't be part of a winning hand for
              the next player (they would have called ron)
        """
        self.genbutsu_safe = np.zeros(NUM_TILE_TYPES, dtype=float)

        # Check each riichi player's discards after riichi
        for player in range(4):
            if not self.riichi_players[player]:
                continue

            snapshot = self.riichi_discard_snapshots[player]
            if snapshot is None:
                continue

            # Tiles discarded AFTER the riichi snapshot are genbutsu
            # (the riichi player passed on them, so they're safe)
            snapshot_set = set(snapshot)
            for tile in self.player_discards[player]:
                if tile not in snapshot_set:
                    self.genbutsu_safe[tile] = 1.0

        # Fresh genbutsu: the most recent discard is safe for the next player
        # (simplified — in reality, this depends on turn order)
        for player in range(4):
            if self.player_discards[player]:
                last_discard = self.player_discards[player][-1]
                # Mark as partially safe (0.8 — not 100% because of furiten)
                self.genbutsu_safe[last_discard] = max(
                    self.genbutsu_safe[last_discard], 0.8
                )

    def _compute_suji(self) -> None:
        """
        Compute suji safety.

        Suji reasoning: if tile X was discarded, then tiles in the same
        suji group are safer than usual. For example, if 4m was discarded,
        1m and 7m are safer (opponents rarely wait on both ends of a suji).

        The more times a suji tile has been discarded, the safer the group.
        """
        self.suji_safe = np.zeros(NUM_TILE_TYPES, dtype=float)

        for group in SUJI_GROUPS:
            # Count how many times each tile in the group was discarded
            discard_counts = []
            for tile in group:
                count = sum(
                    1 for player in range(4)
                    for d in self.player_discards[player]
                    if d == tile
                )
                discard_counts.append(count)

            # If any tile in the group was discarded, the others are safer
            total_discards = sum(discard_counts)
            if total_discards > 0:
                for i, tile in enumerate(group):
                    # The discarded tile itself gets no suji bonus
                    # The other tiles get a bonus proportional to discards
                    if discard_counts[i] == 0:
                        # More discards in the group = safer
                        # Cap at 0.7 (not 100% safe)
                        safety = min(0.7, total_discards * 0.25)
                        self.suji_safe[tile] = max(self.suji_safe[tile], safety)

    def _compute_kabe(self) -> None:
        """
        Compute kabe (wall) safety.

        Kabe reasoning: if all 4 copies of a tile are visible, then
        adjacent tiles are safer because no one can have a wait that
        includes the missing tile.

        For example, if all four 5m are visible:
            - 4m is safer (no one can have 3-4-5 or 4-5-6 wait)
            - 6m is safer (no one can have 4-5-6 or 5-6-7 wait)
        """
        self.kabe_safe = np.zeros(NUM_TILE_TYPES, dtype=float)

        for tile in range(NUM_SUIT_TILES):  # Only numbered suits
            if self.visible_counts[tile] >= 4:
                # All copies of this tile are visible
                suit_start = (tile // 9) * 9
                pos_in_suit = tile - suit_start

                # Adjacent tiles are safer
                if pos_in_suit > 0:
                    lower = tile - 1
                    self.kabe_safe[lower] = max(self.kabe_safe[lower], 0.6)
                if pos_in_suit < 8:
                    upper = tile + 1
                    self.kabe_safe[upper] = max(self.kabe_safe[upper], 0.6)

                # Two-away tiles are somewhat safer
                if pos_in_suit > 1:
                    lower2 = tile - 2
                    self.kabe_safe[lower2] = max(self.kabe_safe[lower2], 0.3)
                if pos_in_suit < 7:
                    upper2 = tile + 2
                    self.kabe_safe[upper2] = max(self.kabe_safe[upper2], 0.3)

    def _compute_riichi_danger(self, self_seat: int) -> None:
        """
        Estimate danger from riichi opponents.

        Heuristic: tiles that are similar to what riichi opponents discarded
        recently are more dangerous (they might be part of a wait pattern).

        This is a simplified model — real wait estimation would use
        probabilistic inference over possible hands.
        """
        self.riichi_danger = np.zeros(NUM_TILE_TYPES, dtype=float)

        for player in range(4):
            if not self.riichi_players[player]:
                continue
            if player == self_seat:
                continue

            # Look at recent discards (last 5)
            recent = self.player_discards[player][-5:]
            if not recent:
                continue

            # Tiles similar to recent discards are more dangerous
            for tile in recent:
                # The discarded tile itself is genbutsu (already handled)
                # But tiles "near" it in the suit are more dangerous
                suit_start = (tile // 9) * 9
                if tile >= NUM_SUIT_TILES:
                    continue  # Honor tiles don't have "nearby" tiles

                pos_in_suit = tile - suit_start

                # Adjacent tiles are more dangerous
                for delta in [-1, 1]:
                    neighbor = tile + delta
                    if suit_start <= neighbor < suit_start + 9:
                        self.riichi_danger[neighbor] = max(
                            self.riichi_danger[neighbor], 0.5
                        )

                # Two-away tiles are somewhat dangerous
                for delta in [-2, 2]:
                    neighbor = tile + delta
                    if suit_start <= neighbor < suit_start + 9:
                        self.riichi_danger[neighbor] = max(
                            self.riichi_danger[neighbor], 0.3
                        )

    # ------------------------------------------------------------------
    # Feature output
    # ------------------------------------------------------------------
    def get_features(self) -> np.ndarray:
        """
        Get belief features as a (34, 6) array.

        Returns:
            Array with columns:
                [0] visible_count (normalized: count / 4)
                [1] remaining_prob
                [2] genbutsu_safe
                [3] suji_safe
                [4] kabe_safe
                [5] riichi_danger
        """
        features = np.zeros((NUM_TILE_TYPES, NUM_BELIEF_CHANNELS), dtype=np.float32)
        features[:, BELIEF_VISIBLE_COUNT] = self.visible_counts / 4.0
        features[:, BELIEF_REMAINING_PROB] = self.remaining_prob
        features[:, BELIEF_GENBUTSU] = self.genbutsu_safe
        features[:, BELIEF_SUJI] = self.suji_safe
        features[:, BELIEF_KABE] = self.kabe_safe
        features[:, BELIEF_RIICHI_DANGER] = self.riichi_danger
        return features

    def get_safe_tiles(self, threshold: float = 0.5) -> List[int]:
        """
        Get tiles that are considered "safe" to discard.

        A tile is safe if:
            - It's genbutsu (100% safe), OR
            - Combined suji + kabe safety >= threshold

        Args:
            threshold: Minimum combined safety score

        Returns:
            List of tile IDs considered safe
        """
        safe = []
        for tile in range(NUM_TILE_TYPES):
            if self.genbutsu_safe[tile] >= 0.9:
                safe.append(tile)
            elif self.suji_safe[tile] + self.kabe_safe[tile] >= threshold:
                safe.append(tile)
        return safe

    def get_dangerous_tiles(self, threshold: float = 0.4) -> List[int]:
        """
        Get tiles that are considered "dangerous" to discard.

        Args:
            threshold: Minimum danger score

        Returns:
            List of tile IDs considered dangerous
        """
        dangerous = []
        for tile in range(NUM_TILE_TYPES):
            if self.riichi_danger[tile] >= threshold:
                dangerous.append(tile)
            elif self.remaining_prob[tile] >= 0.75 and self.riichi_danger[tile] >= 0.2:
                # High remaining probability + some danger = risky
                dangerous.append(tile)
        return dangerous


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing BeliefTracker...")
    print("=" * 70)

    # Test 1: Basic initialization
    print("\n[1/6] Basic initialization")
    tracker = BeliefTracker()
    features = tracker.get_features()
    assert features.shape == (34, 6)
    print(f"  ✅ Features shape: {features.shape}")

    # Test 2: Tile visibility
    print("\n[2/6] Tile visibility tracking")
    tracker.reset()
    tracker.record_hand_start(
        hands=[[0, 1, 2] for _ in range(4)],
        dora_indicators=[4],  # 5m is dora indicator
    )
    tracker.record_discard(0, 10)  # Player 0 discards 2p
    tracker.record_discard(1, 10)  # Player 1 discards 2p
    tracker.record_discard(2, 20)  # Player 2 discards 2s

    tracker.update_features(own_hand=[0, 1, 2, 3, 4], self_seat=3)

    # 2p (tile 10) should have visible_count = 2 (from discards)
    assert tracker.visible_counts[10] == 2
    # 5m (tile 4) should have visible_count = 1 (dora indicator) + 1 (in hand) = 2
    assert tracker.visible_counts[4] == 2
    # Remaining probability for 2p should be (4-2)/4 = 0.5
    assert tracker.remaining_prob[10] == 0.5
    print(f"  ✅ Visibility tracking works")
    print(f"     2p visible: {tracker.visible_counts[10]}")
    print(f"     2p remaining prob: {tracker.remaining_prob[10]:.2f}")

    # Test 3: Genbutsu safety
    print("\n[3/6] Genbutsu safety")
    tracker.reset()
    tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])

    # Player 1 declares riichi
    tracker.record_riichi(1)
    # Player 1 discards 5m, then 6m after riichi
    tracker.record_discard(1, 4)  # 5m before riichi (not in snapshot)
    tracker.record_riichi(1)  # Snapshot here
    tracker.record_discard(1, 5)  # 6m after riichi — genbutsu!

    tracker.update_features(own_hand=[], self_seat=0)

    # 6m should be genbutsu (discarded by riichi player after riichi)
    assert tracker.genbutsu_safe[5] >= 0.9
    print(f"  ✅ Genbutsu detection works")
    print(f"     6m genbutsu: {tracker.genbutsu_safe[5]:.2f}")

    # Test 4: Suji safety
    print("\n[4/6] Suji safety")
    tracker.reset()
    tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])

    # Player 0 discards 4m (middle of suji group 1-4-7)
    tracker.record_discard(0, 3)  # 4m

    tracker.update_features(own_hand=[], self_seat=1)

    # 1m and 7m should be safer due to suji
    assert tracker.suji_safe[0] > 0  # 1m
    assert tracker.suji_safe[6] > 0  # 7m
    # 4m itself should NOT get suji bonus (it was the discarded tile)
    assert tracker.suji_safe[3] == 0
    print(f"  ✅ Suji safety works")
    print(f"     1m suji: {tracker.suji_safe[0]:.2f}")
    print(f"     4m suji: {tracker.suji_safe[3]:.2f}")
    print(f"     7m suji: {tracker.suji_safe[6]:.2f}")

    # Test 5: Kabe safety
    print("\n[5/6] Kabe safety")
    tracker.reset()
    tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])

    # All four 5m are visible
    for _ in range(4):
        tracker.record_discard(0, 4)  # 5m

    tracker.update_features(own_hand=[], self_seat=1)

    # 4m and 6m should be safer due to kabe
    assert tracker.kabe_safe[3] > 0  # 4m
    assert tracker.kabe_safe[5] > 0  # 6m
    print(f"  ✅ Kabe safety works")
    print(f"     4m kabe: {tracker.kabe_safe[3]:.2f}")
    print(f"     6m kabe: {tracker.kabe_safe[5]:.2f}")

    # Test 6: Riichi danger
    print("\n[6/6] Riichi wait danger")
    tracker.reset()
    tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])

    # Player 2 declares riichi and discards 5m
    tracker.record_riichi(2)
    tracker.record_discard(2, 4)  # 5m

    tracker.update_features(own_hand=[], self_seat=0)

    # 4m and 6m should be more dangerous (adjacent to riichi discard)
    assert tracker.riichi_danger[3] > 0  # 4m
    assert tracker.riichi_danger[5] > 0  # 6m
    print(f"  ✅ Riichi danger estimation works")
    print(f"     4m danger: {tracker.riichi_danger[3]:.2f}")
    print(f"     6m danger: {tracker.riichi_danger[5]:.2f}")

    # Test 7: Safe tile recommendation
    print("\n[7/7] Safe tile recommendation")
    safe = tracker.get_safe_tiles(threshold=0.5)
    dangerous = tracker.get_dangerous_tiles(threshold=0.3)
    print(f"  Safe tiles: {safe}")
    print(f"  Dangerous tiles: {dangerous}")

    print("\n" + "=" * 70)
    print("✅ All belief tracker tests passed!")
    print("=" * 70)