"""
tests/test_belief_tracker.py

Tests for the belief tracker module.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.env.belief_tracker import (
    BeliefTracker,
    NUM_BELIEF_CHANNELS,
    SUJI_GROUPS,
)


class TestBeliefTracker:
    @pytest.fixture
    def tracker(self):
        return BeliefTracker()

    def test_initialization(self, tracker):
        """Tracker should initialize with zero features."""
        features = tracker.get_features()
        assert features.shape == (34, NUM_BELIEF_CHANNELS)
        assert np.all(features == 0)

    def test_visible_count_tracking(self, tracker):
        """Visible counts should track discards correctly."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])
        tracker.record_discard(0, 10)  # 2p
        tracker.record_discard(1, 10)  # 2p again
        tracker.update_features(own_hand=[], self_seat=2)

        assert tracker.visible_counts[10] == 2
        assert tracker.remaining_prob[10] == 0.5  # (4-2)/4

    def test_dora_visibility(self, tracker):
        """Dora indicators should be counted as visible."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[4, 4])
        tracker.update_features(own_hand=[], self_seat=0)

        # 5m (tile 4) should have visible_count = 2 (both dora indicators)
        assert tracker.visible_counts[4] == 2

    def test_genbutsu_detection(self, tracker):
        """Genbutsu should detect tiles discarded after riichi."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])
        tracker.record_discard(1, 4)  # 5m before riichi
        tracker.record_riichi(1)
        tracker.record_discard(1, 5)  # 6m after riichi — genbutsu!
        tracker.update_features(own_hand=[], self_seat=0)

        # 6m should be genbutsu
        assert tracker.genbutsu_safe[5] >= 0.9
        # 5m should NOT be genbutsu (discarded before riichi)
        assert tracker.genbutsu_safe[4] < 0.9

    def test_suji_safety(self, tracker):
        """Suji should make related tiles safer."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])
        tracker.record_discard(0, 3)  # 4m (middle of 1-4-7 suji)
        tracker.update_features(own_hand=[], self_seat=1)

        # 1m and 7m should be safer
        assert tracker.suji_safe[0] > 0  # 1m
        assert tracker.suji_safe[6] > 0  # 7m
        # 4m itself should NOT get suji bonus
        assert tracker.suji_safe[3] == 0

    def test_kabe_safety(self, tracker):
        """Kabe should make adjacent tiles safer when all copies are visible."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])
        for _ in range(4):
            tracker.record_discard(0, 4)  # All four 5m
        tracker.update_features(own_hand=[], self_seat=1)

        # 4m and 6m should be safer
        assert tracker.kabe_safe[3] > 0  # 4m
        assert tracker.kabe_safe[5] > 0  # 6m

    def test_riichi_danger(self, tracker):
        """Riichi danger should mark tiles near riichi discards as dangerous."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])
        tracker.record_riichi(2)
        tracker.record_discard(2, 4)  # 5m
        tracker.update_features(own_hand=[], self_seat=0)

        # 4m and 6m should be more dangerous
        assert tracker.riichi_danger[3] > 0  # 4m
        assert tracker.riichi_danger[5] > 0  # 6m

    def test_safe_tile_recommendation(self, tracker):
        """get_safe_tiles should return tiles with high safety scores."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])
        tracker.record_riichi(1)
        tracker.record_discard(1, 5)  # 6m after riichi — genbutsu
        tracker.update_features(own_hand=[], self_seat=0)

        safe = tracker.get_safe_tiles(threshold=0.5)
        assert 5 in safe  # 6m should be safe (genbutsu)

    def test_dangerous_tile_recommendation(self, tracker):
        """get_dangerous_tiles should return tiles with high danger scores."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[])
        tracker.record_riichi(2)
        tracker.record_discard(2, 4)  # 5m
        tracker.update_features(own_hand=[], self_seat=0)

        dangerous = tracker.get_dangerous_tiles(threshold=0.3)
        # 4m and 6m should be dangerous
        assert 3 in dangerous or 5 in dangerous

    def test_reset(self, tracker):
        """Reset should clear all tracked state."""
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[4])
        tracker.record_discard(0, 10)
        tracker.record_riichi(1)
        tracker.update_features(own_hand=[], self_seat=2)

        tracker.reset()

        assert tracker.visible_counts[10] == 0
        assert tracker.visible_counts[4] == 0
        assert not any(tracker.riichi_players)


class TestSujiGroups:
    def test_suji_groups_complete(self):
        """Suji groups should cover all numbered suits."""
        all_tiles = set()
        for group in SUJI_GROUPS:
            all_tiles.update(group)

        # Should cover all 27 numbered suit tiles
        expected = set(range(27))
        assert all_tiles == expected

    def test_suji_groups_structure(self):
        """Each suji group should have 3 tiles in the same suit."""
        for group in SUJI_GROUPS:
            assert len(group) == 3
            # All tiles should be in the same suit
            suits = [t // 9 for t in group]
            assert len(set(suits)) == 1
            # Tiles should be 3 apart (suji pattern)
            assert group[1] - group[0] == 3
            assert group[2] - group[1] == 3