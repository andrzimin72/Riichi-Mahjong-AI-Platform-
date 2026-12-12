"""
tests/test_opponent_model.py

Tests for opponent modeling.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.opponent_model import (
    OpponentState,
    OpponentFeatureExtractor,
    OpponentEmbedder,
    OpponentContextFusion,
    OPPONENT_FEATURE_DIM,
    NUM_OPPONENTS,
)


class TestOpponentState:
    def test_initial_state(self):
        state = OpponentState(seat=1)
        assert state.seat == 1
        assert state.hands_played == 0
        assert state.wins == 0
        assert not state.is_riichi

    def test_record_action(self):
        from src.env.engine_bridge import ACT_RIICHI, ACT_PON, ACT_PASS
        state = OpponentState(seat=1)
        state.record_action(ACT_RIICHI)
        assert state.riichi_declarations == 1
        assert state.is_riichi

        state.record_action(ACT_PON)
        assert state.meld_calls == 1

        state.record_action(ACT_PASS, is_safe=True, is_threatened=True)
        assert state.safe_discards == 1
        assert state.threatened_discards == 1

    def test_record_hand_end(self):
        state = OpponentState(seat=1)
        state.record_hand_end(won=True, dealt_in=False, hand_value=8000, is_tsumo=True)
        assert state.hands_played == 1
        assert state.wins == 1
        assert state.tsumo_wins == 1
        assert state.total_hand_value == 8000

    def test_reset(self):
        state = OpponentState(seat=1)
        state.record_action(35)
        state.record_hand_end(won=True, dealt_in=False)
        state.reset()
        assert state.hands_played == 0
        assert state.wins == 0


class TestOpponentFeatureExtractor:
    @pytest.fixture
    def extractor(self):
        return OpponentFeatureExtractor()

    def test_extract_shape(self, extractor):
        states = [OpponentState(seat=i) for i in range(1, 4)]
        features = extractor.extract(states, self_seat=0, self_points=25000.0)
        assert features.shape == (3, OPPONENT_FEATURE_DIM)
        assert features.dtype == np.float32

    def test_extract_values_range(self, extractor):
        states = [OpponentState(seat=i) for i in range(1, 4)]
        states[0].points = 50000.0
        states[1].wins = 10
        states[1].hands_played = 10
        features = extractor.extract(states, self_seat=0, self_points=25000.0)

        # All features should be in valid ranges
        assert (features[:, :9] >= 0).all() and (features[:, :9] <= 1).all()
        assert (features[:, 10] >= -1).all() and (features[:, 10] <= 1).all()

    def test_wrong_number_of_opponents(self, extractor):
        states = [OpponentState(seat=1)]  # Only 1, need 3
        with pytest.raises(ValueError):
            extractor.extract(states, self_seat=0, self_points=25000.0)


class TestOpponentEmbedder:
    def test_forward_shape(self):
        embedder = OpponentEmbedder(input_dim=16, output_dim=32)
        features = torch.randn(4, 3, 16)
        embeddings = embedder(features)
        assert embeddings.shape == (4, 3, 32)

    def test_gradient_flow(self):
        embedder = OpponentEmbedder()
        features = torch.randn(2, 3, 16, requires_grad=False)
        embeddings = embedder(features)
        loss = embeddings.sum()
        loss.backward()
        for param in embedder.parameters():
            assert param.grad is not None


class TestOpponentContextFusion:
    def test_concat(self):
        fusion = OpponentContextFusion("concat")
        main = torch.randn(2, 512)
        opp = torch.randn(2, 3, 32)
        fused = fusion(main, opp)
        assert fused.shape == (2, 512 + 3 * 32)

    def test_mean_pool(self):
        fusion = OpponentContextFusion("mean_pool")
        main = torch.randn(2, 512)
        opp = torch.randn(2, 3, 32)
        fused = fusion(main, opp)
        assert fused.shape == (2, 512 + 32)

    def test_max_pool(self):
        fusion = OpponentContextFusion("max_pool")
        main = torch.randn(2, 512)
        opp = torch.randn(2, 3, 32)
        fused = fusion(main, opp)
        assert fused.shape == (2, 512 + 32)

    def test_invalid_strategy(self):
        with pytest.raises(ValueError):
            OpponentContextFusion("invalid")