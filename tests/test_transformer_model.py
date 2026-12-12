"""
tests/test_transformer_model.py

Tests for the Transformer-based Mahjong model.
"""

from __future__ import annotations

import pytest
import torch

from src.models.transformer_model import (
    MahjongTransformerModel,
    TileEmbedding,
    ChannelAwarePool,
    CHANNEL_GROUPS,
)


class TestTileEmbedding:
    @pytest.fixture
    def embedding(self):
        return TileEmbedding(
            num_tile_types=34,
            num_copies=4,
            num_channels=26,
            d_model=64,
        )
    
    def test_output_shape(self, embedding):
        state = torch.randn(2, 34, 4, 26)
        tokens = embedding(state)
        assert tokens.shape == (2, 34 * 4, 64)
    
    def test_empty_slots_use_null_token(self, embedding):
        # All-zero state → all tokens should be the null token
        state = torch.zeros(1, 34, 4, 26)
        tokens = embedding(state)
        # All tokens should be identical (the null token)
        assert torch.allclose(tokens[0, 0], tokens[0, 1])
        assert torch.allclose(tokens[0, 0], tokens[0, -1])
    
    def test_nonempty_slots_differ(self, embedding):
        state = torch.zeros(1, 34, 4, 26)
        state[0, 0, 0, 0] = 1.0  # Activate one slot
        state[0, 1, 0, 0] = 1.0  # Activate another
        tokens = embedding(state)
        # Active slots should differ from null
        assert not torch.allclose(tokens[0, 0], tokens[0, 135])


class TestChannelAwarePool:
    @pytest.fixture
    def pool(self):
        return ChannelAwarePool(d_model=64, num_groups=len(CHANNEL_GROUPS),
                                output_dim=64)
    
    def test_output_shape(self, pool):
        tokens = torch.randn(2, 136, 64)
        state = torch.randn(2, 34, 4, 26)
        pooled = pool(tokens, state)
        assert pooled.shape == (2, 64)
    
    def test_all_zero_state(self, pool):
        # Should not crash, should return finite values
        tokens = torch.randn(1, 136, 64)
        state = torch.zeros(1, 34, 4, 26)
        pooled = pool(tokens, state)
        assert torch.isfinite(pooled).all()


class TestMahjongTransformerModel:
    @pytest.fixture
    def model(self):
        return MahjongTransformerModel(
            num_actions=46,
            state_shape=(34, 4, 26),
            d_model=64,  # small for fast tests
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
        )
    
    def test_forward_shapes(self, model):
        obs = {
            "state": torch.randn(4, 34, 4, 26),
            "action_mask": torch.ones(4, 46, dtype=torch.int8),
        }
        logits, value, probs = model(obs)
        assert logits.shape == (4, 46)
        assert value.shape == (4,)
        assert probs.shape == (4, 46)
    
    def test_action_masking(self, model):
        obs = {
            "state": torch.randn(2, 34, 4, 26),
            "action_mask": torch.zeros(2, 46, dtype=torch.int8),
        }
        obs["action_mask"][:, 0] = 1
        obs["action_mask"][:, 34] = 1
        
        _, _, probs = model(obs)
        
        # Legal actions should have non-zero probability
        assert probs[0, 0].item() > 0.01
        assert probs[0, 34].item() > 0.01
        
        # Illegal actions should be ~0
        assert probs[0, 5].item() < 1e-5
        assert probs[0, 40].item() < 1e-5
        
        # Probabilities should sum to 1
        assert probs[0].sum().item() == pytest.approx(1.0, abs=1e-4)
    
    def test_get_action_deterministic(self, model):
        obs = {
            "state": torch.randn(34, 4, 26),
            "action_mask": torch.ones(46, dtype=torch.int8),
        }
        a1, _ = model.get_action(obs, deterministic=True)
        a2, _ = model.get_action(obs, deterministic=True)
        assert a1 == a2
    
    def test_parameter_count(self, model):
        counts = model.count_parameters()
        assert counts["total"] > 100_000
        assert counts["trainable"] == counts["total"]
    
    def test_gradient_flow(self, model):
        """Ensure gradients flow through the entire model."""
        obs = {
            "state": torch.randn(2, 34, 4, 26),
            "action_mask": torch.ones(2, 46, dtype=torch.int8),
        }
        logits, value, _ = model(obs)
        loss = logits.sum() + value.sum()
        loss.backward()
        
        # Check that all parameters have gradients
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"


class TestChannelGroups:
    def test_all_channels_covered(self):
        """Every channel 0-25 should appear in exactly one group."""
        all_channels = []
        for channels in CHANNEL_GROUPS.values():
            all_channels.extend(channels)
        assert sorted(all_channels) == list(range(26))
    
    def test_no_duplicate_channels(self):
        seen = set()
        for channels in CHANNEL_GROUPS.values():
            for c in channels:
                assert c not in seen, f"Channel {c} appears in multiple groups"
                seen.add(c)