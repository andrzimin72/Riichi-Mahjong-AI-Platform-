"""
tests/test_models.py

Tests for the neural network models.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.actor_critic import MahjongActorCritic


class TestMahjongActorCritic:
    """Tests for the standalone Actor-Critic model."""
    
    def test_initialization(self):
        """Model should initialize with correct architecture."""
        model = MahjongActorCritic(
            num_actions=46,
            state_shape=(34, 4, 14),
            dropout_rate=0.1
        )
        
        # Check layers exist
        assert hasattr(model, "conv1")
        assert hasattr(model, "conv2")
        assert hasattr(model, "conv3")
        assert hasattr(model, "policy_head")
        assert hasattr(model, "value_head")
    
    def test_forward_pass(self):
        """Forward pass should produce correct output shapes."""
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model.eval()
        
        batch_size = 4
        obs = {
            "state": torch.randn(batch_size, 34, 4, 14),
            "action_mask": torch.ones(batch_size, 46, dtype=torch.int8),
        }
        
        with torch.no_grad():
            masked_logits, value, probs = model(obs)
        
        assert masked_logits.shape == (batch_size, 46)
        assert value.shape == (batch_size,)
        assert probs.shape == (batch_size, 46)
    
    def test_action_masking(self):
        """Action masking should zero out illegal actions."""
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model.eval()
        
        batch_size = 2
        obs = {
            "state": torch.randn(batch_size, 34, 4, 14),
            "action_mask": torch.zeros(batch_size, 46, dtype=torch.int8),
        }
        
        # Only actions 0, 1, 34 are legal
        obs["action_mask"][:, 0] = 1
        obs["action_mask"][:, 1] = 1
        obs["action_mask"][:, 34] = 1
        
        with torch.no_grad():
            _, _, probs = model(obs)
        
        # Check illegal actions have ~0 probability
        for i in range(batch_size):
            assert probs[i, 0].item() > 0.01  # Legal
            assert probs[i, 1].item() > 0.01  # Legal
            assert probs[i, 34].item() > 0.01  # Legal
            
            # Illegal actions should be ~0
            assert probs[i, 5].item() < 1e-5
            assert probs[i, 10].item() < 1e-5
            assert probs[i, 40].item() < 1e-5
            
            # Probabilities should sum to 1
            assert probs[i].sum().item() == pytest.approx(1.0, abs=1e-5)
    
    def test_get_action_deterministic(self):
        """get_action with deterministic=True should return argmax."""
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model.eval()
        
        obs = {
            "state": torch.randn(34, 4, 14),
            "action_mask": torch.ones(46, dtype=torch.int8),
        }
        
        action1, _ = model.get_action(obs, deterministic=True)
        action2, _ = model.get_action(obs, deterministic=True)
        
        # Should return same action twice
        assert action1 == action2
    
    def test_get_action_stochastic(self):
        """get_action with deterministic=False should sample from distribution."""
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model.eval()
        
        obs = {
            "state": torch.randn(34, 4, 14),
            "action_mask": torch.ones(46, dtype=torch.int8),
        }
        
        # Run multiple times and collect actions
        actions = []
        for _ in range(100):
            action, _ = model.get_action(obs, deterministic=False)
            actions.append(action)
        
        # Should have some variety (not all the same)
        unique_actions = len(set(actions))
        assert unique_actions > 1
    
    def test_save_load_weights(self, temp_dir: Path):
        """Model should save and load weights correctly."""
        model1 = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        
        # Save weights
        weights_path = temp_dir / "test_weights.pth"
        torch.save(model1.state_dict(), weights_path)
        
        # Load into new model
        model2 = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model2.load_state_dict(torch.load(weights_path, weights_only=True))
        
        # Check weights match
        for (name1, param1), (name2, param2) in zip(
            model1.named_parameters(), model2.named_parameters()
        ):
            assert name1 == name2
            assert torch.allclose(param1, param2)
    
    def test_parameter_count(self):
        """Model should have reasonable parameter count."""
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        
        param_counts = model.count_parameters()
        
        assert param_counts["total"] > 1_000_000  # At least 1M params
        assert param_counts["trainable"] == param_counts["total"]
    
    def test_device_handling(self):
        """Model should handle CPU and GPU devices."""
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        
        # Test CPU
        model.to("cpu")
        obs = {
            "state": torch.randn(1, 34, 4, 14),
            "action_mask": torch.ones(1, 46, dtype=torch.int8),
        }
        
        with torch.no_grad():
            _, _, _ = model(obs)
        
        # Test GPU if available
        if torch.cuda.is_available():
            model.to("cuda")
            obs = {
                "state": torch.randn(1, 34, 4, 14, device="cuda"),
                "action_mask": torch.ones(1, 46, dtype=torch.int8, device="cuda"),
            }
            
            with torch.no_grad():
                _, _, _ = model(obs)