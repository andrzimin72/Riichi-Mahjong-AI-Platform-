"""
tests/test_integration.py

End-to-end integration tests that verify the full pipeline works together.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_pipeline.dataset import MahjongBCDataset
from src.env.mahjong_env import MahjongMultiAgentEnv
from src.models.actor_critic import MahjongActorCritic


class TestEndToEndPipeline:
    """Integration tests for the full pipeline."""
    
    def test_bc_training_step(self, sample_numpy_dataset: tuple[Path, Path, Path]):
        """A single BC training step should work end-to-end."""
        states_path, actions_path, masks_path = sample_numpy_dataset
        
        # Create dataset
        dataset = MahjongBCDataset(
            states_path=states_path,
            actions_path=actions_path,
            masks_path=masks_path,
            validation_mode="none"
        )
        
        # Create model
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model.train()
        
        # Get a batch
        batch = dataset[0]
        obs = {
            "state": batch["state"].unsqueeze(0),
            "action_mask": batch["action_mask"].unsqueeze(0),
        }
        target_action = batch["target_action"].unsqueeze(0)
        
        # Forward pass
        masked_logits, value, probs = model(obs)
        
        # Compute loss
        criterion = torch.nn.CrossEntropyLoss()
        loss = criterion(masked_logits, target_action)
        
        # Backward pass
        loss.backward()
        
        # Check loss is finite
        assert torch.isfinite(loss)
        assert loss.item() > 0
    
    def test_env_with_model(self):
        """Environment should work with the model for inference."""
        # Create environment
        config = {
            "engine_type": "mock",
            "engine_kwargs": {"max_turns": 8},
        }
        env = MahjongMultiAgentEnv(config)
        
        # Create model
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model.eval()
        
        # Reset environment
        obs, info = env.reset(seed=42)
        
        # Use model to get action
        agent_id = list(obs.keys())[0]
        ob = obs[agent_id]
        
        with torch.no_grad():
            action, probs = model.get_action(ob, deterministic=True)
        
        # Action should be legal
        assert ob["action_mask"][action] == 1
        
        # Step environment
        action_dict = {agent_id: action}
        obs, rewards, terminated, truncated, info = env.step(action_dict)
        
        # Check outputs
        assert isinstance(rewards, dict)
        assert agent_id in rewards
    
    def test_full_episode_with_model(self):
        """Model should play a full episode in the environment."""
        # Create environment
        config = {
            "engine_type": "mock",
            "engine_kwargs": {"max_turns": 8},
        }
        env = MahjongMultiAgentEnv(config)
        
        # Create model
        model = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model.eval()
        
        # Reset
        obs, info = env.reset(seed=42)
        
        done = False
        steps = 0
        max_steps = 100
        
        while not done and steps < max_steps:
            # Get actions for all current actors
            action_dict = {}
            for agent_id, ob in obs.items():
                with torch.no_grad():
                    action, _ = model.get_action(ob, deterministic=True)
                action_dict[agent_id] = action
            
            # Step
            obs, rewards, terminated, truncated, info = env.step(action_dict)
            done = all(terminated.values())
            steps += 1
        
        # Should complete
        assert steps < max_steps
    
    def test_checkpoint_compatibility(self, temp_dir: Path):
        """Checkpoints should be loadable across model instances."""
        # Create and save model
        model1 = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        checkpoint_path = temp_dir / "test_checkpoint.pth"
        torch.save(model1.state_dict(), checkpoint_path)
        
        # Load into new model
        model2 = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 14))
        model2.load_state_dict(torch.load(checkpoint_path, weights_only=True))
        
        # Both models should produce same output
        obs = {
            "state": torch.randn(1, 34, 4, 14),
            "action_mask": torch.ones(1, 46, dtype=torch.int8),
        }
        
        model1.eval()
        model2.eval()
        
        with torch.no_grad():
            logits1, value1, probs1 = model1(obs)
            logits2, value2, probs2 = model2(obs)
        
        assert torch.allclose(logits1, logits2)
        assert torch.allclose(value1, value2)
        assert torch.allclose(probs1, probs2)