"""
tests/test_environment.py

Tests for the environment: engine bridge, reward shaping, and Gymnasium wrapper.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.env.engine_bridge import (
    MockEngineBridge,
    create_engine_bridge,
    tile_to_id,
    id_to_tile,
)
from src.env.reward_shaping import MahjongRewardCalculator, RewardConfig
from src.env.mahjong_env import MahjongMultiAgentEnv


class TestTileMapping:
    """Tests for tile ID conversion."""
    
    def test_tile_to_id(self):
        """tile_to_id should convert MJAI strings to integers."""
        assert tile_to_id("1m") == 0
        assert tile_to_id("9s") == 26
        assert tile_to_id("E") == 27
        assert tile_to_id("C") == 33
    
    def test_id_to_tile(self):
        """id_to_tile should convert integers to MJAI strings."""
        assert id_to_tile(0) == "1m"
        assert id_to_tile(26) == "9s"
        assert id_to_tile(27) == "E"
        assert id_to_tile(33) == "C"
    
    def test_roundtrip(self):
        """tile_to_id and id_to_tile should be inverses."""
        for tile_str in ["1m", "5p", "9s", "E", "C"]:
            tile_id = tile_to_id(tile_str)
            recovered = id_to_tile(tile_id)
            assert recovered == tile_str


class TestMockEngineBridge:
    """Tests for the mock engine bridge."""
    
    def test_initialization(self):
        """MockEngineBridge should initialize correctly."""
        bridge = MockEngineBridge(max_turns=10)
        assert len(bridge.agent_ids) == 4
    
    def test_reset(self):
        """reset() should reset the game state."""
        bridge = MockEngineBridge(max_turns=10)
        bridge.reset(seed=42)
        
        assert bridge.current_turn == 0
        assert not bridge.is_game_over()
    
    def test_step(self):
        """step() should advance the game."""
        bridge = MockEngineBridge(max_turns=8)
        bridge.reset(seed=42)
        
        # Take a few steps
        for i in range(4):
            agent_id = bridge.agent_ids[i % 4]
            action = bridge.get_legal_actions(agent_id)[0]
            result = bridge.step(agent_id, action)
            
            assert len(result.next_acting_agents) > 0
        
        # After max_turns, game should be over
        for i in range(4, 8):
            agent_id = bridge.agent_ids[i % 4]
            action = bridge.get_legal_actions(agent_id)[0]
            result = bridge.step(agent_id, action)
        
        assert bridge.is_game_over()
    
    def test_state_tensor(self):
        """get_state_tensor should return correct shape."""
        bridge = MockEngineBridge()
        bridge.reset()
        
        state = bridge.get_state_tensor("player_0")
        
        assert state.shape == (34, 4, 14)
        assert state.dtype == np.float32
    
    def test_legal_actions(self):
        """get_legal_actions should return valid action IDs."""
        bridge = MockEngineBridge()
        bridge.reset()
        
        legal = bridge.get_legal_actions("player_0")
        
        assert len(legal) > 0
        for action in legal:
            assert 0 <= action < 46


class TestRewardCalculator:
    """Tests for the reward calculator."""
    
    def test_initialization(self):
        """RewardCalculator should initialize with default config."""
        calc = MahjongRewardCalculator()
        assert calc.config is not None
    
    def test_intermediate_reward(self):
        """Intermediate reward should track shanten/ukeire changes."""
        calc = MahjongRewardCalculator()
        calc.reset_hand()
        
        # First action: shanten 5, ukeire 10
        state1 = {
            "shanten": 5,
            "ukeire": 10,
            "riichi_status": [False, False, False, False],
            "actor_seat": 0,
            "is_safe_discard": False,
        }
        r1 = calc.calculate_intermediate_reward("p0", 5, state1)
        
        # Second action: shanten 3 (improved), ukeire 15 (improved)
        state2 = {
            "shanten": 3,
            "ukeire": 15,
            "riichi_status": [False, False, False, False],
            "actor_seat": 0,
            "is_safe_discard": False,
        }
        r2 = calc.calculate_intermediate_reward("p0", 5, state2)
        
        # Should get positive reward for improvement
        assert r2 > 0
    
    def test_hand_outcome_reward_win(self):
        """Winning a hand should give positive reward."""
        calc = MahjongRewardCalculator()
        
        hand_result = {
            "winner": "p0",
            "loser": None,
            "is_exhaustive": False,
            "hand_value": 8000,  # Mangan
            "tenpai_players": [],
        }
        
        reward = calc.calculate_hand_outcome_reward("p0", hand_result)
        
        # Should get win_reward + mangan_bonus
        assert reward > 0
        assert reward == pytest.approx(0.5 + 0.2, abs=0.01)
    
    def test_hand_outcome_reward_deal_in(self):
        """Dealing in should give negative reward."""
        calc = MahjongRewardCalculator()
        
        hand_result = {
            "winner": "p1",
            "loser": "p0",
            "is_exhaustive": False,
            "hand_value": 12000,  # Haneman
            "tenpai_players": [],
        }
        
        reward = calc.calculate_hand_outcome_reward("p0", hand_result)
        
        # Should get deal_in_penalty - haneman_bonus
        assert reward < 0
        assert reward == pytest.approx(-0.5 - 0.3, abs=0.01)
    
    def test_final_placement_reward(self):
        """Final placement reward should match rank."""
        calc = MahjongRewardCalculator()
        
        ranks = {"p0": 1, "p1": 2, "p2": 3, "p3": 4}
        
        assert calc.calculate_final_placement_reward("p0", ranks) == 1.0
        assert calc.calculate_final_placement_reward("p1", ranks) == 0.3
        assert calc.calculate_final_placement_reward("p2", ranks) == -0.3
        assert calc.calculate_final_placement_reward("p3", ranks) == -1.0


class TestMahjongMultiAgentEnv:
    """Tests for the Gymnasium environment."""
    
    def test_initialization(self):
        """Environment should initialize with mock engine."""
        config = {
            "engine_type": "mock",
            "engine_kwargs": {"max_turns": 8},
        }
        
        env = MahjongMultiAgentEnv(config)
        
        assert env.num_agents == 4
        assert env.action_space.n == 46
    
    def test_reset(self):
        """reset() should return valid observations."""
        config = {
            "engine_type": "mock",
            "engine_kwargs": {"max_turns": 8},
        }
        
        env = MahjongMultiAgentEnv(config)
        obs, info = env.reset(seed=42)
        
        assert len(obs) > 0
        
        for agent_id, ob in obs.items():
            assert "state" in ob
            assert "action_mask" in ob
            
            assert ob["state"].shape == (34, 4, 14)
            assert ob["action_mask"].shape == (46,)
            assert ob["action_mask"].sum() > 0
    
    def test_step(self):
        """step() should return valid outputs."""
        config = {
            "engine_type": "mock",
            "engine_kwargs": {"max_turns": 8},
        }
        
        env = MahjongMultiAgentEnv(config)
        obs, info = env.reset(seed=42)
        
        # Take a random legal action
        action_dict = {}
        for agent_id, ob in obs.items():
            mask = ob["action_mask"]
            legal = np.where(mask == 1)[0]
            action_dict[agent_id] = int(np.random.choice(legal))
        
        obs, rewards, terminated, truncated, info = env.step(action_dict)
        
        # Check output format
        assert isinstance(obs, dict)
        assert isinstance(rewards, dict)
        assert isinstance(terminated, dict)
        assert isinstance(truncated, dict)
        assert isinstance(info, dict)
        
        # Check all agents are present
        for agent_id in env.agent_ids:
            assert agent_id in rewards
            assert agent_id in terminated
            assert agent_id in truncated
    
    def test_full_episode(self):
        """Environment should run a full episode without errors."""
        config = {
            "engine_type": "mock",
            "engine_kwargs": {"max_turns": 8},
        }
        
        env = MahjongMultiAgentEnv(config)
        obs, info = env.reset(seed=42)
        
        done = False
        steps = 0
        max_steps = 100
        
        while not done and steps < max_steps:
            action_dict = {}
            for agent_id, ob in obs.items():
                mask = ob["action_mask"]
                legal = np.where(mask == 1)[0]
                action_dict[agent_id] = int(np.random.choice(legal))
            
            obs, rewards, terminated, truncated, info = env.step(action_dict)
            
            done = all(terminated.values())
            steps += 1
        
        # Should complete within max_steps
        assert steps < max_steps


class TestEngineBridgeFactory:
    """Tests for the engine bridge factory."""
    
    def test_create_mock_bridge(self):
        """Factory should create mock bridge."""
        bridge = create_engine_bridge("mock", max_turns=10)
        assert isinstance(bridge, MockEngineBridge)
    
    def test_create_unknown_bridge(self):
        """Factory should raise error for unknown engine."""
        with pytest.raises(ValueError, match="Unknown engine type"):
            create_engine_bridge("unknown_engine")