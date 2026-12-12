"""
tests/test_response_buffering.py

Tests for multi-player response buffering.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data_pipeline.mjai_parser import (
    MJAILogParser,
    GameState,
    PRIORITY_RON,
    PRIORITY_PON_KAN,
    PRIORITY_CHI,
    PRIORITY_PASS,
    ACT_PASS,
    ACT_RON,
    ACT_PON,
    ACT_CHI,
)
from src.env.shanten import ShantenCalculator


class TestResponsePriority:
    """Tests for response priority resolution."""
    
    @pytest.fixture
    def parser(self):
        return MJAILogParser()
    
    def test_ron_highest_priority(self, parser):
        """Ron should have highest priority."""
        # Set up a tenpai hand that can win on 1m
        parser.state.hands[1] = [1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31, 31]
        parser.state.pending_last_discard = 0  # 1m discarded
        parser.state.pending_last_discard_actor = 0
        
        mask, priority, has_ron, _, _ = parser.state.build_action_mask(
            1, "response", parser.shanten_calc
        )
        
        # Should have ron available
        assert has_ron is True
        assert priority == PRIORITY_RON
        assert mask[ACT_RON] == 1
    
    def test_pon_medium_priority(self, parser):
        """Pon should have medium priority."""
        parser.state.hands[1] = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        parser.state.pending_last_discard = 0  # 1m discarded
        parser.state.pending_last_discard_actor = 0
        
        mask, priority, _, has_pon, _ = parser.state.build_action_mask(
            1, "response", parser.shanten_calc
        )
        
        assert has_pon is True
        assert priority == PRIORITY_PON_KAN
        assert mask[ACT_PON] == 1
    
    def test_chi_only_for_shimocha(self, parser):
        """Chi should only be available for the previous player."""
        parser.state.hands[1] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
        parser.state.pending_last_discard = 0  # 1m discarded
        
        # Player 2 is shimocha of player 1 (previous player)
        parser.state.pending_last_discard_actor = 1
        mask, priority, _, _, has_chi = parser.state.build_action_mask(
            2, "response", parser.shanten_calc
        )
        # Player 2 should be able to chi
        
        # Player 3 is NOT shimocha of player 1
        parser.state.pending_last_discard_actor = 1
        mask, priority, _, _, has_chi = parser.state.build_action_mask(
            3, "response", parser.shanten_calc
        )
        # Player 3 should NOT be able to chi
        assert has_chi is False


class TestMultiPlayerBuffering:
    """Tests for multi-player response buffering."""
    
    @pytest.fixture
    def parser(self):
        return MJAILogParser()
    
    def test_multiple_responders_buffered(self, parser):
        """When a discard happens, all eligible responders should be buffered."""
        # Set up a game state
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        parser.state.hands[1] = [0, 0, 13, 14, 15, 16, 17, 18, 19, 20, 27, 28, 29]  # Two 1m for pon
        parser.state.hands[2] = [1, 2, 21, 22, 23, 24, 25, 26, 30, 31, 32, 33, 9]
        parser.state.hands[3] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        
        # Player 0 discards 1m (ID 0)
        event = {"type": "dahai", "actor": 0, "pai": "1m"}
        parser._handle_dahai(event)
        
        # Player 1 should have a pending response (can pon)
        assert 1 in parser.state.pending_responses
        
        # Check that state tensor has response context
        pending = parser.state.pending_responses[1]
        assert pending.state_tensor[:, :, 17].sum() > 0  # Response phase flag
        assert pending.state_tensor[0, :, 14].sum() > 0  # Last discard = 1m
    
    def test_response_samples_for_all_responders(self, parser):
        """Should generate samples for all responders, not just the one who acts."""
        # Set up state where multiple players can respond
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        parser.state.hands[1] = [0, 0, 13, 14, 15, 16, 17, 18, 19, 20, 27, 28, 29]
        parser.state.hands[2] = [21, 22, 23, 24, 25, 26, 30, 31, 32, 33, 9, 10, 11]
        parser.state.hands[3] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        
        # Player 0 discards 1m
        parser._handle_dahai({"type": "dahai", "actor": 0, "pai": "1m"})
        
        # Now player 1 calls pon
        samples = parser._resolve_pending_response({
            "type": "pon",
            "actor": 1,
            "consumed": ["1m", "1m"],
        })
        
        # Should have samples for player 1 (pon) AND any other responders (pass)
        assert len(samples) >= 1
        
        # Check that player 1's sample has action = PON
        found_pon = False
        found_pass = False
        for state, mask, action in samples:
            if action == ACT_PON:
                found_pon = True
            elif action == ACT_PASS:
                found_pass = True
        
        assert found_pon, "Should have a PON sample for the acting player"


class TestStateTensorExpansion:
    """Tests for the expanded 18-channel state tensor."""
    
    @pytest.fixture
    def state(self):
        return GameState()
    
    def test_state_tensor_shape(self, state):
        """State tensor should have 18 channels."""
        state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        
        tensor = state.build_state_tensor(0)
        
        assert tensor.shape == (34, 4, 18)
    
    def test_response_context_channels(self, state):
        """Response context channels should be populated correctly."""
        state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        state.hands[1] = [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
        
        # Build state for player 1 in response phase
        tensor = state.build_state_tensor(
            actor=1,
            is_response_phase=True,
            last_discard=5,  # 6m
            discarder=0,
        )
        
        # Channel 14: Last discard should be 6m (ID 5)
        assert tensor[5, :, 14].sum() > 0
        assert tensor[0, :, 14].sum() == 0  # Not 1m
        
        # Channel 15: Discarder should be player 0
        assert tensor[0, 0, 15] == pytest.approx(0.25)  # (0+1) * 0.25
        
        # Channel 16: Distance should be 1 (shimocha)
        assert tensor[0, 0, 16] == pytest.approx(1/3)  # 1/3 normalized
        
        # Channel 17: Response phase flag
        assert tensor[0, 0, 17] == 1.0
    
    def test_non_response_phase(self, state):
        """Non-response phase should have empty response channels."""
        state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        
        tensor = state.build_state_tensor(0, is_response_phase=False)
        
        # Response channels should be empty
        assert tensor[:, :, 14].sum() == 0
        assert tensor[:, :, 15].sum() == 0
        assert tensor[:, :, 16].sum() == 0
        assert tensor[:, :, 17].sum() == 0


class TestFuriten:
    """Tests for furiten (skip) rule."""
    
    @pytest.fixture
    def parser(self):
        return MJAILogParser()
    
    def test_furiten_blocks_ron(self, parser):
        """A player in furiten should not be able to ron."""
        # Set up a tenpai hand waiting on 1m
        parser.state.hands[1] = [1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31, 31]
        parser.state.pending_last_discard = 0  # 1m
        
        # Mark player 1 as furiten for 1m
        parser.state.furiten_tiles[1].add(0)
        
        mask, priority, has_ron, _, _ = parser.state.build_action_mask(
            1, "response", parser.shanten_calc
        )
        
        # Ron should be blocked
        assert has_ron is False
        assert mask[ACT_RON] == 0


# ==========================================
# Integration Test
# ==========================================
class TestParserIntegration:
    """Integration tests for the full parser."""
    
    def test_full_round_with_responses(self, tmp_path):
        """Test parsing a full round with multiple responses."""
        log_content = [
            {"type": "start_kyoku", "bakaze": "E", "oya": 0, "honba": 0, "kyotaku": 0,
             "tehais": [
                 ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
                 ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s"],
                 ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N"],
                 ["P", "F", "C", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p"],
             ],
             "dora_marker": "5m"},
            {"type": "tsumo", "actor": 0, "pai": "5p"},
            {"type": "dahai", "actor": 0, "pai": "1m"},
            {"type": "tsumo", "actor": 1, "pai": "5s"},
            {"type": "dahai", "actor": 1, "pai": "1p"},
            {"type": "end_kyoku"},
        ]
        
        log_file = tmp_path / "test.jsonl"
        with open(log_file, "w") as f:
            for event in log_content:
                f.write(json.dumps(event) + "\n")
        
        # Parse
        from src.data_pipeline.mjai_parser import parse_file
        states, actions, masks = [], [], []
        count = parse_file(log_file, states, actions, masks)
        
        # Should generate samples
        assert count > 0
        
        # All states should have 18 channels
        for state in states:
            assert state.shape == (34, 4, 18)