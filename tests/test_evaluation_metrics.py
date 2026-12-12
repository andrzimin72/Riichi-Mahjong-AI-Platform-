"""
tests/test_evaluation_metrics.py

Tests for the evaluation metrics module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.evaluation.metrics import (
    EvaluationMetrics,
    HandResult,
    GameResult,
    calculate_tenhou_pt,
    compare_metrics,
    TENHOU_UMA,
)


class TestTenhouPT:
    """Tests for Tenhou PT calculation."""
    
    def test_first_place_high_score(self):
        """1st place with high score should give high PT."""
        pt = calculate_tenhou_pt(1, 40000)
        expected = 20 + (40000 - 20000) / 1000  # 20 + 20 = 40
        assert pt == pytest.approx(expected)
    
    def test_first_place_low_score(self):
        """1st place with low score should still give positive PT."""
        pt = calculate_tenhou_pt(1, 25000)
        expected = 20 + (25000 - 20000) / 1000  # 20 + 5 = 25
        assert pt == pytest.approx(expected)
    
    def test_second_place(self):
        """2nd place should give moderate PT."""
        pt = calculate_tenhou_pt(2, 25000)
        expected = 10 + (25000 - 20000) / 1000  # 10 + 5 = 15
        assert pt == pytest.approx(expected)
    
    def test_third_place(self):
        """3rd place should give negative PT with low score."""
        pt = calculate_tenhou_pt(3, 15000)
        expected = -10 + (15000 - 20000) / 1000  # -10 - 5 = -15
        assert pt == pytest.approx(expected)
    
    def test_fourth_place(self):
        """4th place should give very negative PT."""
        pt = calculate_tenhou_pt(4, 5000)
        expected = -20 + (5000 - 20000) / 1000  # -20 - 15 = -35
        assert pt == pytest.approx(expected)
    
    def test_invalid_rank(self):
        """Invalid rank should raise ValueError."""
        with pytest.raises(ValueError):
            calculate_tenhou_pt(0, 25000)
        with pytest.raises(ValueError):
            calculate_tenhou_pt(5, 25000)


class TestHandResult:
    """Tests for HandResult dataclass."""
    
    def test_is_win(self):
        """is_win should correctly identify wins."""
        hand = HandResult(winner="player_0", agent_id="player_0")
        assert hand.is_win is True
        
        hand2 = HandResult(winner="player_1", agent_id="player_0")
        assert hand2.is_win is False
    
    def test_is_deal_in(self):
        """is_deal_in should correctly identify deal-ins."""
        hand = HandResult(loser="player_0", agent_id="player_0")
        assert hand.is_deal_in is True
        
        hand2 = HandResult(loser="player_1", agent_id="player_0")
        assert hand2.is_deal_in is False
    
    def test_was_in_riichi(self):
        """was_in_riichi should check if agent declared riichi."""
        hand = HandResult(
            agent_id="player_0",
            riichi_declared_by=["player_0", "player_2"],
        )
        assert hand.was_in_riichi is True
        
        hand2 = HandResult(
            agent_id="player_0",
            riichi_declared_by=["player_1", "player_2"],
        )
        assert hand2.was_in_riichi is False


class TestGameResult:
    """Tests for GameResult dataclass."""
    
    def test_tenhou_pt_property(self):
        """tenhou_pt property should calculate correctly."""
        game = GameResult(rank=1, final_score=35000)
        expected = 20 + (35000 - 20000) / 1000
        assert game.tenhou_pt == pytest.approx(expected)


class TestEvaluationMetrics:
    """Tests for EvaluationMetrics class."""
    
    @pytest.fixture
    def metrics(self):
        return EvaluationMetrics(agent_id="player_0")
    
    def test_record_hand_win(self, metrics):
        """Recording a win should update counters."""
        hand = HandResult(
            winner="player_0",
            win_type="tsumo",
            hand_value=8000,
            agent_id="player_0",
        )
        metrics.record_hand(hand)
        
        assert metrics.total_hands == 1
        assert metrics.wins == 1
        assert metrics.tsumo_wins == 1
        assert metrics.win_values == [8000]
    
    def test_record_hand_deal_in(self, metrics):
        """Recording a deal-in should update counters."""
        hand = HandResult(
            loser="player_0",
            hand_value=12000,
            agent_id="player_0",
        )
        metrics.record_hand(hand)
        
        assert metrics.total_hands == 1
        assert metrics.deal_ins == 1
        assert metrics.deal_in_values == [12000]
    
    def test_record_hand_exhaustive_tenpai(self, metrics):
        """Recording exhaustive draw with tenpai should update counters."""
        hand = HandResult(
            is_exhaustive=True,
            tenpai_players=["player_0"],
            agent_id="player_0",
        )
        metrics.record_hand(hand)
        
        assert metrics.total_hands == 1
        assert metrics.exhaustive_draws == 1
        assert metrics.tenpai_at_exhaustive == 1
    
    def test_record_game(self, metrics):
        """Recording a game should update game-level stats."""
        game = GameResult(rank=2, final_score=28000)
        metrics.record_game(game)
        
        assert metrics.total_games == 1
        assert metrics.ranks == [2]
        assert metrics.scores == [28000]
        assert metrics.tenhou_pts[0] == pytest.approx(calculate_tenhou_pt(2, 28000))
    
    def test_win_rate_calculation(self, metrics):
        """Win rate should be calculated correctly."""
        for _ in range(4):
            metrics.record_hand(HandResult(
                winner="player_0", agent_id="player_0", hand_value=1000
            ))
        for _ in range(6):
            metrics.record_hand(HandResult(agent_id="player_0"))
        
        summary = metrics.get_summary()
        assert summary["offensive"]["win_rate"] == pytest.approx(0.4)
    
    def test_deal_in_rate_calculation(self, metrics):
        """Deal-in rate should be calculated correctly."""
        for _ in range(3):
            metrics.record_hand(HandResult(
                loser="player_0", agent_id="player_0", hand_value=1000
            ))
        for _ in range(7):
            metrics.record_hand(HandResult(agent_id="player_0"))
        
        summary = metrics.get_summary()
        assert summary["defensive"]["deal_in_rate"] == pytest.approx(0.3)
    
    def test_win_deal_in_ratio(self, metrics):
        """Win/deal-in ratio should be calculated correctly."""
        for _ in range(6):
            metrics.record_hand(HandResult(
                winner="player_0", agent_id="player_0", hand_value=1000
            ))
        for _ in range(2):
            metrics.record_hand(HandResult(
                loser="player_0", agent_id="player_0", hand_value=1000
            ))
        
        summary = metrics.get_summary()
        assert summary["defensive"]["win_deal_in_ratio"] == pytest.approx(3.0)
    
    def test_riichi_metrics(self, metrics):
        """Riichi metrics should be tracked correctly."""
        # 5 riichi declarations, 3 wins, 1 deal-in
        for i in range(5):
            if i < 3:
                hand = HandResult(
                    winner="player_0",
                    win_type="ron",
                    hand_value=5000,
                    agent_id="player_0",
                    is_riichi_win=True,
                    riichi_declared_by=["player_0"],
                )
            elif i == 3:
                hand = HandResult(
                    loser="player_0",
                    hand_value=8000,
                    agent_id="player_0",
                    riichi_declared_by=["player_0"],
                )
            else:
                hand = HandResult(
                    agent_id="player_0",
                    riichi_declared_by=["player_0"],
                )
            metrics.record_hand(hand)
        
        summary = metrics.get_summary()
        assert summary["offensive"]["riichi_declarations"] == 5
        assert summary["offensive"]["riichi_wins"] == 3
        assert summary["offensive"]["riichi_success_rate"] == pytest.approx(0.6)
        assert summary["defensive"]["riichi_deal_ins"] == 1
        assert summary["defensive"]["riichi_deal_in_rate"] == pytest.approx(0.2)
    
    def test_empty_metrics(self, metrics):
        """Empty metrics should return empty dicts."""
        summary = metrics.get_summary()
        assert summary["placement"] == {}
        assert summary["offensive"] == {}
        assert summary["defensive"] == {}
    
    def test_save_load(self, metrics, tmp_path):
        """Metrics should be saveable and loadable."""
        # Add some data
        metrics.record_hand(HandResult(
            winner="player_0", agent_id="player_0", hand_value=5000
        ))
        metrics.record_game(GameResult(rank=1, final_score=30000))
        
        # Save
        save_path = tmp_path / "metrics.json"
        metrics.save(save_path)
        
        # Load
        loaded = EvaluationMetrics.load(save_path)
        
        assert loaded["agent_id"] == "player_0"
        assert loaded["placement"]["games_played"] == 1
        assert loaded["offensive"]["wins"] == 1
    
    def test_estimate_tenhou_rank(self, metrics):
        """Rank estimation should work correctly."""
        # Add games with varying PT
        for rank, score in [(1, 35000), (1, 40000), (2, 30000)]:
            metrics.record_game(GameResult(rank=rank, final_score=score))
        
        rank_est = metrics.estimate_tenhou_rank()
        assert "rank" in rank_est
        assert "umapt" in rank_est
        assert rank_est["umapt"] > 0  # Should be positive


class TestCompareMetrics:
    """Tests for metrics comparison."""
    
    def test_compare_basic(self):
        """Basic comparison should work."""
        metrics_a = EvaluationMetrics()
        metrics_b = EvaluationMetrics()
        
        # A: worse performance
        for _ in range(5):
            metrics_a.record_game(GameResult(rank=3, final_score=15000))
        
        # B: better performance
        for _ in range(5):
            metrics_b.record_game(GameResult(rank=1, final_score=35000))
        
        comparison = compare_metrics(metrics_a, metrics_b, "A", "B")
        
        # B should win on avg_rank (lower is better)
        assert comparison["avg_rank"]["winner"] == "B"
        # B should win on avg_tenhou_pt (higher is better)
        assert comparison["avg_tenhou_pt"]["winner"] == "B"