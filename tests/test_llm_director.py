"""
tests/test_llm_director.py

Tests for the LLM Strategic Director.
"""

from __future__ import annotations

import pytest

from src.llm_director import (
    StrategicDirector,
    GameAnalyzer,
    StrategicAdvisor,
    StateSerializer,
    StateSnapshot,
    SemanticCache,
)
from src.llm_director.advisor import MockLLMClient


class TestStateSerializer:
    def test_serialize_basic(self):
        snapshot = StateSnapshot(
            hand=[0, 1, 2, 9, 10, 11],
            discards=[[], [], [], []],
            melds=[[], [], [], []],
            dora_indicators=[4],
            riichi_players=[False] * 4,
            honba=0, kyotaku=0, wall_remaining=60,
            bakaze=27, agent_seat=0,
            shanten=2, ukeire=10,
            has_red_five=[False, False, False],
            safe_tiles=[], dangerous_tiles=[],
        )
        serializer = StateSerializer()
        text = serializer.serialize(snapshot)
        assert "Game State" in text
        assert "Your Hand" in text
        assert "123m" in text
        assert "123p" in text

    def test_serialize_with_riichi(self):
        snapshot = StateSnapshot(
            hand=[0, 1, 2],
            discards=[[], [], [], []],
            melds=[[], [], [], []],
            dora_indicators=[],
            riichi_players=[False, True, False, False],
            honba=0, kyotaku=0, wall_remaining=50,
            bakaze=27, agent_seat=0,
            shanten=1, ukeire=5,
            has_red_five=[False, False, False],
            safe_tiles=[4], dangerous_tiles=[5],
        )
        serializer = StateSerializer()
        text = serializer.serialize(snapshot)
        assert "Riichi" in text
        assert "Safe tiles" in text
        assert "Dangerous tiles" in text


class TestSemanticCache:
    def test_exact_match(self):
        cache = SemanticCache(max_size=100)
        state = {"shanten": 2, "honba": 0, "wall_remaining": 50,
                 "riichi_players": [False]*4, "hand": [0, 1, 2]}
        cache.put(state, {"advice": "test"})
        result = cache.get(state)
        assert result is not None
        assert result["advice"] == "test"

    def test_similar_match(self):
        cache = SemanticCache(max_size=100, similarity_threshold=0.85)
        state1 = {"shanten": 2, "honba": 0, "wall_remaining": 50,
                  "riichi_players": [False]*4, "hand": [0, 1, 2],
                  "safe_tiles": [4], "dangerous_tiles": [5]}
        cache.put(state1, {"advice": "test"})

        state2 = dict(state1)
        state2["hand"] = [0, 1, 3]  # Slightly different
        result = cache.get(state2)
        assert result is not None  # Should match via similarity

    def test_dissimilar_miss(self):
        cache = SemanticCache(max_size=100)
        state1 = {"shanten": 0, "honba": 0, "wall_remaining": 60,
                  "riichi_players": [False]*4, "hand": [0, 1, 2]}
        cache.put(state1, {"advice": "test"})

        state2 = {"shanten": 5, "honba": 5, "wall_remaining": 5,
                  "riichi_players": [True]*3 + [False], "hand": [10, 11, 12]}
        result = cache.get(state2)
        assert result is None


class TestStrategicAdvisor:
    @pytest.fixture
    def advisor(self):
        return StrategicAdvisor(
            llm_client=MockLLMClient(),
            cache=SemanticCache(max_size=100),
        )

    def test_should_consult_riichi(self, advisor):
        assert advisor.should_consult([35, 0, 1, 34], {"riichi_players": [False]*4})

    def test_should_consult_opponent_riichi(self, advisor):
        assert advisor.should_consult([0, 1, 2, 34], {"riichi_players": [True, False, False, False]})

    def test_should_not_consult_normal(self, advisor):
        assert not advisor.should_consult(
            [0, 1, 2, 34],
            {"riichi_players": [False]*4, "wall_remaining": 50}
        )

    def test_get_advice(self, advisor):
        snapshot = StateSnapshot(
            hand=[0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31, 31],
            discards=[[], [], [], []], melds=[[], [], [], []],
            dora_indicators=[4], riichi_players=[False]*4,
            honba=0, kyotaku=0, wall_remaining=60,
            bakaze=27, agent_seat=0,
            shanten=0, ukeire=8,
            has_red_five=[False]*3,
            safe_tiles=[], dangerous_tiles=[],
            legal_actions=[0, 1, 2, 34, 35],
        )
        advice = advisor.get_advice(snapshot)
        assert advice is not None
        assert "recommended_strategy" in advice
        assert advice["source"] in ["llm", "cache", "fallback"]


class TestGameAnalyzer:
    def test_analyze_game(self):
        analyzer = GameAnalyzer(llm_client=MockLLMClient())
        game_result = {"agent_id": "player_0", "rank": 2, "final_score": 28000.0}
        metrics = {
            "total_hands": 8, "wins": 2, "deal_ins": 1,
            "riichi_declarations": 3, "win_rate": 0.25, "deal_in_rate": 0.125,
        }
        report = analyzer.analyze_game(game_result, metrics)
        assert report is not None
        assert len(report) > 0


class TestStrategicDirector:
    def test_mock_mode(self):
        director = StrategicDirector._mock_mode()
        assert director.analyzer is not None
        assert director.advisor is not None

    def test_analyze_game(self):
        director = StrategicDirector._mock_mode()
        game_result = {"agent_id": "player_0", "rank": 1, "final_score": 35000.0}
        metrics = {"total_hands": 8, "wins": 3, "deal_ins": 0,
                   "riichi_declarations": 2, "win_rate": 0.375, "deal_in_rate": 0.0}
        report = director.analyze_game(game_result, metrics)
        assert report is not None

    def test_get_advice(self):
        director = StrategicDirector._mock_mode()
        snapshot = StateSnapshot(
            hand=[0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31, 31],
            discards=[[], [], [], []], melds=[[], [], [], []],
            dora_indicators=[], riichi_players=[False]*4,
            honba=0, kyotaku=0, wall_remaining=60,
            bakaze=27, agent_seat=0,
            shanten=0, ukeire=8,
            has_red_five=[False]*3,
            safe_tiles=[], dangerous_tiles=[],
            legal_actions=[0, 1, 2, 34, 35],
        )
        advice = director.get_advice(snapshot)
        assert advice is not None