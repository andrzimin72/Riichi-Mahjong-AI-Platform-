"""
tests/test_league.py

Tests for league training.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.training.league import (
    LeagueConfig,
    LeagueManager,
    MatchmakingConfig,
    PolicySpec,
    build_league_policies,
)


class TestLeagueConfig:
    def test_default_config(self):
        config = LeagueConfig()
        assert not config.enabled
        assert config.num_league_exploiters == 2
        assert config.num_main_exploiters == 1

    def test_from_yaml(self, tmp_path):
        yaml_content = """
enabled: true
num_league_exploiters: 3
max_historical: 100
matchmaking:
  historical_weight: 0.6
  current_league_weight: 0.3
  self_play_weight: 0.1
"""
        path = tmp_path / "league.yaml"
        path.write_text(yaml_content)

        config = LeagueConfig.from_yaml(path)
        assert config.enabled
        assert config.num_league_exploiters == 3
        assert config.max_historical == 100
        assert config.matchmaking.historical_weight == 0.6


class TestMatchmakingConfig:
    def test_valid_weights(self):
        config = MatchmakingConfig(
            historical_weight=0.5,
            current_league_weight=0.3,
            self_play_weight=0.2,
        )
        assert abs(
            config.historical_weight + config.current_league_weight +
            config.self_play_weight - 1.0
        ) < 1e-6

    def test_invalid_weights(self):
        with pytest.raises(ValueError):
            MatchmakingConfig(
                historical_weight=0.5,
                current_league_weight=0.5,
                self_play_weight=0.5,  # Sum = 1.5
            )


class TestLeagueManager:
    @pytest.fixture
    def league(self, tmp_path):
        config = LeagueConfig(
            enabled=True,
            checkpoint_dir=str(tmp_path / "league"),
            max_historical=10,
        )
        return LeagueManager(config)

    def test_initialization(self, league):
        assert league.main_agent is not None
        assert len(league.league_exploiters) == 2
        assert len(league.main_exploiters) == 1
        assert len(league.historical_opponents) == 0

    def test_get_all_policy_ids(self, league):
        ids = league.get_all_policy_ids()
        assert "main_agent" in ids
        assert "league_exploiter_0" in ids
        assert "main_exploiter_0" in ids

    def test_sample_opponents_no_historical(self, league):
        opponents = league.sample_opponents(num_opponents=3, for_policy="main_agent")
        assert len(opponents) == 3
        # Should include self-play and current league agents
        assert "main_agent" in opponents or any(
            "exploiter" in opp for opp in opponents
        )

    def test_sample_opponents_with_historical(self, league):
        # Add historical opponents
        for i in range(5):
            league.historical_opponents.append(PolicySpec(
                policy_id=f"hist_{i}",
                agent_type="historical",
                win_rate=0.3 + i * 0.1,
            ))

        opponents = league.sample_opponents(num_opponents=10, for_policy="main_agent")
        assert len(opponents) == 10
        # Should include some historical opponents
        assert any("hist_" in opp for opp in opponents)

    def test_checkpoint_policy(self, league, tmp_path):
        # Create dummy checkpoint
        dummy = tmp_path / "dummy"
        dummy.mkdir()
        (dummy / "test.txt").write_text("test")

        hist = league.checkpoint_policy(
            "main_agent",
            str(dummy),
            metrics={"win_rate": 0.6},
        )

        assert hist is not None
        assert hist.agent_type == "historical"
        assert len(league.historical_opponents) == 1

    def test_pruning(self, league, tmp_path):
        # Add many historical opponents
        for i in range(20):
            league.historical_opponents.append(PolicySpec(
                policy_id=f"hist_{i}",
                agent_type="historical",
                win_rate=0.5,
                created_at_iteration=i,
            ))

        league.prune(max_historical=10)
        assert len(league.historical_opponents) <= 10

    def test_update_policy_metrics(self, league):
        league.update_policy_metrics("main_agent", win_rate=0.7, games_played=10)
        assert league.main_agent.win_rate > 0.5  # EMA updated
        assert league.main_agent.games_played == 10

    def test_save_load_state(self, league, tmp_path):
        league.current_iteration = 100
        league.update_policy_metrics("main_agent", win_rate=0.8, games_played=50)

        state_path = tmp_path / "state.json"
        league.save_state(str(state_path))

        new_league = LeagueManager(league.config)
        new_league.load_state(str(state_path))

        assert new_league.current_iteration == 100
        assert new_league.main_agent.win_rate == pytest.approx(
            league.main_agent.win_rate
        )


class TestBuildLeaguePolicies:
    def test_build_policies(self):
        config = LeagueConfig(
            enabled=True,
            num_league_exploiters=2,
            num_main_exploiters=1,
        )
        policies = build_league_policies(config)

        assert "main_agent" in policies
        assert "league_exploiter_0" in policies
        assert "league_exploiter_1" in policies
        assert "main_exploiter_0" in policies
        assert len(policies) == 4  # 1 main + 2 league + 1 main exploiter