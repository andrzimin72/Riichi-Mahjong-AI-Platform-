"""
tests/test_curriculum.py

Tests for curriculum learning.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.training.curriculum import (
    CurriculumConfig,
    CurriculumManager,
    CurriculumStage,
    TransitionCriteria,
    DEFAULT_STAGES,
    apply_curriculum_to_env_config,
)


class TestCurriculumStage:
    def test_default_stages_valid(self):
        """All default stages should have valid difficulty levels."""
        for i, stage in enumerate(DEFAULT_STAGES):
            assert stage.difficulty == i
            assert stage.name
            assert stage.description
            assert isinstance(stage.enabled_features, dict)

    def test_stage_features_complete(self):
        """Each stage should define the same feature keys."""
        expected_keys = {
            "allow_discards", "allow_melds", "allow_riichi",
            "allow_tsumo", "allow_ron", "opponents_active",
            "opponents_riichi", "honba_pressure",
        }
        for stage in DEFAULT_STAGES:
            assert set(stage.enabled_features.keys()) == expected_keys


class TestTransitionCriteria:
    def test_invalid_mode(self):
        with pytest.raises(ValueError):
            TransitionCriteria(mode="invalid")

    def test_valid_modes(self):
        for mode in ("fixed", "threshold", "combined"):
            c = TransitionCriteria(mode=mode)
            assert c.mode == mode


class TestCurriculumConfig:
    def test_default_config(self):
        config = CurriculumConfig()
        assert not config.enabled
        assert len(config.stages) == 5
        assert config.start_stage == 0

    def test_invalid_start_stage(self):
        with pytest.raises(ValueError):
            CurriculumConfig(start_stage=100)

    def test_empty_stages(self):
        with pytest.raises(ValueError):
            CurriculumConfig(stages=[])

    def test_from_yaml(self, tmp_path):
        yaml_content = {
            "enabled": True,
            "start_stage": 1,
            "criteria": {"mode": "fixed", "min_iterations": 7},
        }
        path = tmp_path / "curr.yaml"
        with open(path, "w") as f:
            yaml.dump(yaml_content, f)

        config = CurriculumConfig.from_yaml(path)
        assert config.enabled
        assert config.start_stage == 1
        assert config.criteria[0].min_iterations == 7

    def test_from_yaml_missing_file(self, tmp_path):
        config = CurriculumConfig.from_yaml(tmp_path / "missing.yaml")
        assert not config.enabled  # falls back to defaults


class TestCurriculumManager:
    def test_initial_state(self):
        config = CurriculumConfig(enabled=True)
        manager = CurriculumManager(config)
        assert manager.stage_index() == 0
        assert manager.current_stage().name == "tile_efficiency"
        assert not manager.is_final_stage()

    def test_fixed_advancement(self):
        config = CurriculumConfig(
            enabled=True,
            criteria=[TransitionCriteria(mode="fixed", min_iterations=3)],
        )
        manager = CurriculumManager(config)

        # Not enough iterations yet
        for _ in range(2):
            manager.update({})
            assert not manager.should_advance()

        # Now we have enough
        manager.update({})
        assert manager.should_advance()
        manager.advance()
        assert manager.stage_index() == 1

    def test_threshold_advancement(self):
        config = CurriculumConfig(
            enabled=True,
            criteria=[TransitionCriteria(
                mode="threshold",
                min_iterations=1,
                metric_name="episode_reward_mean",
                metric_threshold=10.0,
            )],
        )
        manager = CurriculumManager(config)

        # Low reward — no advance
        manager.update({"episode_reward_mean": 5.0})
        assert not manager.should_advance()

        # High reward — advance
        manager.update({"episode_reward_mean": 15.0})
        assert manager.should_advance()
        manager.advance()
        assert manager.stage_index() == 1

    def test_combined_advancement(self):
        config = CurriculumConfig(
            enabled=True,
            criteria=[TransitionCriteria(
                mode="combined",
                min_iterations=3,
                metric_name="episode_reward_mean",
                metric_threshold=10.0,
            )],
        )
        manager = CurriculumManager(config)

        # High reward, low iterations
        for _ in range(2):
            manager.update({"episode_reward_mean": 100.0})
            assert not manager.should_advance()

        # Low reward, enough iterations
        manager = CurriculumManager(config)
        for _ in range(5):
            manager.update({"episode_reward_mean": 1.0})
            assert not manager.should_advance()

        # Both conditions met
        manager = CurriculumManager(config)
        for _ in range(3):
            manager.update({"episode_reward_mean": 1.0})
        manager.update({"episode_reward_mean": 15.0})
        assert manager.should_advance()

    def test_final_stage_no_advance(self):
        config = CurriculumConfig(
            enabled=True,
            criteria=[TransitionCriteria(mode="fixed", min_iterations=1)],
        )
        manager = CurriculumManager(config)

        # Advance through all stages
        for _ in range(len(DEFAULT_STAGES) - 1):
            manager.update({})
            manager.advance()

        assert manager.is_final_stage()
        assert not manager.should_advance()
        assert manager.advance() is None

    def test_history_tracking(self):
        config = CurriculumConfig(
            enabled=True,
            criteria=[TransitionCriteria(mode="fixed", min_iterations=1)],
        )
        manager = CurriculumManager(config)

        manager.update({})
        manager.advance()
        manager.update({})
        manager.advance()

        history = manager.history()
        assert len(history) == 3  # start + 2 advances
        assert history[0]["event"] == "start"
        assert history[1]["event"] == "advance"
        assert history[2]["event"] == "advance"

    def test_state_dict_roundtrip(self):
        config = CurriculumConfig(
            enabled=True,
            criteria=[TransitionCriteria(mode="fixed", min_iterations=2)],
        )
        manager = CurriculumManager(config)

        manager.update({"episode_reward_mean": 5.0})
        manager.update({"episode_reward_mean": 10.0})
        manager.advance()

        state = manager.state_dict()

        new_manager = CurriculumManager(config)
        new_manager.load_state_dict(state)

        assert new_manager.stage_index() == manager.stage_index()
        assert new_manager.total_iterations() == manager.total_iterations()
        assert new_manager.iterations_at_stage() == manager.iterations_at_stage()


class TestApplyCurriculum:
    def test_disabled_curriculum(self):
        config = CurriculumConfig(enabled=False)
        manager = CurriculumManager(config)
        env_config = {"engine_type": "mock"}
        result = apply_curriculum_to_env_config(env_config, manager)
        # Should be unchanged
        assert result == env_config

    def test_enabled_curriculum(self):
        config = CurriculumConfig(enabled=True)
        manager = CurriculumManager(config)
        env_config = {"engine_type": "mock"}
        result = apply_curriculum_to_env_config(env_config, manager)

        assert "difficulty" in result
        assert "curriculum_stage" in result
        assert "enabled_features" in result
        assert result["difficulty"] == 0
        assert result["curriculum_stage"] == "tile_efficiency"
        assert result["enabled_features"]["allow_discards"] is True
        assert result["enabled_features"]["allow_melds"] is False

    def test_does_not_mutate_input(self):
        config = CurriculumConfig(enabled=True)
        manager = CurriculumManager(config)
        env_config = {"engine_type": "mock"}
        original = dict(env_config)

        apply_curriculum_to_env_config(env_config, manager)

        assert env_config == original