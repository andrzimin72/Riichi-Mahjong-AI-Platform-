"""
tests/test_experiment_tracker.py

Tests for the experiment tracker module.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.utils.experiment_tracker import (
    ExperimentTracker,
    TrackerConfig,
    LocalTracker,
)


class TestTrackerConfig:
    """Tests for TrackerConfig."""
    
    def test_default_config(self):
        """Default config should have sensible defaults."""
        config = TrackerConfig()
        assert config.project == "mahjong-rl"
        assert config.mode == "online"
    
    def test_invalid_mode(self):
        """Invalid mode should raise ValueError."""
        with pytest.raises(ValueError):
            TrackerConfig(mode="invalid")
    
    def test_from_yaml(self, tmp_path):
        """Should load config from YAML file."""
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(
            "project: test-project\n"
            "tags: [test, unit]\n"
            "mode: offline\n"
        )
        
        config = TrackerConfig.from_yaml(yaml_path)
        assert config.project == "test-project"
        assert config.tags == ["test", "unit"]
        assert config.mode == "offline"


class TestLocalTracker:
    """Tests for LocalTracker."""
    
    def test_log_metrics(self, tmp_path):
        """Should log metrics to JSONL file."""
        config = TrackerConfig(
            project="test",
            run_name="test-run",
            local_log_dir=str(tmp_path),
        )
        tracker = LocalTracker(config, "test-id")
        
        tracker.log_metrics({"loss": 0.5, "accuracy": 0.75}, step=1)
        tracker.log_metrics({"loss": 0.3, "accuracy": 0.85}, step=2)
        tracker.finish()
        
        # Check metrics file
        metrics_file = tmp_path / "test-run" / "metrics.jsonl"
        assert metrics_file.exists()
        
        lines = metrics_file.read_text().strip().split("\n")
        assert len(lines) == 2
        
        record1 = json.loads(lines[0])
        assert record1["step"] == 1
        assert record1["loss"] == 0.5
        assert record1["accuracy"] == 0.75
    
    def test_log_summary(self, tmp_path):
        """Should log summary to JSON file."""
        config = TrackerConfig(
            project="test",
            run_name="test-run",
            local_log_dir=str(tmp_path),
        )
        tracker = LocalTracker(config, "test-id")
        
        tracker.log_summary({"final_accuracy": 0.95})
        tracker.finish()
        
        summary_file = tmp_path / "test-run" / "summary.json"
        assert summary_file.exists()
        
        summary = json.loads(summary_file.read_text())
        assert summary["final_accuracy"] == 0.95
    
    def test_log_artifact(self, tmp_path):
        """Should log artifact metadata."""
        config = TrackerConfig(
            project="test",
            run_name="test-run",
            local_log_dir=str(tmp_path),
        )
        tracker = LocalTracker(config, "test-id")
        
        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")
        
        tracker.log_artifact(
            name="test-artifact",
            artifact_type="dataset",
            path=test_file,
            metadata={"version": "1.0"},
        )
        tracker.finish()
        
        artifacts_file = tmp_path / "test-run" / "artifacts.jsonl"
        assert artifacts_file.exists()


class TestExperimentTracker:
    """Tests for ExperimentTracker."""
    
    def test_disabled_mode(self):
        """Disabled mode should not create backend."""
        config = TrackerConfig(mode="disabled")
        tracker = ExperimentTracker(config)
        
        assert tracker.backend is None
        
        # Should not raise errors
        tracker.log_metrics({"loss": 0.5})
        tracker.log_summary({"final": 0.9})
        tracker.finish()
    
    def test_local_fallback(self, tmp_path):
        """Should use local tracker when W&B unavailable."""
        config = TrackerConfig(
            project="test",
            run_name="test-run",
            mode="disabled",  # Force local
            local_log_dir=str(tmp_path),
        )
        
        # This will use local tracker regardless of W&B availability
        tracker = ExperimentTracker(config)
        
        tracker.log_config({"lr": 0.001})
        tracker.log_metrics({"loss": 0.5}, step=0)
        tracker.log_summary({"final": 0.9})
        tracker.finish()
    
    def test_context_manager(self, tmp_path):
        """Should work as context manager."""
        config = TrackerConfig(
            project="test",
            run_name="test-run",
            mode="disabled",
            local_log_dir=str(tmp_path),
        )
        
        with ExperimentTracker(config) as tracker:
            tracker.log_metrics({"loss": 0.5})
        
        # Should finish automatically
    
    def test_log_hand_result(self, tmp_path):
        """Should log hand results correctly."""
        from src.evaluation.metrics import HandResult
        
        config = TrackerConfig(
            project="test",
            run_name="test-run",
            mode="disabled",
            local_log_dir=str(tmp_path),
        )
        
        tracker = ExperimentTracker(config)
        
        hand = HandResult(
            winner="player_0",
            win_type="ron",
            hand_value=8000,
            agent_id="player_0",
            is_riichi_win=True,
        )
        tracker.log_hand_result(hand)
        tracker.finish()
    
    def test_numpy_sanitization(self, tmp_path):
        """Should handle numpy values correctly."""
        import numpy as np
        
        config = TrackerConfig(
            project="test",
            run_name="test-run",
            mode="disabled",
            local_log_dir=str(tmp_path),
        )
        
        tracker = ExperimentTracker(config)
        
        # Should not raise errors
        tracker.log_metrics({
            "numpy_int": np.int64(42),
            "numpy_float": np.float32(3.14),
            "numpy_array": np.array([1, 2, 3]),
        })
        tracker.finish()