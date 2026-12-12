"""
tests — Test suite for the Mahjong RL project.

This package contains comprehensive tests for all project components:
    - test_data_pipeline.py: Parser, dataset, merger tests
    - test_environment.py: Environment + engine bridge tests
    - test_models.py: Neural network tests
    - test_integration.py: End-to-end pipeline tests
    - test_shanten.py: Shanten calculator tests
    - test_response_buffering.py: Multi-player response tests
    - test_rank_filter.py: Rank filter tests
    - test_evaluation_metrics.py: Metrics tests
    - test_experiment_tracker.py: W&B tracker tests
    - test_curriculum.py: Curriculum tests
    - test_league.py: League tests
    - test_opponent_model.py: Opponent modeling tests
    - test_belief_tracker.py: Belief tracking tests
    - test_llm_director.py: LLM director tests

Running tests:
    # All tests
    pytest tests/ -v

    # Specific test file
    pytest tests/test_models.py -v

    # Specific test class
    pytest tests/test_models.py::TestMahjongActorCritic -v

    # With coverage
    pytest tests/ --cov=src --cov-report=html

    # Using the master runner
    ./tests/run_all_tests.sh

Shared fixtures (in conftest.py):
    - temp_dir: Temporary directory for test outputs
    - sample_mjai_log: Minimal MJAI JSONL log for testing
    - sample_numpy_dataset: Minimal NumPy arrays for dataset testing
    - sample_model: Small model for testing
"""

from __future__ import annotations

# Tests package is typically empty — pytest discovers tests automatically.
# This file exists to make the directory a proper Python package.

__all__: list[str] = []