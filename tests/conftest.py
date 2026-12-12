"""
tests/conftest.py

Shared pytest fixtures for all test modules.
Provides temporary directories, sample data, and mock objects.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Generator

import numpy as np
import pytest
import torch


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_mjai_log(temp_dir: Path) -> Path:
    """Create a minimal MJAI JSONL log file for testing."""
    log_path = temp_dir / "test_log.jsonl"
    
    # Minimal game: 2 rounds, each with a few events
    events = [
        # Round 1
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "oya": 0,
            "honba": 0,
            "kyotaku": 0,
            "tehais": [
                ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
                ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s"],
                ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N"],
                ["P", "F", "C", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p"],
            ],
            "dora_marker": "5m",
        },
        {"type": "tsumo", "actor": 0, "pai": "5p"},
        {"type": "dahai", "actor": 0, "pai": "1m"},
        {"type": "tsumo", "actor": 1, "pai": "5s"},
        {"type": "dahai", "actor": 1, "pai": "1p"},
        {"type": "tsumo", "actor": 2, "pai": "P"},
        {"type": "dahai", "actor": 2, "pai": "1s"},
        {"type": "tsumo", "actor": 3, "pai": "2p"},
        {"type": "dahai", "actor": 3, "pai": "P"},
        {"type": "end_kyoku"},
        
        # Round 2
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "oya": 1,
            "honba": 1,
            "kyotaku": 0,
            "tehais": [
                ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
                ["1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s"],
                ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N"],
                ["P", "F", "C", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p"],
            ],
            "dora_marker": "5m",
        },
        {"type": "tsumo", "actor": 1, "pai": "5s"},
        {"type": "dahai", "actor": 1, "pai": "1p"},
        {"type": "end_kyoku"},
    ]
    
    with open(log_path, "w", encoding="utf-8") as f:
        for event in events:
            f.write(json.dumps(event) + "\n")
    
    return log_path


@pytest.fixture
def sample_numpy_dataset(temp_dir: Path) -> tuple[Path, Path, Path]:
    """Create minimal NumPy arrays for testing the dataset."""
    n_samples = 100
    
    states = np.random.randn(n_samples, 34, 4, 14).astype(np.float32)
    actions = np.random.randint(0, 46, size=n_samples, dtype=np.int64)
    masks = np.zeros((n_samples, 46), dtype=np.int8)
    
    # Make action 0 legal for all samples
    masks[:, 0] = 1
    # Make the target action legal
    for i in range(n_samples):
        masks[i, actions[i]] = 1
    
    states_path = temp_dir / "states.npy"
    actions_path = temp_dir / "actions.npy"
    masks_path = temp_dir / "masks.npy"
    
    np.save(states_path, states)
    np.save(actions_path, actions)
    np.save(masks_path, masks)
    
    return states_path, actions_path, masks_path


@pytest.fixture
def sample_model() -> torch.nn.Module:
    """Create a small model for testing."""
    from src.models.actor_critic import MahjongActorCritic
    
    model = MahjongActorCritic(
        num_actions=46,
        state_shape=(34, 4, 14),
        dropout_rate=0.0  # Disable dropout for deterministic testing
    )
    return model