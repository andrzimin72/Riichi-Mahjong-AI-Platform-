"""
tests/test_data_pipeline.py

Tests for the data pipeline: parser, merger, and dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data_pipeline.dataset import MahjongBCDataset
from src.data_pipeline.mjai_parser import (
    MJAILogParser,
    parse_file,
    is_red_five,
    red_five_index,
    tile_id_to_red_five_index,
    RED_FIVE_MAN,
    RED_FIVE_PIN,
    RED_FIVE_SOU,
)
from src.data_pipeline.merge_chunks import discover_chunks, validate_chunk_matching


class TestMJAILogParser:
    def test_parser_initialization(self):
        parser = MJAILogParser()
        assert parser.state is not None
        assert parser.parse_errors == 0

    def test_tile_mapping(self):
        parser = MJAILogParser()

        assert parser.tile_to_id("1m") == 0
        assert parser.tile_to_id("9m") == 8
        assert parser.tile_to_id("1p") == 9
        assert parser.tile_to_id("9p") == 17
        assert parser.tile_to_id("1s") == 18
        assert parser.tile_to_id("9s") == 26

        assert parser.tile_to_id("E") == 27
        assert parser.tile_to_id("S") == 28
        assert parser.tile_to_id("W") == 29
        assert parser.tile_to_id("N") == 30

        assert parser.tile_to_id("P") == 31
        assert parser.tile_to_id("F") == 32
        assert parser.tile_to_id("C") == 33

        assert parser.tile_to_id("5mr") == parser.tile_to_id("5m")
        assert parser.tile_to_id("5pr") == parser.tile_to_id("5p")
        assert parser.tile_to_id("5sr") == parser.tile_to_id("5s")

    def test_parse_sample_log(self, sample_mjai_log: Path):
        states = []
        actions = []
        masks = []

        samples_count = parse_file(sample_mjai_log, states, actions, masks)

        assert samples_count > 0
        assert len(states) == samples_count
        assert len(actions) == samples_count
        assert len(masks) == samples_count

        # Updated: state shape is now (34, 4, 32)
        for state in states:
            assert state.shape == (34, 4, 32)
            assert state.dtype == np.float32

        for action in actions:
            assert 0 <= action < 46

        for mask in masks:
            assert mask.shape == (46,)
            assert mask.dtype == np.int8
            assert mask.sum() > 0

    def test_state_tensor_channels(self):
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 0, 1, 2]

        tensor = parser.state.build_state_tensor(0)

        # Updated: 32 channels
        assert tensor.shape == (34, 4, 32)

        # Channel 0: Hand tiles
        assert tensor[0, 0, 0] == 1.0
        assert tensor[0, 1, 0] == 1.0
        assert tensor[1, 0, 0] == 1.0
        assert tensor[2, 0, 0] == 1.0

    def test_response_context_channels(self):
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

        tensor = parser.state.build_state_tensor(
            actor=0,
            is_response_phase=True,
            last_discard=5,
            discarder=1,
        )

        assert tensor[5, :, 14].sum() > 0
        assert tensor[0, :, 14].sum() == 0
        assert tensor[0, 0, 15] == pytest.approx(0.5)
        assert tensor[0, 0, 17] == 1.0

    def test_game_context_channels(self):
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        parser.state.honba = 3
        parser.state.kyotaku = 2
        parser.state.wall_remaining = 35
        parser.state.bakaze = 28

        tensor = parser.state.build_state_tensor(actor=2)

        assert tensor[0, 0, 18] == pytest.approx(0.6)
        assert tensor[0, 0, 19] == pytest.approx(0.4)
        assert tensor[0, 0, 20] == pytest.approx(0.5)
        assert tensor[0, 0, 21] == pytest.approx(2/3)
        assert tensor[0, 0, 22] == pytest.approx(1.0)

    def test_game_context_channels_east_round(self):
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        parser.state.honba = 0
        parser.state.kyotaku = 0
        parser.state.wall_remaining = 70
        parser.state.bakaze = 27

        tensor = parser.state.build_state_tensor(actor=0)

        assert tensor[0, 0, 18] == pytest.approx(0.0)
        assert tensor[0, 0, 19] == pytest.approx(0.0)
        assert tensor[0, 0, 20] == pytest.approx(1.0)
        assert tensor[0, 0, 21] == pytest.approx(0.0)
        assert tensor[0, 0, 22] == pytest.approx(0.0)

    def test_game_context_honba_cap(self):
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        parser.state.honba = 10

        tensor = parser.state.build_state_tensor(actor=0)
        assert tensor[0, 0, 18] == pytest.approx(1.0)

    def test_red_five_channels_single(self):
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        parser.state.red_fives_held[0] = [True, False, False]

        tensor = parser.state.build_state_tensor(actor=0)

        assert tensor[0, 0, 23] == pytest.approx(1.0)
        assert tensor[0, 0, 24] == pytest.approx(0.0)
        assert tensor[0, 0, 25] == pytest.approx(0.0)

    def test_red_five_channels_multiple(self):
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        parser.state.red_fives_held[0] = [True, True, True]

        tensor = parser.state.build_state_tensor(actor=0)

        assert tensor[0, 0, 23] == pytest.approx(1.0)
        assert tensor[0, 0, 24] == pytest.approx(1.0)
        assert tensor[0, 0, 25] == pytest.approx(1.0)

    def test_red_five_channels_none(self):
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        parser.state.red_fives_held[0] = [False, False, False]

        tensor = parser.state.build_state_tensor(actor=0)

        assert tensor[0, 0, 23] == pytest.approx(0.0)
        assert tensor[0, 0, 24] == pytest.approx(0.0)
        assert tensor[0, 0, 25] == pytest.approx(0.0)

    def test_red_five_helper_functions(self):
        assert is_red_five("5mr") is True
        assert is_red_five("5pr") is True
        assert is_red_five("5sr") is True
        assert is_red_five("5m") is False
        assert is_red_five("1m") is False

        assert red_five_index("5mr") == RED_FIVE_MAN
        assert red_five_index("5pr") == RED_FIVE_PIN
        assert red_five_index("5sr") == RED_FIVE_SOU

        assert tile_id_to_red_five_index(4) == RED_FIVE_MAN
        assert tile_id_to_red_five_index(13) == RED_FIVE_PIN
        assert tile_id_to_red_five_index(22) == RED_FIVE_SOU
        assert tile_id_to_red_five_index(0) == -1

    def test_red_five_tracking_in_start_kyoku(self):
        parser = MJAILogParser()

        event = {
            "type": "start_kyoku",
            "bakaze": "E",
            "oya": 0,
            "honba": 0,
            "kyotaku": 0,
            "tehais": [
                ["1m", "2m", "3m", "4m", "5mr", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
                ["1p", "2p", "3p", "5pr", "5p", "6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s"],
                ["1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N"],
                ["P", "F", "C", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p"],
            ],
            "dora_marker": "5m",
        }

        parser._handle_start_kyoku(event)

        assert parser.state.red_fives_held[0] == [True, False, False]
        assert parser.state.red_fives_held[1] == [False, True, False]
        assert parser.state.red_fives_held[2] == [False, False, False]
        assert parser.state.red_fives_held[3] == [False, False, False]

    def test_belief_channels(self):
        """Belief channels (26-31) should be populated."""
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

        # Simulate some discards
        parser.state.belief_tracker.record_discard(1, 10)  # 2p
        parser.state.belief_tracker.record_discard(2, 10)  # 2p

        tensor = parser.state.build_state_tensor(actor=0)

        # Channel 26: Visible count should be non-zero for discarded tiles
        assert tensor[10, 0, 26] > 0  # 2p has been seen

        # Channel 27: Remaining probability should be < 1.0 for seen tiles
        assert tensor[10, 0, 27] < 1.0

        # All belief channels should be in valid range [0, 1]
        for ch in range(26, 32):
            assert tensor[:, :, ch].min() >= 0.0
            assert tensor[:, :, ch].max() <= 1.0

    def test_belief_tracker_integration(self):
        """Belief tracker should update on discards and riichi."""
        parser = MJAILogParser()
        parser.state.hands[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

        # Record some events
        parser.state.belief_tracker.record_discard(1, 4)  # 5m
        parser.state.belief_tracker.record_riichi(1)
        parser.state.belief_tracker.record_discard(1, 5)  # 6m (genbutsu)

        parser.state.belief_tracker.update_features(parser.state.hands[0], 0)
        features = parser.state.belief_tracker.get_features()

        assert features.shape == (34, 6)
        # 6m should be genbutsu (discarded by riichi player after riichi)
        assert features[5, 2] >= 0.9  # BELIEF_GENBUTSU


class TestDataset:
    def test_dataset_loading(self, sample_numpy_dataset: tuple[Path, Path, Path]):
        states_path, actions_path, masks_path = sample_numpy_dataset

        dataset = MahjongBCDataset(
            states_path=states_path,
            actions_path=actions_path,
            masks_path=masks_path,
            validation_mode="none",
        )

        assert len(dataset) == 100

    def test_dataset_getitem(self, sample_numpy_dataset: tuple[Path, Path, Path]):
        states_path, actions_path, masks_path = sample_numpy_dataset

        dataset = MahjongBCDataset(
            states_path=states_path,
            actions_path=actions_path,
            masks_path=masks_path,
            validation_mode="none",
        )

        sample = dataset[0]

        assert "state" in sample
        assert "action_mask" in sample
        assert "target_action" in sample

        # Updated: state shape is (34, 4, 32)
        assert sample["state"].shape == (34, 4, 32)
        assert sample["state"].dtype == torch.float32

        assert sample["action_mask"].shape == (46,)
        assert sample["action_mask"].dtype == torch.int8

        assert sample["target_action"].shape == ()
        assert sample["target_action"].dtype == torch.long

    def test_dataset_validation(self, sample_numpy_dataset: tuple[Path, Path, Path]):
        states_path, actions_path, masks_path = sample_numpy_dataset

        dataset = MahjongBCDataset(
            states_path=states_path,
            actions_path=actions_path,
            masks_path=masks_path,
            validation_mode="full",
        )

        assert len(dataset) == 100


class TestMerger:
    def test_chunk_discovery(self, temp_dir: Path):
        (temp_dir / "states_chunk_0.npy").touch()
        (temp_dir / "actions_chunk_0.npy").touch()
        (temp_dir / "masks_chunk_0.npy").touch()
        (temp_dir / "states_chunk_1.npy").touch()
        (temp_dir / "actions_chunk_1.npy").touch()
        (temp_dir / "masks_chunk_1.npy").touch()

        state_ids, action_ids, mask_ids = discover_chunks(temp_dir)

        assert len(state_ids) == 2
        assert len(action_ids) == 2
        assert len(mask_ids) == 2

    def test_chunk_validation(self):
        state_ids = ["0", "1", "2"]
        action_ids = ["0", "1", "2"]
        mask_ids = ["0", "1", "2"]

        valid_ids = validate_chunk_matching(state_ids, action_ids, mask_ids)

        assert len(valid_ids) == 3
        assert valid_ids == ["0", "1", "2"]

    def test_chunk_validation_mismatch(self):
        state_ids = ["0", "1", "2"]
        action_ids = ["0", "1"]
        mask_ids = ["0", "1", "2"]

        valid_ids = validate_chunk_matching(state_ids, action_ids, mask_ids)

        assert len(valid_ids) == 2
        assert "0" in valid_ids
        assert "1" in valid_ids