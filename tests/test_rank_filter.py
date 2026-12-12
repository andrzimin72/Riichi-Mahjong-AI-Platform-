"""
tests/test_rank_filter.py

Tests for the rank filter module.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data_pipeline.rank_filter import (
    RankFilter,
    RankConfig,
    GameMetadata,
    rank_to_string,
    string_to_rank,
    RANK_NANADAN,
    RANK_SHODAN,
    RANK_JUDAN,
)


class TestRankConfig:
    """Tests for RankConfig."""
    
    def test_default_config(self):
        """Default config should be 7-dan minimum."""
        config = RankConfig()
        assert config.min_rank == RANK_NANADAN
        assert config.missing_rank_policy == "include"
        assert config.require_all_players is True
    
    def test_invalid_min_rank(self):
        """Invalid min_rank should raise ValueError."""
        with pytest.raises(ValueError):
            RankConfig(min_rank=50)
        
        with pytest.raises(ValueError):
            RankConfig(min_rank=-1)
    
    def test_invalid_policy(self):
        """Invalid missing_rank_policy should raise ValueError."""
        with pytest.raises(ValueError):
            RankConfig(missing_rank_policy="invalid")


class TestGameMetadata:
    """Tests for GameMetadata."""
    
    def test_min_player_rank(self):
        """min_player_rank should return the lowest rank."""
        metadata = GameMetadata(player_ranks=[26, 27, 25, 28])
        assert metadata.min_player_rank == 25
    
    def test_max_player_rank(self):
        """max_player_rank should return the highest rank."""
        metadata = GameMetadata(player_ranks=[26, 27, 25, 28])
        assert metadata.max_player_rank == 28
    
    def test_avg_player_rank(self):
        """avg_player_rank should return the average."""
        metadata = GameMetadata(player_ranks=[26, 27, 25, 28])
        assert metadata.avg_player_rank == pytest.approx(26.5)
    
    def test_has_rank_info(self):
        """has_rank_info should detect if any rank is known."""
        metadata1 = GameMetadata(player_ranks=[26, 27, 25, 28])
        assert metadata1.has_rank_info is True
        
        metadata2 = GameMetadata(player_ranks=[-1, -1, -1, -1])
        assert metadata2.has_rank_info is False
        
        metadata3 = GameMetadata(player_ranks=[26, -1, -1, -1])
        assert metadata3.has_rank_info is True


class TestRankFilter:
    """Tests for RankFilter."""
    
    @pytest.fixture
    def rank_filter(self):
        return RankFilter(RankConfig(min_rank=RANK_NANADAN))
    
    def test_include_high_rank_game(self, rank_filter):
        """Should include games where all players are high rank."""
        metadata = GameMetadata(player_ranks=[26, 27, 28, 29])
        assert rank_filter.should_include(metadata) is True
    
    def test_exclude_low_rank_game(self, rank_filter):
        """Should exclude games where any player is low rank."""
        metadata = GameMetadata(player_ranks=[26, 27, 20, 28])
        assert rank_filter.should_include(metadata) is False
    
    def test_exclude_all_low_rank(self, rank_filter):
        """Should exclude games where all players are low rank."""
        metadata = GameMetadata(player_ranks=[20, 21, 22, 23])
        assert rank_filter.should_include(metadata) is False
    
    def test_missing_rank_include_policy(self):
        """Should include games with missing rank when policy is 'include'."""
        config = RankConfig(min_rank=RANK_NANADAN, missing_rank_policy="include")
        rank_filter = RankFilter(config)
        
        metadata = GameMetadata(player_ranks=[-1, -1, -1, -1])
        assert rank_filter.should_include(metadata) is True
    
    def test_missing_rank_exclude_policy(self):
        """Should exclude games with missing rank when policy is 'exclude'."""
        config = RankConfig(min_rank=RANK_NANADAN, missing_rank_policy="exclude")
        rank_filter = RankFilter(config)
        
        metadata = GameMetadata(player_ranks=[-1, -1, -1, -1])
        assert rank_filter.should_include(metadata) is False
    
    def test_majority_policy(self):
        """Should use majority policy when require_all_players=False."""
        config = RankConfig(min_rank=RANK_NANADAN, require_all_players=False)
        rank_filter = RankFilter(config)
        
        # 3 high, 1 low
        metadata = GameMetadata(player_ranks=[26, 27, 28, 20])
        assert rank_filter.should_include(metadata) is True
        
        # 2 high, 2 low
        metadata2 = GameMetadata(player_ranks=[26, 27, 20, 21])
        assert rank_filter.should_include(metadata2) is False
    
    def test_filename_extraction_named(self, rank_filter):
        """Should extract ranks from named format."""
        result = rank_filter._extract_ranks_from_filename(
            "game_7dan_8dan_7dan_9dan.jsonl"
        )
        assert result == [26, 27, 26, 28]
    
    def test_filename_extraction_numeric(self, rank_filter):
        """Should extract ranks from numeric format."""
        result = rank_filter._extract_ranks_from_filename(
            "hanchan_26_27_25_28.jsonl"
        )
        assert result == [26, 27, 25, 28]
    
    def test_filename_extraction_no_match(self, rank_filter):
        """Should return None for non-matching filenames."""
        result = rank_filter._extract_ranks_from_filename("random_name.jsonl")
        assert result is None
    
    def test_log_extraction(self, tmp_path):
        """Should extract ranks from log start_game event."""
        log_content = [
            {
                "type": "start_game",
                "ranks": [26, 27, 28, 29],
            },
            {"type": "start_kyoku", "bakaze": "E", "oya": 0},
        ]
        
        log_file = tmp_path / "test.jsonl"
        with open(log_file, "w") as f:
            for event in log_content:
                f.write(json.dumps(event) + "\n")
        
        rank_filter = RankFilter(RankConfig(min_rank=RANK_NANADAN))
        result = rank_filter._extract_ranks_from_log(log_file)
        
        assert result == [26, 27, 28, 29]
    
    def test_external_metadata(self, tmp_path):
        """Should load and use external metadata file."""
        metadata_file = tmp_path / "metadata.json"
        metadata = {
            "game1": [26, 27, 28, 29],
            "game2": [20, 21, 22, 23],
        }
        with open(metadata_file, "w") as f:
            json.dump(metadata, f)
        
        config = RankConfig(
            min_rank=RANK_NANADAN,
            metadata_path=metadata_file,
        )
        rank_filter = RankFilter(config)
        
        # game1 should be included
        game1_meta = rank_filter.extract_metadata(tmp_path / "game1.jsonl")
        assert game1_meta.player_ranks == [26, 27, 28, 29]
        assert rank_filter.should_include(game1_meta) is True
        
        # game2 should be excluded
        game2_meta = rank_filter.extract_metadata(tmp_path / "game2.jsonl")
        assert game2_meta.player_ranks == [20, 21, 22, 23]
        assert rank_filter.should_include(game2_meta) is False
    
    def test_statistics(self, rank_filter):
        """Should track filtering statistics."""
        # Include some games
        for ranks in [[26, 27, 28, 29], [20, 21, 22, 23], [26, 27, 28, 20]]:
            metadata = GameMetadata(player_ranks=ranks)
            rank_filter.should_include(metadata)
        
        stats = rank_filter.get_stats()
        assert stats["total_games"] == 3
        assert stats["included_games"] == 1
        assert stats["excluded_games"] == 2
    
    def test_filter_files(self, tmp_path, rank_filter):
        """Should filter a list of files correctly."""
        # Create some test files with rank info in filenames
        files = [
            tmp_path / "game_7dan_8dan_7dan_9dan.jsonl",
            tmp_path / "game_1dan_2dan_3dan_4dan.jsonl",
            tmp_path / "game_8dan_8dan_8dan_8dan.jsonl",
        ]
        for f in files:
            f.touch()
        
        included = rank_filter.filter_files(files)
        
        assert len(included) == 2
        assert files[0] in included
        assert files[2] in included
        assert files[1] not in included


class TestRankConversion:
    """Tests for rank conversion functions."""
    
    def test_rank_to_string(self):
        """Should convert numeric ranks to strings."""
        assert rank_to_string(26) == "七段"
        assert rank_to_string(30) == "天鳳位"
        assert rank_to_string(20) == "初段"
    
    def test_string_to_rank(self):
        """Should convert strings to numeric ranks."""
        assert string_to_rank("7dan") == 26
        assert string_to_rank("nanadan") == 26
        assert string_to_rank("tenhou") == 30
        assert string_to_rank("shodan") == 20
    
    def test_string_to_rank_invalid(self):
        """Should raise ValueError for invalid strings."""
        with pytest.raises(ValueError):
            string_to_rank("invalid_rank")