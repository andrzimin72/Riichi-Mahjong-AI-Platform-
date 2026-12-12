"""
rank_filter.py

Filters MJAI logs based on player rank (dan/kyu level).

This module ensures we only train on games from high-skill players,
which significantly improves the quality of Behavioral Cloning data.

Rank System (Tenhou):
    0:     初心 (Shoshin - Beginner)
    10-18: 九級→一級 (9kyu → 1kyu)
    20:    初段 (Shodan - 1 dan)
    21:    二段 (Nidan - 2 dan)
    22:    三段 (Sandan - 3 dan)
    23:    四段 (Yondan - 4 dan)
    24:    五段 (Godan - 5 dan)
    25:    六段 (Rokudan - 6 dan)
    26:    七段 (Nanadan - 7 dan)
    27:    八段 (Hachidan - 8 dan)
    28:    九段 (Kyūdan - 9 dan)
    29:    十段 (Jūdan - 10 dan)
    30:    天鳳位 (Tenhoui - Phoenix)

Usage:
    from src.data_pipeline.rank_filter import RankFilter, RankConfig
    
    config = RankConfig(min_rank=26)  # 7-dan or higher
    rank_filter = RankFilter(config)
    
    # Check if a game should be included
    if rank_filter.should_include_game(game_metadata):
        # Process the game
        ...
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


# ==========================================
# Rank Constants
# ==========================================
RANK_SHOSHIN = 0        # Beginner
RANK_9KYU = 10          # 9 kyu (lowest kyu)
RANK_1KYU = 18          # 1 kyu (highest kyu)
RANK_SHODAN = 20        # 1 dan
RANK_NIDAN = 21         # 2 dan
RANK_SANDAN = 22        # 3 dan
RANK_YONDAN = 23        # 4 dan
RANK_GODAN = 24         # 5 dan
RANK_ROKUDAN = 25       # 6 dan
RANK_NANADAN = 26       # 7 dan
RANK_HACHIDAN = 27      # 8 dan
RANK_KYUDAN = 28        # 9 dan
RANK_JUDAN = 29         # 10 dan (top rank)
RANK_TENHOU = 30        # Phoenix (legendary)

# Human-readable rank names
RANK_NAMES = {
    0: "初心",
    10: "九級", 11: "八級", 12: "七級", 13: "六級", 14: "五級",
    15: "四級", 16: "三級", 17: "二級", 18: "一級",
    20: "初段", 21: "二段", 22: "三段", 23: "四段", 24: "五段",
    25: "六段", 26: "七段", 27: "八段", 28: "九段", 29: "十段",
    30: "天鳳位",
}

# String aliases for rank names (case-insensitive)
RANK_ALIASES = {
    "shoshin": 0, "beginner": 0,
    "9kyu": 10, "9k": 10,
    "8kyu": 11, "8k": 11,
    "7kyu": 12, "7k": 12,
    "6kyu": 13, "6k": 13,
    "5kyu": 14, "5k": 14,
    "4kyu": 15, "4k": 15,
    "3kyu": 16, "3k": 16,
    "2kyu": 17, "2k": 17,
    "1kyu": 18, "1k": 18,
    "1dan": 20, "shodan": 20,
    "2dan": 21, "nidan": 21,
    "3dan": 22, "sandan": 22,
    "4dan": 23, "yondan": 23,
    "5dan": 24, "godan": 24,
    "6dan": 25, "rokudan": 25,
    "7dan": 26, "nanadan": 26,
    "8dan": 27, "hachidan": 27,
    "9dan": 28, "kyudan": 28,
    "10dan": 29, "judan": 29,
    "tenhou": 30, "tenhoui": 30, "phoenix": 30,
}


# ==========================================
# Configuration
# ==========================================
@dataclass
class RankConfig:
    """Configuration for rank-based filtering."""
    
    # Minimum rank to include (default: 7-dan)
    min_rank: int = RANK_NANADAN
    
    # What to do when rank info is missing:
    #   "include" - include the game (conservative)
    #   "exclude" - exclude the game (strict)
    missing_rank_policy: str = "include"
    
    # Require ALL players to meet the minimum rank (True)
    # or just the majority (False)
    require_all_players: bool = True
    
    # Path to external metadata file (optional)
    metadata_path: Optional[Path] = None
    
    # Enable filename-based rank extraction
    use_filename_ranks: bool = True
    
    # Enable in-log rank extraction
    use_log_ranks: bool = True
    
    def __post_init__(self):
        if self.missing_rank_policy not in ("include", "exclude"):
            raise ValueError(
                f"missing_rank_policy must be 'include' or 'exclude', "
                f"got {self.missing_rank_policy}"
            )
        if not (0 <= self.min_rank <= 30):
            raise ValueError(f"min_rank must be in [0, 30], got {self.min_rank}")


# ==========================================
# Game Metadata
# ==========================================
@dataclass
class GameMetadata:
    """Metadata about a single game (hanchan)."""
    game_id: str = ""
    player_ranks: List[int] = field(default_factory=lambda: [-1, -1, -1, -1])
    filename: str = ""
    source: str = "unknown"  # "log", "filename", "metadata", "unknown"
    
    @property
    def min_player_rank(self) -> int:
        """Get the minimum rank among all players."""
        valid_ranks = [r for r in self.player_ranks if r >= 0]
        return min(valid_ranks) if valid_ranks else -1
    
    @property
    def max_player_rank(self) -> int:
        """Get the maximum rank among all players."""
        valid_ranks = [r for r in self.player_ranks if r >= 0]
        return max(valid_ranks) if valid_ranks else -1
    
    @property
    def avg_player_rank(self) -> float:
        """Get the average rank among all players."""
        valid_ranks = [r for r in self.player_ranks if r >= 0]
        return sum(valid_ranks) / len(valid_ranks) if valid_ranks else -1.0
    
    @property
    def has_rank_info(self) -> bool:
        """Check if we have rank info for at least one player."""
        return any(r >= 0 for r in self.player_ranks)
    
    @property
    def all_ranks_known(self) -> bool:
        """Check if we have rank info for all players."""
        return all(r >= 0 for r in self.player_ranks)


# ==========================================
# Rank Filter
# ==========================================
class RankFilter:
    """
    Filters games based on player rank.
    
    Supports three sources of rank information:
        1. In-log metadata (start_game events)
        2. Filename conventions
        3. External metadata files
    
    Usage:
        config = RankConfig(min_rank=26)  # 7-dan
        rank_filter = RankFilter(config)
        
        # Extract metadata from a log file
        metadata = rank_filter.extract_metadata(log_path)
        
        # Decide whether to include the game
        if rank_filter.should_include(metadata):
            # Process the game
            ...
    """
    
    def __init__(self, config: Optional[RankConfig] = None):
        self.config = config or RankConfig()
        self._external_metadata: Dict[str, List[int]] = {}
        
        # Statistics
        self.stats = {
            "total_games": 0,
            "included_games": 0,
            "excluded_games": 0,
            "missing_rank_games": 0,
            "excluded_by_rank": 0,
        }
        
        # Load external metadata if configured
        if self.config.metadata_path:
            self._load_external_metadata(self.config.metadata_path)
    
    def _load_external_metadata(self, path: Path) -> None:
        """Load external metadata file (JSON format)."""
        if not path.exists():
            logger.warning(f"External metadata file not found: {path}")
            return
        
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Expected format: {"game_id": [rank0, rank1, rank2, rank3], ...}
            for game_id, ranks in data.items():
                if isinstance(ranks, list) and len(ranks) == 4:
                    self._external_metadata[game_id] = ranks
            
            logger.info(f"Loaded external metadata for {len(self._external_metadata)} games")
        except Exception as e:
            logger.error(f"Failed to load external metadata: {e}")
    
    def extract_metadata(self, log_path: Path) -> GameMetadata:
        """
        Extract game metadata from a log file.
        
        Tries multiple sources in priority order:
            1. External metadata file
            2. In-log metadata (start_game event)
            3. Filename convention
        """
        metadata = GameMetadata(filename=log_path.name)
        
        # Try external metadata first
        if log_path.stem in self._external_metadata:
            metadata.player_ranks = self._external_metadata[log_path.stem]
            metadata.source = "metadata"
            return metadata
        
        # Try in-log metadata
        if self.config.use_log_ranks:
            log_ranks = self._extract_ranks_from_log(log_path)
            if log_ranks is not None:
                metadata.player_ranks = log_ranks
                metadata.source = "log"
                return metadata
        
        # Try filename convention
        if self.config.use_filename_ranks:
            filename_ranks = self._extract_ranks_from_filename(log_path.name)
            if filename_ranks is not None:
                metadata.player_ranks = filename_ranks
                metadata.source = "filename"
                return metadata
        
        # No rank info found
        metadata.source = "unknown"
        return metadata
    
    def _extract_ranks_from_log(self, log_path: Path) -> Optional[List[int]]:
        """
        Extract player ranks from the log file.
        
        Looks for a 'start_game' event with rank information.
        Common formats:
            - {"type": "start_game", "ranks": [26, 27, 25, 28]}
            - {"type": "start_game", "players": [{"rank": 26}, ...]}
        """
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                # Only read first few lines (start_game should be near the top)
                for i, line in enumerate(f):
                    if i > 100:  # Don't scan too far
                        break
                    
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    
                    if event.get("type") != "start_game":
                        continue
                    
                    # Format 1: Direct ranks array
                    if "ranks" in event:
                        ranks = event["ranks"]
                        if isinstance(ranks, list) and len(ranks) == 4:
                            return [self._normalize_rank(r) for r in ranks]
                    
                    # Format 2: Players array with rank field
                    if "players" in event:
                        players = event["players"]
                        if isinstance(players, list) and len(players) == 4:
                            ranks = []
                            for player in players:
                                if isinstance(player, dict) and "rank" in player:
                                    ranks.append(self._normalize_rank(player["rank"]))
                                else:
                                    ranks.append(-1)
                            if all(r >= 0 for r in ranks):
                                return ranks
                    
                    # Format 3: Individual player rank fields
                    if all(f"player{i}_rank" in event for i in range(4)):
                        return [
                            self._normalize_rank(event[f"player{i}_rank"])
                            for i in range(4)
                        ]
        except Exception as e:
            logger.debug(f"Failed to extract ranks from log {log_path}: {e}")
        
        return None
    
    def _extract_ranks_from_filename(self, filename: str) -> Optional[List[int]]:
        """
        Extract player ranks from filename convention.
        
        Supported patterns:
            - game_7dan_6dan_8dan_7dan.jsonl
            - 2023-01-15_26_27_25_28.jsonl
            - hanchan_7_8_7_9.jsonl (numeric dans)
        """
        # Pattern 1: Named ranks (e.g., "7dan_6dan_8dan_7dan")
        named_pattern = re.compile(
            r"(\d+dan|10dan|[1-9]kyu|shodan|nidan|sandan|yondan|godan|"
            r"rokudan|nanadan|hachidan|kyudan|judan|tenhou)",
            re.IGNORECASE,
        )
        matches = named_pattern.findall(filename)
        if len(matches) >= 4:
            ranks = []
            for match in matches[:4]:
                rank_str = match.lower()
                if rank_str in RANK_ALIASES:
                    ranks.append(RANK_ALIASES[rank_str])
                else:
                    return None
            return ranks
        
        # Pattern 2: Numeric ranks (e.g., "26_27_25_28")
        numeric_pattern = re.compile(r"(\d{2})_(\d{2})_(\d{2})_(\d{2})")
        match = numeric_pattern.search(filename)
        if match:
            ranks = [int(x) for x in match.groups()]
            if all(0 <= r <= 30 for r in ranks):
                return ranks
        
        # Pattern 3: Simple dans (e.g., "7_8_7_9")
        simple_pattern = re.compile(r"_(\d)_(\d)_(\d)_(\d)[\._]")
        match = simple_pattern.search(filename)
        if match:
            dans = [int(x) for x in match.groups()]
            if all(1 <= d <= 10 for d in dans):
                return [19 + d for d in dans]  # Convert dan to numeric rank
        
        return None
    
    def _normalize_rank(self, rank: Union[int, str]) -> int:
        """Normalize a rank value to numeric form."""
        if isinstance(rank, int):
            return rank if 0 <= rank <= 30 else -1
        elif isinstance(rank, str):
            rank_str = rank.lower().strip()
            if rank_str in RANK_ALIASES:
                return RANK_ALIASES[rank_str]
            # Try parsing as integer
            try:
                return int(rank_str)
            except ValueError:
                return -1
        return -1
    
    def should_include(self, metadata: GameMetadata) -> bool:
        """
        Decide whether to include a game based on its metadata.
        
        Returns:
            True if the game should be included, False otherwise
        """
        self.stats["total_games"] += 1
        
        # Check if we have rank info
        if not metadata.has_rank_info:
            self.stats["missing_rank_games"] += 1
            include = self.config.missing_rank_policy == "include"
            if include:
                self.stats["included_games"] += 1
            else:
                self.stats["excluded_games"] += 1
            return include
        
        # Check rank requirements
        if self.config.require_all_players:
            # All players must meet the minimum rank
            if metadata.min_player_rank >= self.config.min_rank:
                self.stats["included_games"] += 1
                return True
            else:
                self.stats["excluded_by_rank"] += 1
                self.stats["excluded_games"] += 1
                return False
        else:
            # Majority of players must meet the minimum rank
            players_meeting_rank = sum(
                1 for r in metadata.player_ranks if r >= self.config.min_rank
            )
            if players_meeting_rank >= 3:  # At least 3 of 4 players
                self.stats["included_games"] += 1
                return True
            else:
                self.stats["excluded_by_rank"] += 1
                self.stats["excluded_games"] += 1
                return False
    
    def filter_files(self, log_paths: List[Path]) -> List[Path]:
        """
        Filter a list of log files based on rank.
        
        Args:
            log_paths: List of paths to MJAI log files
        
        Returns:
            List of paths that pass the rank filter
        """
        included = []
        
        for path in log_paths:
            metadata = self.extract_metadata(path)
            if self.should_include(metadata):
                included.append(path)
        
        return included
    
    def get_stats(self) -> Dict[str, Any]:
        """Get filtering statistics."""
        stats = self.stats.copy()
        if stats["total_games"] > 0:
            stats["inclusion_rate"] = stats["included_games"] / stats["total_games"]
            stats["exclusion_rate"] = stats["excluded_games"] / stats["total_games"]
        else:
            stats["inclusion_rate"] = 0.0
            stats["exclusion_rate"] = 0.0
        return stats
    
    def print_stats(self) -> None:
        """Print filtering statistics."""
        stats = self.get_stats()
        
        min_rank_name = RANK_NAMES.get(
            self.config.min_rank,
            f"rank_{self.config.min_rank}"
        )
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Rank Filter Statistics")
        logger.info(f"{'='*60}")
        logger.info(f"Minimum rank: {min_rank_name} ({self.config.min_rank})")
        logger.info(f"Policy for missing ranks: {self.config.missing_rank_policy}")
        logger.info(f"Require all players: {self.config.require_all_players}")
        logger.info(f"\nResults:")
        logger.info(f"  Total games scanned:    {stats['total_games']:>6,}")
        logger.info(f"  Included games:         {stats['included_games']:>6,} "
                    f"({stats['inclusion_rate']:.1%})")
        logger.info(f"  Excluded games:         {stats['excluded_games']:>6,} "
                    f"({stats['exclusion_rate']:.1%})")
        logger.info(f"    - Missing rank info:  {stats['missing_rank_games']:>6,}")
        logger.info(f"    - Below min rank:     {stats['excluded_by_rank']:>6,}")
        logger.info(f"{'='*60}")


# ==========================================
# Utility Functions
# ==========================================
def rank_to_string(rank: int) -> str:
    """Convert a numeric rank to a human-readable string."""
    if rank in RANK_NAMES:
        return RANK_NAMES[rank]
    elif 10 <= rank <= 18:
        kyu = 19 - rank
        return f"{kyu}級"
    elif 20 <= rank <= 29:
        dan = rank - 19
        return f"{dan}段"
    return f"rank_{rank}"


def string_to_rank(rank_str: str) -> int:
    """Convert a human-readable rank string to numeric form."""
    rank_str = rank_str.lower().strip()
    if rank_str in RANK_ALIASES:
        return RANK_ALIASES[rank_str]
    raise ValueError(f"Unknown rank string: {rank_str}")


# ==========================================
# Standalone Test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("🧪 Testing RankFilter...")
    print("=" * 60)
    
    # Test 1: Basic filtering
    print("\nTest 1: Basic filtering")
    config = RankConfig(min_rank=RANK_NANADAN)  # 7-dan
    rank_filter = RankFilter(config)
    
    # High-rank game
    metadata1 = GameMetadata(player_ranks=[26, 27, 28, 26])
    assert rank_filter.should_include(metadata1) is True
    print(f"  ✅ High-rank game [26,27,28,26]: included")
    
    # Low-rank game
    metadata2 = GameMetadata(player_ranks=[20, 21, 22, 23])
    assert rank_filter.should_include(metadata2) is False
    print(f"  ✅ Low-rank game [20,21,22,23]: excluded")
    
    # Mixed game (one low player)
    metadata3 = GameMetadata(player_ranks=[26, 27, 28, 20])
    assert rank_filter.should_include(metadata3) is False
    print(f"  ✅ Mixed game [26,27,28,20]: excluded (require_all=True)")
    
    # Test 2: Majority policy
    print("\nTest 2: Majority policy")
    config2 = RankConfig(min_rank=RANK_NANADAN, require_all_players=False)
    rank_filter2 = RankFilter(config2)
    
    # Mixed game (3 high, 1 low)
    metadata4 = GameMetadata(player_ranks=[26, 27, 28, 20])
    assert rank_filter2.should_include(metadata4) is True
    print(f"  ✅ Mixed game [26,27,28,20]: included (majority policy)")
    
    # Test 3: Filename extraction
    print("\nTest 3: Filename extraction")
    test_filenames = [
        ("game_7dan_8dan_7dan_9dan.jsonl", [26, 27, 26, 28]),
        ("hanchan_26_27_25_28.jsonl", [26, 27, 25, 28]),
        ("game_shodan_nidan_sandan_yondan.jsonl", [20, 21, 22, 23]),
        ("random_name.jsonl", None),
    ]
    
    for filename, expected in test_filenames:
        result = rank_filter._extract_ranks_from_filename(filename)
        if expected is None:
            assert result is None
            print(f"  ✅ '{filename}': no ranks extracted")
        else:
            assert result == expected, f"Expected {expected}, got {result}"
            print(f"  ✅ '{filename}': {result}")
    
    # Test 4: Rank string conversion
    print("\nTest 4: Rank string conversion")
    assert rank_to_string(26) == "七段"
    assert rank_to_string(30) == "天鳳位"
    assert string_to_rank("7dan") == 26
    assert string_to_rank("nanadan") == 26
    print(f"  ✅ Rank conversions work correctly")
    
    # Test 5: Statistics
    print("\nTest 5: Statistics")
    rank_filter.print_stats()
    
    print("\n" + "=" * 60)
    print("✅ All rank filter tests passed!")
    print("=" * 60)