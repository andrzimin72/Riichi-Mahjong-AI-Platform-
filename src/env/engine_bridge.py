"""
engine_bridge.py

Abstraction layer between the RL environment and the underlying Mahjong game engine.

This module provides:
    - A clean abstract interface (EngineBridge) for engine operations
    - Tile ID conversion between MJAI strings and our 0-33 format
    - State tensor extraction (34 x 4 x 32 channels)
    - Legal action computation (with curriculum filtering)
    - Real shanten/ukeire calculation via ShantenCalculator
    - Opponent behavioral state tracking (for opponent modeling)
    - Mock engine for testing
    - mjx engine bridge (lazy-loaded)

State Tensor Channel Layout (34 x 4 x 32):
    Channels  0-3:   Hand tiles (one-hot per copy count, up to 4)
    Channels  4-7:   Visible discards from all players
    Channels  8-11:  Exposed melds from all players
    Channel   12:    Dora indicators
    Channel   13:    Riichi status (1.0 if any player is in riichi)
    Channel   14:    Last discarded tile (one-hot, response phase only)
    Channel   15:    Who discarded (seat encoding: (seat+1)*0.25)
    Channel   16:    Distance from discarder (normalized: 0, 1/3, 2/3, 1.0)
    Channel   17:    Is response phase flag (1.0 if in response phase)
    Channel   18:    Honba (repeat counter, normalized 0-1, capped at 5)
    Channel   19:    Kyotaku (riichi sticks, normalized 0-1, capped at 5)
    Channel   20:    Wall remaining (normalized 0-1, 70 tiles at start)
    Channel   21:    Player seat (normalized 0-1, 0=dealer, 3=last)
    Channel   22:    Round wind (0.0=East, 1.0=South)
    Channel   23:    Red 5m in AI's hand (1.0 if present, 0.0 otherwise)
    Channel   24:    Red 5p in AI's hand (1.0 if present, 0.0 otherwise)
    Channel   25:    Red 5s in AI's hand (1.0 if present, 0.0 otherwise)
    Channel   26:    Belief — visible count (normalized: count/4)
    Channel   27:    Belief — remaining probability ((4-visible)/4)
    Channel   28:    Belief — genbutsu safety (1.0 = 100% safe)
    Channel   29:    Belief — suji safety (1-4-7, 2-5-8, 3-6-9 patterns)
    Channel   30:    Belief — kabe safety (wall-based reasoning)
    Channel   31:    Belief — riichi wait danger (estimated)

Supported engines:
    - mock:       Mock engine for testing (does NOT play real Mahjong)
    - mjx:        JAX-based Riichi Mahjong engine (requires mjx installation)
    - pymahjong:  (Not yet implemented)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .shanten import ShantenCalculator

logger = logging.getLogger(__name__)


# ==========================================
# Constants
# ==========================================
NUM_TILE_TYPES = 34
NUM_ACTIONS = 46
NUM_CHANNELS = 32  # 14 base + 4 response + 5 game + 3 red five + 6 belief
STATE_SHAPE = (NUM_TILE_TYPES, 4, NUM_CHANNELS)

ACT_DISCARD_START = 0
ACT_DISCARD_END = 33
ACT_PASS = 34
ACT_RIICHI = 35
ACT_TSUMO = 36
ACT_RON = 37
ACT_CHI = 38
ACT_PON = 39
ACT_DAIMINKAN = 40
ACT_ANKAN = 41
ACT_KAKAN = 42

DEFAULT_ENABLED_FEATURES: Dict[str, bool] = {
    "allow_discards": True,
    "allow_melds": True,
    "allow_riichi": True,
    "allow_tsumo": True,
    "allow_ron": True,
    "opponents_active": True,
    "opponents_riichi": True,
    "honba_pressure": False,
}


# ==========================================
# Tile Mapping
# ==========================================
def build_tile_map() -> Dict[str, int]:
    mapping: Dict[str, int] = {}
    idx = 0
    for suit in ["m", "p", "s"]:
        for num in range(1, 10):
            mapping[f"{num}{suit}"] = idx
            idx += 1
    for wind in ["E", "S", "W", "N"]:
        mapping[wind] = idx
        idx += 1
    for dragon in ["P", "F", "C"]:
        mapping[dragon] = idx
        idx += 1
    mapping["5mr"] = mapping["5m"]
    mapping["5pr"] = mapping["5p"]
    mapping["5sr"] = mapping["5s"]
    return mapping


TILE_MAP = build_tile_map()
REVERSE_TILE_MAP = {v: k for k, v in TILE_MAP.items() if not k.endswith("r")}


def tile_to_id(tile_str: str) -> int:
    if tile_str not in TILE_MAP:
        raise ValueError(f"Unknown tile string: {tile_str}")
    return TILE_MAP[tile_str]


def id_to_tile(tile_id: int) -> str:
    if tile_id not in REVERSE_TILE_MAP:
        raise ValueError(f"Invalid tile ID: {tile_id}")
    return REVERSE_TILE_MAP[tile_id]


# ==========================================
# Data Structures
# ==========================================
@dataclass
class HandResult:
    winner: Optional[str] = None
    loser: Optional[str] = None
    is_exhaustive: bool = False
    hand_value: int = 0
    tenpai_players: List[str] = field(default_factory=list)
    win_type: Optional[str] = None


@dataclass
class StepResult:
    next_acting_agents: List[str]
    hand_result: Optional[HandResult] = None
    is_game_over: bool = False
    final_ranks: Optional[Dict[str, int]] = None
    final_scores: Optional[Dict[str, float]] = None


# ==========================================
# Abstract Engine Bridge
# ==========================================
class EngineBridge(ABC):
    """Abstract interface for Mahjong engine integration."""

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> None:
        pass

    @abstractmethod
    def step(self, agent_id: str, action: int) -> StepResult:
        pass

    @abstractmethod
    def get_state_tensor(self, agent_id: str) -> np.ndarray:
        pass

    @abstractmethod
    def get_legal_actions(self, agent_id: str) -> List[int]:
        pass

    @abstractmethod
    def is_game_over(self) -> bool:
        pass

    @abstractmethod
    def get_final_ranks(self) -> Dict[str, int]:
        pass

    @abstractmethod
    def get_final_scores(self) -> Dict[str, float]:
        pass

    def get_shanten(self, agent_id: str) -> int:
        return -1

    def get_ukeire(self, agent_id: str) -> int:
        return 0

    def get_extra_state_info(self, agent_id: str) -> Dict[str, Any]:
        return {}

    def get_opponent_states(self, self_seat: int) -> List[Any]:
        from .opponent_model import OpponentState
        return [OpponentState(seat=i) for i in range(4) if i != self_seat]

    def get_self_points(self, self_seat: int) -> float:
        return 25000.0


# ==========================================
# Mock Engine Bridge
# ==========================================
class MockEngineBridge(EngineBridge):
    """
    Mock engine for testing. Does NOT play real Mahjong.

    Supports:
        - Curriculum learning (difficulty + enabled_features)
        - Opponent modeling (optional behavioral tracking)
    """

    def __init__(
        self,
        max_turns: int = 20,
        enabled_features: Optional[Dict[str, bool]] = None,
        difficulty: int = 3,
        enable_opponent_modeling: bool = False,
    ):
        self.agent_ids = ["player_0", "player_1", "player_2", "player_3"]
        self.max_turns = max_turns
        self.current_turn = 0
        self.current_actor_idx = 0
        self._game_over = False
        self._rng = np.random.default_rng(42)
        self.shanten_calc = ShantenCalculator()

        self.enabled_features = dict(enabled_features or DEFAULT_ENABLED_FEATURES)
        self.difficulty = difficulty

        self.enable_opponent_modeling = enable_opponent_modeling
        from .opponent_model import OpponentState
        self._opponent_states = [OpponentState(seat=i) for i in range(4)]
        self._opponent_states[0].is_dealer = True
        for opp in self._opponent_states:
            opp.points = 25000.0

        self._mock_hands = {
            "player_0": [0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31],
            "player_1": [3, 4, 5, 12, 13, 14, 21, 22, 23, 27, 28, 30, 32],
            "player_2": [6, 7, 8, 15, 16, 17, 24, 25, 26, 29, 30, 31, 33],
            "player_3": [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33],
        }

        self._mock_honba = 0
        self._mock_kyotaku = 0
        self._mock_bakaze = 27
        self._mock_red_fives = {
            "player_0": [True, False, False],
            "player_1": [False, True, False],
            "player_2": [False, False, True],
            "player_3": [False, False, False],
        }

    def reset(self, seed: Optional[int] = None) -> None:
        self.current_turn = 0
        self.current_actor_idx = 0
        self._game_over = False
        self._mock_honba = 0
        self._mock_kyotaku = 0
        self._mock_bakaze = 27
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        for opp in self._opponent_states:
            opp.reset()
        self._opponent_states[0].is_dealer = True

    def step(self, agent_id: str, action: int) -> StepResult:
        self.current_turn += 1
        actor_idx = self.agent_ids.index(agent_id)
        self.current_actor_idx = (self.current_actor_idx + 1) % 4

        if self.enable_opponent_modeling:
            is_threatened = any(
                opp.is_riichi for i, opp in enumerate(self._opponent_states)
                if i != actor_idx
            )
            is_safe = self._rng.random() > 0.5
            self._opponent_states[actor_idx].record_action(
                action, is_safe=is_safe, is_threatened=is_threatened
            )

        if self.current_turn >= self.max_turns:
            self._game_over = True
            return StepResult(
                next_acting_agents=[],
                is_game_over=True,
                final_ranks={aid: i + 1 for i, aid in enumerate(self.agent_ids)},
                final_scores={aid: 25000.0 - i * 5000 for i, aid in enumerate(self.agent_ids)},
            )

        next_agent = self.agent_ids[self.current_actor_idx]
        return StepResult(next_acting_agents=[next_agent])

    def get_state_tensor(self, agent_id: str) -> np.ndarray:
        """Return a state tensor with shape (34, 4, 32)."""
        seed = hash(agent_id) + self.current_turn
        rng = np.random.default_rng(seed)
        tensor = rng.random(STATE_SHAPE, dtype=np.float32)

        actor_idx = self.agent_ids.index(agent_id)

        # Channels 18-22: Game context
        tensor[:, :, 18] = min(self._mock_honba, 5) / 5.0
        tensor[:, :, 19] = min(self._mock_kyotaku, 5) / 5.0
        tensor[:, :, 20] = max(0, 70 - self.current_turn) / 70.0
        tensor[:, :, 21] = actor_idx / 3.0
        tensor[:, :, 22] = 1.0 if self._mock_bakaze == 28 else 0.0

        # Channels 23-25: Red five tracking
        red_fives = self._mock_red_fives.get(agent_id, [False, False, False])
        tensor[:, :, 23] = 1.0 if red_fives[0] else 0.0
        tensor[:, :, 24] = 1.0 if red_fives[1] else 0.0
        tensor[:, :, 25] = 1.0 if red_fives[2] else 0.0

        # Channels 26-31: Belief tracking (plausible mock values)
        tensor[:, :, 26] = rng.uniform(0, 1)       # Visible count
        tensor[:, :, 27] = rng.uniform(0, 1)       # Remaining prob
        tensor[:, :, 28] = rng.uniform(0, 0.3)     # Genbutsu
        tensor[:, :, 29] = rng.uniform(0, 0.5)     # Suji
        tensor[:, :, 30] = rng.uniform(0, 0.4)     # Kabe
        tensor[:, :, 31] = rng.uniform(0, 0.6)     # Riichi danger

        return tensor

    def get_legal_actions(self, agent_id: str) -> List[int]:
        base_actions = [0, 1, 2, 3, 4, ACT_PASS]
        if self.difficulty >= 1:
            base_actions.extend([ACT_TSUMO, ACT_RON])
        if self.difficulty >= 2:
            base_actions.extend([ACT_CHI, ACT_PON])
        if self.difficulty >= 3:
            base_actions.append(ACT_RIICHI)
        if self.difficulty >= 4:
            base_actions.extend([ACT_ANKAN, ACT_KAKAN, ACT_DAIMINKAN])

        filtered = [a for a in base_actions if self._action_allowed(a)]
        if ACT_PASS not in filtered:
            filtered.append(ACT_PASS)
        return filtered

    def _action_allowed(self, action: int) -> bool:
        features = self.enabled_features
        if 0 <= action <= ACT_DISCARD_END:
            return features.get("allow_discards", True)
        if action == ACT_PASS:
            return True
        if action == ACT_RIICHI:
            return features.get("allow_riichi", True)
        if action == ACT_TSUMO:
            return features.get("allow_tsumo", True)
        if action == ACT_RON:
            return features.get("allow_ron", True)
        if action in (ACT_CHI, ACT_PON, ACT_DAIMINKAN, ACT_ANKAN, ACT_KAKAN):
            return features.get("allow_melds", True)
        return True

    def is_game_over(self) -> bool:
        return self._game_over

    def get_final_ranks(self) -> Dict[str, int]:
        return {aid: i + 1 for i, aid in enumerate(self.agent_ids)}

    def get_final_scores(self) -> Dict[str, float]:
        return {aid: 25000.0 - i * 5000 for i, aid in enumerate(self.agent_ids)}

    def get_shanten(self, agent_id: str) -> int:
        hand = self._mock_hands.get(agent_id, [])
        if not hand:
            return 8
        return self.shanten_calc.calculate(hand)

    def get_ukeire(self, agent_id: str) -> int:
        hand = self._mock_hands.get(agent_id, [])
        if not hand:
            return 0
        return self.shanten_calc.calculate_ukeire(hand).ukeire_count

    def get_extra_state_info(self, agent_id: str) -> Dict[str, Any]:
        actor_idx = self.agent_ids.index(agent_id)
        return {
            "riichi_status": [opp.is_riichi for opp in self._opponent_states],
            "actor_seat": actor_idx,
            "is_safe_discard": self._rng.random() > 0.5,
            "wall_remaining": max(0, 70 - self.current_turn),
        }

    def get_opponent_states(self, self_seat: int) -> List[Any]:
        if not self.enable_opponent_modeling:
            from .opponent_model import OpponentState
            return [OpponentState(seat=i) for i in range(4) if i != self_seat]
        return [self._opponent_states[i] for i in range(4) if i != self_seat]

    def get_self_points(self, self_seat: int) -> float:
        return self._opponent_states[self_seat].points


# ==========================================
# Lazy Import for mjx Bridge
# ==========================================
def _create_mjx_bridge(**kwargs) -> EngineBridge:
    try:
        from .mjx_bridge import MjxEngineBridge
        return MjxEngineBridge(**kwargs)
    except ImportError as exc:
        raise RuntimeError(
            f"mjx engine requested but mjx is not installed.\n"
            f"Install with: pip install 'git+https://github.com/sotetsuk/mjx.git'\n"
            f"Original error: {exc}"
        ) from exc


# ==========================================
# Factory Function
# ==========================================
def create_engine_bridge(
    engine_type: str = "mock",
    **kwargs: Any,
) -> EngineBridge:
    if engine_type == "mock":
        return MockEngineBridge(**kwargs)
    elif engine_type == "mjx":
        return _create_mjx_bridge(**kwargs)
    elif engine_type == "pymahjong":
        raise NotImplementedError("pymahjong bridge not yet implemented.")
    else:
        raise ValueError(
            f"Unknown engine type: {engine_type}. "
            f"Supported: 'mock', 'mjx', 'pymahjong'"
        )


# ==========================================
# Standalone Test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing EngineBridge (MockEngine)...")
    print(f"   State shape: {STATE_SHAPE}")
    print(f"   Channels: {NUM_CHANNELS}")

    bridge = create_engine_bridge("mock", max_turns=8)
    bridge.reset(seed=42)

    for turn in range(4):
        agent_id = bridge.agent_ids[turn % 4]
        state = bridge.get_state_tensor(agent_id)
        legal = bridge.get_legal_actions(agent_id)

        print(f"\n  Turn {turn}: {agent_id}")
        print(f"    State shape: {state.shape}")
        print(f"    Legal actions: {legal}")
        print(f"    Channel 26 (visible count) mean: {state[:, :, 26].mean():.3f}")
        print(f"    Channel 28 (genbutsu) mean: {state[:, :, 28].mean():.3f}")
        print(f"    Channel 31 (riichi danger) mean: {state[:, :, 31].mean():.3f}")

        action = legal[0]
        result = bridge.step(agent_id, action)

        if result.is_game_over:
            print(f"    Game over! Ranks: {result.final_ranks}")
            break

    print("\n✅ Engine bridge tests passed.")