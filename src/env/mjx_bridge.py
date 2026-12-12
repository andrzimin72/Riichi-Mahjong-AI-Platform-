"""
mjx_bridge.py (v2 - Reference Implementation)

EngineBridge implementation for mjx (JAX-based Riichi Mahjong).

STATUS: Reference implementation based on common mjx patterns.
        EVERY section marked with "VERIFY" must be checked against
        the actual mjx API on your system using scripts/inspect_mjx_obs.py.

mjx reference:
    Paper:  Koyamada et al., "Mjx: A framework for Mahjong AI research" (2022)
    Repo:   https://github.com/sotetsuk/mjx
    Install: pip install "git+https://github.com/sotetsuk/mjx.git"

Workflow:
    1. Run: python scripts/inspect_mjx_obs.py --output inspection.txt
    2. Read inspection.txt to understand the actual mjx API
    3. Search this file for "VERIFY" comments and update accordingly
    4. Run: python scripts/test_mjx_bridge.py to verify
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .engine_bridge import (
    EngineBridge,
    HandResult,
    StepResult,
    NUM_TILE_TYPES,
    NUM_ACTIONS,
    STATE_SHAPE,
    ACT_PASS,
    ACT_RIICHI,
    ACT_TSUMO,
    ACT_RON,
    ACT_CHI,
    ACT_PON,
    ACT_DAIMINKAN,
    ACT_ANKAN,
    ACT_KAKAN,
)
from .shanten import ShantenCalculator

logger = logging.getLogger(__name__)


# ======================================================================
# Lazy mjx import
# ======================================================================
def _try_import_mjx():
    try:
        import mjx  # type: ignore
        return mjx, None
    except ImportError as exc:
        return None, (
            f"mjx is not installed. Install with:\n"
            f"  pip install 'git+https://github.com/sotetsuk/mjx.git'\n"
            f"  (requires jax / jaxlib — see repo README)\n"
            f"Original error: {exc}"
        )


# ======================================================================
# Action mapping
# ======================================================================
# VERIFY: The exact encoding depends on the mjx version.
#
# Common patterns in mjx-like environments:
#   - Discards: tile_id (0-33) or some encoded form
#   - Riichi: a special constant (e.g., 60, 61, etc.)
#   - Tsumo/Ron: special constants
#   - Chi/Pon/Kan: encoded as (base_tile, pattern) or similar
#
# After running inspect_mjx_obs.py, update this table with actual values.
#
# PLACEHOLDER VALUES — replace after inspection:
_ACTION_TO_MJX: Dict[int, int] = {
    # Discards: assume 1:1 mapping for now
    **{i: i for i in range(34)},
    ACT_PASS:       -1,   # VERIFY: find mjx's pass/no-action encoding
    ACT_RIICHI:     -2,   # VERIFY
    ACT_TSUMO:      -3,   # VERIFY
    ACT_RON:        -4,   # VERIFY
    ACT_CHI:        -5,   # VERIFY (may have multiple variants)
    ACT_PON:        -6,   # VERIFY
    ACT_DAIMINKAN:  -7,   # VERIFY
    ACT_ANKAN:      -8,   # VERIFY
    ACT_KAKAN:      -9,   # VERIFY
}

_MJX_TO_ACTION: Dict[int, int] = {v: k for k, v in _ACTION_TO_MJX.items() if v >= 0}


def our_action_to_mjx(our_action: int) -> int:
    """Convert our 46-action ID to mjx's action encoding."""
    if our_action not in _ACTION_TO_MJX:
        raise ValueError(f"Unknown action ID: {our_action}")
    mjx_action = _ACTION_TO_MJX[our_action]
    if mjx_action < 0:
        raise NotImplementedError(
            f"Action {our_action} has no mjx mapping yet. "
            f"Run scripts/inspect_mjx_obs.py and update _ACTION_TO_MJX."
        )
    return mjx_action


def mjx_action_to_our(mjx_action: int) -> int:
    """Convert mjx's action encoding to our 46-action ID."""
    if mjx_action not in _MJX_TO_ACTION:
        raise ValueError(
            f"Unknown mjx action: {mjx_action}. "
            f"Run scripts/inspect_mjx_obs.py and update _MJX_TO_ACTION."
        )
    return _MJX_TO_ACTION[mjx_action]


# ======================================================================
# Observation conversion
# ======================================================================
class ObservationConverter:
    """
    Converts mjx observations to our 34x4x26 tensor format.

    VERIFY: The decoding logic depends on the actual mjx observation format.
            After running inspect_mjx_obs.py, update the _extract_* methods
            to match the actual format.
    """

    def __init__(self):
        self._shanten = ShantenCalculator()

    def convert(
        self,
        mjx_obs: Any,
        player_idx: int,
        is_response_phase: bool = False,
        last_discard: int = -1,
        discarder: int = -1,
    ) -> np.ndarray:
        """Convert an mjx observation to our tensor."""
        tensor = np.zeros(STATE_SHAPE, dtype=np.float32)

        try:
            # VERIFY: These extraction methods must match actual mjx format
            hand = self._extract_hand(mjx_obs, player_idx)
            discards = self._extract_discards(mjx_obs)
            melds = self._extract_melds(mjx_obs)
            dora = self._extract_dora(mjx_obs)
            riichi = self._extract_riichi(mjx_obs)
            honba = self._extract_honba(mjx_obs)
            kyotaku = self._extract_kyotaku(mjx_obs)
            wall = self._extract_wall_remaining(mjx_obs)
            bakaze = self._extract_round_wind(mjx_obs)
            red_fives = self._extract_red_fives(mjx_obs, player_idx)
        except Exception as e:
            logger.warning("Observation extraction failed: %s. Returning zero tensor.", e)
            return tensor

        # Write to tensor using the existing channel writers
        self._write_hand(tensor, hand)
        self._write_discards(tensor, discards)
        self._write_melds(tensor, melds)
        self._write_dora(tensor, dora)
        self._write_riichi(tensor, riichi)
        self._write_response_context(tensor, is_response_phase, last_discard,
                                     discarder, player_idx)
        self._write_game_context(tensor, honba, kyotaku, wall, player_idx, bakaze)
        self._write_red_fives(tensor, red_fives)

        return tensor

    # ------------------------------------------------------------------
    # Extraction methods — VERIFY each against actual mjx format
    # ------------------------------------------------------------------
    def _extract_hand(self, obs: Any, player_idx: int) -> List[int]:
        """
        Extract the player's hand as a list of tile IDs (0-33).

        VERIFY: The actual format depends on mjx. Common patterns:
            - obs.hand[player_idx] -> array of tile IDs
            - obs[player_idx].hand -> similar
            - A flattened observation that needs decoding
        """
        # PLACEHOLDER — replace with actual extraction logic
        if hasattr(obs, "hand"):
            hand = obs.hand
            if hasattr(hand, "__getitem__"):
                try:
                    player_hand = hand[player_idx]
                    return [int(t) for t in player_hand if 0 <= int(t) < NUM_TILE_TYPES]
                except (IndexError, TypeError):
                    pass
        return []

    def _extract_discards(self, obs: Any) -> List[Tuple[int, int]]:
        """
        Extract all visible discards as (seat, tile_id) pairs.

        VERIFY: Find how mjx exposes discard rivers.
        """
        # PLACEHOLDER
        if hasattr(obs, "discards") or hasattr(obs, "river"):
            # Try to extract
            pass
        return []

    def _extract_melds(self, obs: Any) -> List[Tuple[int, List[int]]]:
        """
        Extract exposed melds as (seat, [tile_ids]) pairs.

        VERIFY: Find how mjx exposes melds.
        """
        # PLACEHOLDER
        return []

    def _extract_dora(self, obs: Any) -> List[int]:
        """
        Extract dora indicator tile IDs.

        VERIFY: Find how mjx exposes dora indicators.
        """
        # PLACEHOLDER
        if hasattr(obs, "dora"):
            try:
                return [int(t) for t in obs.dora if 0 <= int(t) < NUM_TILE_TYPES]
            except (TypeError, ValueError):
                pass
        return []

    def _extract_riichi(self, obs: Any) -> List[bool]:
        """
        Extract riichi status for each player.

        VERIFY: Find how mjx exposes riichi state.
        """
        # PLACEHOLDER
        return [False, False, False, False]

    def _extract_honba(self, obs: Any) -> int:
        """Extract honba (repeat counter)."""
        # PLACEHOLDER
        if hasattr(obs, "honba"):
            try:
                return int(obs.honba)
            except (TypeError, ValueError):
                pass
        return 0

    def _extract_kyotaku(self, obs: Any) -> int:
        """Extract kyotaku (riichi sticks on table)."""
        # PLACEHOLDER
        if hasattr(obs, "kyotaku"):
            try:
                return int(obs.kyotaku)
            except (TypeError, ValueError):
                pass
        return 0

    def _extract_wall_remaining(self, obs: Any) -> int:
        """Extract tiles remaining in the wall."""
        # PLACEHOLDER
        if hasattr(obs, "wall_remaining"):
            try:
                return int(obs.wall_remaining)
            except (TypeError, ValueError):
                pass
        return 70

    def _extract_round_wind(self, obs: Any) -> int:
        """Extract round wind (27=E, 28=S, 29=W, 30=N)."""
        # PLACEHOLDER
        if hasattr(obs, "bakaze") or hasattr(obs, "round_wind"):
            try:
                wind = getattr(obs, "bakaze", None) or getattr(obs, "round_wind", None)
                return int(wind)
            except (TypeError, ValueError):
                pass
        return 27  # Default: East

    def _extract_red_fives(self, obs: Any, player_idx: int) -> List[bool]:
        """
        Extract which red fives the player holds.
        Returns [has_5mr, has_5pr, has_5sr].

        VERIFY: Find how mjx tracks red fives.
        """
        # PLACEHOLDER
        return [False, False, False]

    # ------------------------------------------------------------------
    # Channel writers (these are correct — they just need the raw data)
    # ------------------------------------------------------------------
    @staticmethod
    def _write_hand(tensor: np.ndarray, hand: List[int]) -> None:
        counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for t in hand:
            if 0 <= t < NUM_TILE_TYPES:
                counts[t] += 1
        for t in range(NUM_TILE_TYPES):
            for c in range(min(counts[t], 4)):
                tensor[t, c, 0] = 1.0

    @staticmethod
    def _write_discards(tensor: np.ndarray, discards: List[Tuple[int, int]]) -> None:
        counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for _, t in discards:
            if 0 <= t < NUM_TILE_TYPES:
                counts[t] += 1
        for t in range(NUM_TILE_TYPES):
            for c in range(min(counts[t], 4)):
                tensor[t, c, 4] = 1.0

    @staticmethod
    def _write_melds(tensor: np.ndarray, melds: List[Tuple[int, List[int]]]) -> None:
        counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for _, tiles in melds:
            for t in tiles:
                if 0 <= t < NUM_TILE_TYPES:
                    counts[t] += 1
        for t in range(NUM_TILE_TYPES):
            for c in range(min(counts[t], 4)):
                tensor[t, c, 8] = 1.0

    @staticmethod
    def _write_dora(tensor: np.ndarray, dora: List[int]) -> None:
        counts = np.zeros(NUM_TILE_TYPES, dtype=int)
        for t in dora:
            if 0 <= t < NUM_TILE_TYPES:
                counts[t] += 1
        for t in range(NUM_TILE_TYPES):
            for c in range(min(counts[t], 4)):
                tensor[t, c, 12] = 1.0

    @staticmethod
    def _write_riichi(tensor: np.ndarray, riichi: List[bool]) -> None:
        if any(riichi):
            tensor[:, :, 13] = 1.0

    @staticmethod
    def _write_response_context(
        tensor: np.ndarray,
        is_response_phase: bool,
        last_discard: int,
        discarder: int,
        actor_seat: int,
    ) -> None:
        if last_discard >= 0:
            tensor[last_discard, :, 14] = 1.0
        if discarder >= 0:
            tensor[:, :, 15] = (discarder + 1) * 0.25
        if discarder >= 0 and discarder != actor_seat:
            distance = (actor_seat - discarder) % 4
            tensor[:, :, 16] = distance / 3.0
        if is_response_phase:
            tensor[:, :, 17] = 1.0

    @staticmethod
    def _write_game_context(
        tensor: np.ndarray,
        honba: int,
        kyotaku: int,
        wall_remaining: int,
        actor_seat: int,
        bakaze: int,
    ) -> None:
        tensor[:, :, 18] = min(honba, 5) / 5.0
        tensor[:, :, 19] = min(kyotaku, 5) / 5.0
        tensor[:, :, 20] = max(0, wall_remaining) / 70.0
        tensor[:, :, 21] = actor_seat / 3.0
        tensor[:, :, 22] = 1.0 if bakaze == 28 else 0.0

    @staticmethod
    def _write_red_fives(tensor: np.ndarray, red_fives: List[bool]) -> None:
        if len(red_fives) != 3:
            return
        if red_fives[0]:
            tensor[:, :, 23] = 1.0
        if red_fives[1]:
            tensor[:, :, 24] = 1.0
        if red_fives[2]:
            tensor[:, :, 25] = 1.0


# ======================================================================
# Legal action extraction
# ======================================================================
class LegalActionExtractor:
    """
    Extracts legal actions from an mjx observation.

    VERIFY: The actual format depends on mjx.
    """

    def extract(self, mjx_obs: Any, player_idx: int) -> List[int]:
        """Return a list of legal action IDs in our 46-action space."""
        try:
            mjx_legal = self._extract_mjx_legal(mjx_obs, player_idx)
            our_legal = []
            for mjx_action in mjx_legal:
                try:
                    our_legal.append(mjx_action_to_our(mjx_action))
                except ValueError:
                    # Unknown mjx action — skip
                    pass
            return our_legal if our_legal else [ACT_PASS]
        except Exception as e:
            logger.warning("Legal action extraction failed: %s. Using fallback.", e)
            return [0, 1, 2, 3, 4, ACT_PASS]

    def _extract_mjx_legal(self, obs: Any, player_idx: int) -> List[int]:
        """
        Extract legal actions in mjx's encoding.

        VERIFY: Find how mjx exposes legal actions.
        """
        # PLACEHOLDER — try common patterns
        for attr_name in ["legal_actions", "action_mask", "legal_action"]:
            if hasattr(obs, attr_name):
                legal = getattr(obs, attr_name)
                try:
                    # If it's a mask, convert to indices
                    arr = np.asarray(legal)
                    if arr.dtype == bool or (arr.dtype.kind in "iu" and set(np.unique(arr)).issubset({0, 1})):
                        return [int(i) for i in np.flatnonzero(arr)]
                    # Otherwise assume it's a list of action IDs
                    return [int(a) for a in arr.flat]
                except Exception:
                    pass

        # Try method call
        for method_name in ["legal_actions", "get_legal_actions"]:
            if hasattr(obs, method_name):
                try:
                    method = getattr(obs, method_name)
                    result = method() if "()" in str(inspect.signature(method)) else method(player_idx)
                    return [int(a) for a in np.asarray(result).flat]
                except Exception:
                    pass

        return []


# ======================================================================
# The bridge itself
# ======================================================================
class MjxEngineBridge(EngineBridge):
    """
    EngineBridge implementation for mjx.

    VERIFY: The mjx-specific calls in reset() and step() need to match
            the actual mjx API. Use scripts/inspect_mjx_obs.py to discover.
    """

    def __init__(self, seed: Optional[int] = None, **mjx_kwargs):
        self._mjx, self._import_error = _try_import_mjx()
        self._seed = seed
        self._mjx_kwargs = mjx_kwargs

        self.agent_ids = ["player_0", "player_1", "player_2", "player_3"]
        self._env = None
        self._mjx_obs = None
        self._current_actor_idx = 0
        self._game_over = False
        self._final_ranks: Optional[Dict[str, int]] = None
        self._final_scores: Optional[Dict[str, float]] = None

        self._converter = ObservationConverter()
        self._legal_extractor = LegalActionExtractor()
        self._shanten = ShantenCalculator()

        # Fallback mock hands for shanten/ukeire until real extraction works
        self._mock_hands = {
            "player_0": [0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31],
            "player_1": [3, 4, 5, 12, 13, 14, 21, 22, 23, 27, 28, 30, 32],
            "player_2": [6, 7, 8, 15, 16, 17, 24, 25, 26, 29, 30, 31, 33],
            "player_3": [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33],
        }

    def _check_available(self) -> None:
        if self._mjx is None:
            raise RuntimeError(self._import_error)

    # ------------------------------------------------------------------
    # EngineBridge interface
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> None:
        self._check_available()

        # VERIFY: Use the constructor pattern that worked in inspect_mjx_obs.py
        try:
            # Common patterns — try in order
            for constructor in [
                lambda: self._mjx.Env(seed=seed or self._seed, **self._mjx_kwargs),
                lambda: self._mjx.Environment(seed=seed or self._seed, **self._mjx_kwargs),
                lambda: self._mjx.Env(**self._mjx_kwargs),
                lambda: self._mjx.Environment(**self._mjx_kwargs),
            ]:
                try:
                    self._env = constructor()
                    break
                except TypeError:
                    continue
            else:
                raise RuntimeError("Could not construct mjx environment with any pattern")

            # VERIFY: Use the reset pattern that worked
            for reset_attempt in [
                lambda: self._env.reset(seed=seed or self._seed),
                lambda: self._env.reset(),
                lambda: self._env.reset(seed or self._seed),
            ]:
                try:
                    self._mjx_obs = reset_attempt()
                    break
                except TypeError:
                    continue
            else:
                raise RuntimeError("Could not reset mjx environment")

            self._current_actor_idx = 0
            self._game_over = False
            self._final_ranks = None
            self._final_scores = None
            logger.info("mjx environment created and reset successfully")

        except Exception as e:
            logger.error("Failed to initialize mjx: %s", e)
            raise

    def step(self, agent_id: str, action: int) -> StepResult:
        self._check_available()

        if self._env is None or self._mjx_obs is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        player_idx = self.agent_ids.index(agent_id)

        try:
            mjx_action = our_action_to_mjx(action)

            # VERIFY: Use the step pattern that worked in inspect_mjx_obs.py
            # Common patterns:
            #   obs, reward, done, info = env.step(action)
            #   obs, reward, done, info = env.step(action, player=player_idx)
            #   obs, reward, done, info = env.step({player_idx: action})
            step_result = None
            for step_attempt in [
                lambda: self._env.step(mjx_action),
                lambda: self._env.step(mjx_action, player=player_idx),
                lambda: self._env.step({player_idx: mjx_action}),
            ]:
                try:
                    step_result = step_attempt()
                    break
                except TypeError:
                    continue

            if step_result is None:
                raise RuntimeError("Could not step mjx environment")

            # Parse the step result
            if isinstance(step_result, tuple) and len(step_result) >= 4:
                self._mjx_obs, reward, done, info = step_result[:4]
            elif isinstance(step_result, dict):
                self._mjx_obs = step_result.get("obs", step_result.get("observation"))
                reward = step_result.get("reward", 0.0)
                done = step_result.get("done", False)
                info = step_result.get("info", {})
            else:
                self._mjx_obs = step_result
                done = False
                info = {}

            # Check for game end
            if done or self._check_game_over(info):
                self._game_over = True
                self._final_ranks = self._extract_final_ranks(info)
                self._final_scores = self._extract_final_scores(info)

            # Determine next actor
            self._current_actor_idx = (self._current_actor_idx + 1) % 4
            next_agent = self.agent_ids[self._current_actor_idx]

            # Extract hand result if available
            hand_result = self._extract_hand_result(info)

            return StepResult(
                next_acting_agents=[next_agent],
                hand_result=hand_result,
                is_game_over=self._game_over,
                final_ranks=self._final_ranks,
                final_scores=self._final_scores,
            )

        except Exception as e:
            logger.error("Step failed: %s", e)
            raise

    def get_state_tensor(self, agent_id: str) -> np.ndarray:
        self._check_available()
        player_idx = self.agent_ids.index(agent_id)

        if self._mjx_obs is None:
            return np.zeros(STATE_SHAPE, dtype=np.float32)

        return self._converter.convert(self._mjx_obs, player_idx)

    def get_legal_actions(self, agent_id: str) -> List[int]:
        self._check_available()
        player_idx = self.agent_ids.index(agent_id)

        if self._mjx_obs is None:
            return [0, 1, 2, 3, 4, ACT_PASS]

        return self._legal_extractor.extract(self._mjx_obs, player_idx)

    def is_game_over(self) -> bool:
        return self._game_over

    def get_final_ranks(self) -> Dict[str, int]:
        if self._final_ranks is None:
            return {aid: i + 1 for i, aid in enumerate(self.agent_ids)}
        return self._final_ranks

    def get_final_scores(self) -> Dict[str, float]:
        if self._final_scores is None:
            return {aid: 25000.0 - i * 5000 for i, aid in enumerate(self.agent_ids)}
        return self._final_scores

    def get_shanten(self, agent_id: str) -> int:
        # TODO: extract real hand from mjx_obs and compute shanten
        hand = self._extract_hand_for_player(agent_id)
        if not hand:
            hand = self._mock_hands.get(agent_id, [])
        if not hand:
            return 8
        return self._shanten.calculate(hand)

    def get_ukeire(self, agent_id: str) -> int:
        hand = self._extract_hand_for_player(agent_id)
        if not hand:
            hand = self._mock_hands.get(agent_id, [])
        if not hand:
            return 0
        return self._shanten.calculate_ukeire(hand).ukeire_count

    def get_extra_state_info(self, agent_id: str) -> Dict[str, Any]:
        player_idx = self.agent_ids.index(agent_id)
        return {
            "riichi_status": self._converter._extract_riichi(self._mjx_obs) if self._mjx_obs else [False] * 4,
            "actor_seat": player_idx,
            "is_safe_discard": False,  # TODO: implement
            "wall_remaining": self._converter._extract_wall_remaining(self._mjx_obs) if self._mjx_obs else 70,
        }

    # ------------------------------------------------------------------
    # Internal helpers — VERIFY each against actual mjx format
    # ------------------------------------------------------------------
    def _extract_hand_for_player(self, agent_id: str) -> List[int]:
        """Extract a player's hand from the current observation."""
        if self._mjx_obs is None:
            return []
        player_idx = self.agent_ids.index(agent_id)
        return self._converter._extract_hand(self._mjx_obs, player_idx)

    def _check_game_over(self, info: Dict[str, Any]) -> bool:
        """Check if the game is over based on info dict."""
        # VERIFY: find how mjx signals game end
        if isinstance(info, dict):
            return info.get("done", False) or info.get("game_over", False)
        return False

    def _extract_final_ranks(self, info: Dict[str, Any]) -> Dict[str, int]:
        """Extract final ranks from info dict."""
        # VERIFY: find how mjx reports final ranks
        if isinstance(info, dict) and "ranks" in info:
            return {self.agent_ids[i]: int(r) for i, r in enumerate(info["ranks"])}
        return {aid: i + 1 for i, aid in enumerate(self.agent_ids)}

    def _extract_final_scores(self, info: Dict[str, Any]) -> Dict[str, float]:
        """Extract final scores from info dict."""
        # VERIFY: find how mjx reports final scores
        if isinstance(info, dict) and "scores" in info:
            return {self.agent_ids[i]: float(s) for i, s in enumerate(info["scores"])}
        return {aid: 25000.0 - i * 5000 for i, aid in enumerate(self.agent_ids)}

    def _extract_hand_result(self, info: Dict[str, Any]) -> Optional[HandResult]:
        """Extract hand result from info dict if available."""
        # VERIFY: find how mjx reports hand outcomes
        if not isinstance(info, dict):
            return None
        if "hand_result" not in info:
            return None

        hr = info["hand_result"]
        return HandResult(
            winner=self.agent_ids[hr["winner"]] if hr.get("winner") is not None else None,
            loser=self.agent_ids[hr["loser"]] if hr.get("loser") is not None else None,
            is_exhaustive=hr.get("is_exhaustive", False),
            hand_value=hr.get("hand_value", 0),
            tenpai_players=[self.agent_ids[i] for i in hr.get("tenpai_players", [])],
            win_type=hr.get("win_type"),
        )


# ======================================================================
# Factory
# ======================================================================
def create_mjx_bridge(**kwargs) -> MjxEngineBridge:
    """Factory function for MjxEngineBridge."""
    return MjxEngineBridge(**kwargs)


# ======================================================================
# Standalone test
# ======================================================================
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing MjxEngineBridge...")
    print("=" * 70)

    try:
        bridge = MjxEngineBridge()
        print("✅ Bridge created")
    except RuntimeError as e:
        print(f"❌ Cannot create bridge: {e}")
        sys.exit(1)

    try:
        bridge.reset(seed=42)
        print("✅ Reset successful")
    except Exception as e:
        print(f"❌ Reset failed: {e}")
        sys.exit(1)

    try:
        tensor = bridge.get_state_tensor("player_0")
        print(f"✅ State tensor shape: {tensor.shape}")
    except Exception as e:
        print(f"❌ get_state_tensor failed: {e}")
        sys.exit(1)

    try:
        legal = bridge.get_legal_actions("player_0")
        print(f"✅ Legal actions: {legal}")
    except Exception as e:
        print(f"❌ get_legal_actions failed: {e}")
        sys.exit(1)

    try:
        result = bridge.step("player_0", legal[0] if legal else 0)
        print(f"✅ Step successful: next_actors={result.next_acting_agents}")
    except Exception as e:
        print(f"❌ Step failed: {e}")
        sys.exit(1)

    print("=" * 70)
    print("✅ All bridge tests passed!")