"""
mahjong_env.py

Gymnasium Multi-Agent Environment for Riichi Mahjong.

This is the main environment class that ties together:
    - The engine bridge (game logic)
    - The reward calculator (reward shaping)
    - The Gymnasium multi-agent interface (for RLlib)
    - Curriculum learning (progressive difficulty)
    - LLM Strategic Director (optional, for real-time advice)

Interface:
    - Inherits from gymnasium.Env
    - Returns Dict observations with 'state' and 'action_mask'
    - Handles multi-agent turn resolution
    - Integrates all three reward layers
    - Supports curriculum-based feature filtering
    - Optionally consults LLM at strategic decision points

Curriculum support:
    The environment accepts `difficulty` and `enabled_features` in its config.
    When curriculum is active, these control which actions are legal.

LLM Director support:
    When `llm_director_config` is provided, the environment consults the LLM
    at strategic decision points (riichi, melds, defense) and includes the
    advice in the info dict. The RL agent can use this advice or ignore it.

    IMPORTANT: LLM calls add latency (100-500ms). The semantic cache reduces
    this dramatically for similar states. Disable if latency is critical.

Usage with RLlib:
    from ray.tune.registry import register_env
    register_env("mahjong_env", lambda cfg: MahjongMultiAgentEnv(cfg))
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .engine_bridge import (
    EngineBridge,
    StepResult,
    create_engine_bridge,
    NUM_ACTIONS,
    STATE_SHAPE,
    ACT_DISCARD_END,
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
from .reward_shaping import MahjongRewardCalculator, RewardConfig

logger = logging.getLogger(__name__)


# Default feature flags (full game)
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
# LLM Director singleton cache
# ==========================================
# Avoid loading the LLM model multiple times when multiple env instances are created.
_LLM_DIRECTOR_CACHE: Dict[str, Any] = {}


def _get_or_create_director(config: Dict[str, Any]) -> Any:
    """
    Get or create an LLM Strategic Director from config.

    Uses a module-level cache to avoid reloading the model.
    """
    import hashlib
    import json

    # Create a cache key from the config
    config_str = json.dumps(config, sort_keys=True)
    cache_key = hashlib.md5(config_str.encode()).hexdigest()

    if cache_key not in _LLM_DIRECTOR_CACHE:
        try:
            from src.llm_director import StrategicDirector
            # Write config to a temp file and load it
            import tempfile
            import yaml
            with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
                yaml.dump(config, f)
                config_path = f.name
            director = StrategicDirector.from_config(config_path)
            _LLM_DIRECTOR_CACHE[cache_key] = director
            logger.info("LLM director created and cached")
        except Exception as e:
            logger.warning("Failed to create LLM director: %s", e)
            _LLM_DIRECTOR_CACHE[cache_key] = None

    return _LLM_DIRECTOR_CACHE[cache_key]


# ==========================================
# Main Environment Class
# ==========================================
class MahjongMultiAgentEnv(gym.Env):
    """
    Gymnasium Multi-Agent Environment for Riichi Mahjong.

    Observation Space (per agent):
        Dict with:
            - 'state': Box(34, 4, 32) float32
            - 'action_mask': Box(46,) int8 (1=legal, 0=illegal)

    Action Space:
        Discrete(46) - see engine_bridge.py for action ID mapping

    Reward:
        Multi-layered (intermediate + hand outcome + final placement)

    Args:
        config: Optional dict with keys:
            - 'engine_type': str ("mock", "mjx", "pymahjong")
            - 'engine_kwargs': dict (passed to engine bridge)
            - 'reward_config': RewardConfig or dict
            - 'agent_ids': List[str] (default: player_0..3)
            - 'difficulty': int (curriculum difficulty level, default 3)
            - 'enabled_features': dict (curriculum feature flags)
            - 'curriculum_stage': str (name of current curriculum stage)
            - 'llm_director_config': dict (optional, enables LLM advice)
            - 'llm_log_all_decisions': bool (default False, log all LLM calls)
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__()

        config = config or {}

        # Agent configuration
        self.agent_ids: List[str] = config.get(
            "agent_ids",
            ["player_0", "player_1", "player_2", "player_3"]
        )
        self.num_agents = len(self.agent_ids)

        # Spaces
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Dict({
            "action_mask": spaces.Box(
                low=0, high=1, shape=(NUM_ACTIONS,), dtype=np.int8
            ),
            "state": spaces.Box(
                low=0, high=1, shape=STATE_SHAPE, dtype=np.float32
            ),
        })

        # ==========================================
        # Curriculum support
        # ==========================================
        self.difficulty: int = config.get("difficulty", 3)
        self.enabled_features: Dict[str, bool] = config.get(
            "enabled_features", dict(DEFAULT_ENABLED_FEATURES)
        )
        self.curriculum_stage: Optional[str] = config.get("curriculum_stage")

        if self.curriculum_stage:
            logger.debug(
                "Curriculum stage: %s (difficulty %d)",
                self.curriculum_stage, self.difficulty,
            )

        # Engine bridge — pass curriculum features through
        engine_type = config.get("engine_type", "mock")
        engine_kwargs = dict(config.get("engine_kwargs", {}))
        engine_kwargs["enabled_features"] = self.enabled_features
        engine_kwargs["difficulty"] = self.difficulty
        self.engine: EngineBridge = create_engine_bridge(engine_type, **engine_kwargs)

        # Reward calculator
        reward_config = config.get("reward_config", None)
        if isinstance(reward_config, dict):
            reward_config = RewardConfig(**reward_config)
        self.reward_calculator = MahjongRewardCalculator(reward_config)

        # ==========================================
        # LLM Director (optional)
        # ==========================================
        self.llm_director = None
        self.llm_log_all_decisions = config.get("llm_log_all_decisions", False)
        llm_config = config.get("llm_director_config")
        if llm_config and llm_config.get("enabled", False):
            self.llm_director = _get_or_create_director(llm_config)
            if self.llm_director is not None:
                logger.info("LLM director enabled for environment")
            else:
                logger.warning("LLM director config provided but creation failed")

        # Internal state
        self._current_actors: List[str] = []
        self._last_hand_result: Optional[Any] = None
        self._step_count = 0

        # LLM statistics
        self._llm_queries = 0
        self._llm_advice_count = 0

    # ==========================================
    # Gymnasium API
    # ==========================================
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, Any]]]:
        """
        Reset the environment for a new game.

        Returns:
            (observations, infos) where observations is a dict keyed by agent_id
        """
        super().reset(seed=seed)

        self.engine.reset(seed=seed)
        self.reward_calculator.reset_hand()
        self._last_hand_result = None
        self._step_count = 0

        # Determine initial acting agents (typically the dealer)
        self._current_actors = [self.agent_ids[0]]

        obs_dict = {
            agent_id: self._get_observation(agent_id)
            for agent_id in self._current_actors
        }
        info_dict = {agent_id: {} for agent_id in self._current_actors}

        return obs_dict, info_dict

    def step(
        self,
        action_dict: Dict[str, int],
    ) -> Tuple[
        Dict[str, Dict[str, np.ndarray]],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict[str, Any]],
    ]:
        """
        Execute one step of the environment.

        Args:
            action_dict: Dict mapping agent_id -> action for agents whose turn it is

        Returns:
            (obs, rewards, terminated, truncated, info)
        """
        self._step_count += 1

        # Initialize reward/termination dicts for ALL agents
        rewards_dict: Dict[str, float] = {aid: 0.0 for aid in self.agent_ids}
        terminated_dict: Dict[str, bool] = {aid: False for aid in self.agent_ids}
        truncated_dict: Dict[str, bool] = {aid: False for aid in self.agent_ids}
        info_dict: Dict[str, Dict[str, Any]] = {aid: {} for aid in self.agent_ids}

        # ==========================================
        # LLM consultation (before applying actions)
        # ==========================================
        if self.llm_director is not None:
            for agent_id, action in action_dict.items():
                obs = self._get_observation(agent_id)
                state_info = self._build_state_info(agent_id)
                llm_advice = self._maybe_get_llm_advice(agent_id, obs, state_info)
                if llm_advice is not None:
                    info_dict[agent_id]["llm_advice"] = llm_advice

        # Apply each action and collect step results
        last_step_result: Optional[StepResult] = None

        for agent_id, action in action_dict.items():
            # Layer 1: Intermediate reward (before applying action)
            current_state_info = self._build_state_info(agent_id)
            intermediate_reward = self.reward_calculator.calculate_intermediate_reward(
                agent_id, action, current_state_info
            )
            rewards_dict[agent_id] += intermediate_reward

            # Apply action to engine
            step_result = self.engine.step(agent_id, action)
            last_step_result = step_result

            # Check for hand/game end
            if step_result.hand_result is not None:
                self._last_hand_result = step_result.hand_result
                hand_reward = self.reward_calculator.calculate_hand_outcome_reward(
                    agent_id, step_result.hand_result
                )
                rewards_dict[agent_id] += hand_reward

                # Reset for next hand
                self.reward_calculator.reset_hand()

            if step_result.is_game_over:
                terminated_dict = {aid: True for aid in self.agent_ids}

                if step_result.final_ranks is not None:
                    for aid in self.agent_ids:
                        placement_reward = self.reward_calculator.calculate_final_placement_reward(
                            aid, step_result.final_ranks
                        )
                        rewards_dict[aid] += placement_reward
                        info_dict[aid]["final_rank"] = step_result.final_ranks.get(aid)

                if step_result.final_scores is not None:
                    for aid in self.agent_ids:
                        info_dict[aid]["final_score"] = step_result.final_scores.get(aid, 0.0)

        # Determine next acting agents
        if last_step_result is not None:
            self._current_actors = last_step_result.next_acting_agents
        else:
            self._current_actors = []

        # Build observations for next actors
        obs_dict: Dict[str, Dict[str, np.ndarray]] = {}

        if terminated_dict[self.agent_ids[0]]:
            # Game over: return final observations for all agents
            for aid in self.agent_ids:
                obs_dict[aid] = self._get_observation(aid)
        else:
            # Normal step: only return observations for next actors
            for aid in self._current_actors:
                obs_dict[aid] = self._get_observation(aid)

        return obs_dict, rewards_dict, terminated_dict, truncated_dict, info_dict

    # ==========================================
    # Helper Methods
    # ==========================================
    def _get_observation(self, agent_id: str) -> Dict[str, np.ndarray]:
        """
        Build the observation dict for a single agent.

        Applies curriculum-based action filtering: actions not allowed by
        the current enabled_features are masked out.
        """
        state_tensor = self.engine.get_state_tensor(agent_id)
        legal_actions = self.engine.get_legal_actions(agent_id)

        # Build action mask with curriculum filtering
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        for action in legal_actions:
            if 0 <= action < NUM_ACTIONS:
                if self._action_allowed(action):
                    mask[action] = 1

        # Safety: if no legal actions, allow pass
        if mask.sum() == 0:
            mask[ACT_PASS] = 1

        return {
            "state": state_tensor.astype(np.float32),
            "action_mask": mask,
        }

    def _action_allowed(self, action: int) -> bool:
        """
        Check if an action is allowed by the current curriculum stage.
        """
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

    def _build_state_info(self, agent_id: str) -> Dict[str, Any]:
        """Build the state info dict for reward shaping."""
        info = self.engine.get_extra_state_info(agent_id)
        info["shanten"] = self.engine.get_shanten(agent_id)
        info["ukeire"] = self.engine.get_ukeire(agent_id)
        return info

    # ==========================================
    # LLM Director Integration
    # ==========================================
    def _maybe_get_llm_advice(
        self,
        agent_id: str,
        obs: Dict[str, np.ndarray],
        state_info: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Consult the LLM director if this is a strategic decision point.

        Returns the advice dict, or None if:
            - LLM director is not available
            - This is not a strategic decision point
            - The LLM call failed
        """
        if self.llm_director is None:
            return None

        # Only consult for the main agent (player_0) by default
        # Other agents are opponents and don't need LLM advice
        if agent_id != self.agent_ids[0] and not self.llm_log_all_decisions:
            return None

        self._llm_queries += 1

        # Build action mask list
        action_mask = obs["action_mask"]
        action_mask_list = [int(a) for a in np.where(action_mask == 1)[0]]

        # Build state dict for the advisor
        state_dict = {
            "shanten": state_info.get("shanten", -1),
            "riichi_players": state_info.get("riichi_status", [False] * 4),
            "honba": int(round(obs["state"][0, 0, 18] * 5)),
            "kyotaku": int(round(obs["state"][0, 0, 19] * 5)),
            "wall_remaining": int(round(obs["state"][0, 0, 20] * 70)),
            "is_response_phase": obs["state"][0, 0, 17] > 0.5,
            "agent_seat": self.agent_ids.index(agent_id),
            "bakaze": 28 if obs["state"][0, 0, 22] > 0.5 else 27,
            "hand": self._extract_hand_from_obs(obs["state"]),
            "safe_tiles": self._extract_safe_tiles_from_obs(obs["state"]),
            "dangerous_tiles": self._extract_dangerous_tiles_from_obs(obs["state"]),
        }

        # Check if this is a strategic decision point
        if not self.llm_director.should_advise(action_mask_list, state_dict):
            return None

        # Build snapshot and get advice
        try:
            from src.llm_director import StateSnapshot

            snapshot = StateSnapshot(
                hand=state_dict["hand"],
                discards=[[], [], [], []],  # Simplified — full extraction would require engine state
                melds=[[], [], [], []],
                dora_indicators=self._extract_dora_from_obs(obs["state"]),
                riichi_players=state_dict["riichi_players"],
                honba=state_dict["honba"],
                kyotaku=state_dict["kyotaku"],
                wall_remaining=state_dict["wall_remaining"],
                bakaze=state_dict["bakaze"],
                agent_seat=state_dict["agent_seat"],
                shanten=state_dict["shanten"],
                ukeire=state_info.get("ukeire", 0),
                has_red_five=self._extract_red_fives_from_obs(obs["state"], state_dict["agent_seat"]),
                safe_tiles=state_dict["safe_tiles"],
                dangerous_tiles=state_dict["dangerous_tiles"],
                legal_actions=action_mask_list,
                is_response_phase=state_dict["is_response_phase"],
            )

            advice = self.llm_director.get_advice(snapshot)
            if advice is not None:
                self._llm_advice_count += 1
                logger.debug(
                    "LLM advice for %s: strategy=%s, source=%s",
                    agent_id, advice.get("recommended_strategy"), advice.get("source"),
                )
            return advice

        except Exception as e:
            logger.warning("LLM advice failed for %s: %s", agent_id, e)
            return None

    def _extract_hand_from_obs(self, state: np.ndarray) -> List[int]:
        """Extract the agent's hand from the observation tensor."""
        hand = []
        for tile_id in range(34):
            for copy_idx in range(4):
                if state[tile_id, copy_idx, 0] > 0.5:
                    hand.append(tile_id)
        return hand

    def _extract_dora_from_obs(self, state: np.ndarray) -> List[int]:
        """Extract dora indicators from the observation tensor."""
        dora = []
        for tile_id in range(34):
            for copy_idx in range(4):
                if state[tile_id, copy_idx, 12] > 0.5:
                    dora.append(tile_id)
        return dora

    def _extract_red_fives_from_obs(
        self, state: np.ndarray, agent_seat: int
    ) -> List[bool]:
        """Extract red five status from the observation tensor."""
        return [
            state[0, 0, 23] > 0.5,
            state[0, 0, 24] > 0.5,
            state[0, 0, 25] > 0.5,
        ]

    def _extract_safe_tiles_from_obs(self, state: np.ndarray) -> List[int]:
        """Extract safe tiles from belief channels."""
        safe = []
        for tile_id in range(34):
            if state[tile_id, 0, 28] > 0.8:  # Genbutsu channel
                safe.append(tile_id)
        return safe

    def _extract_dangerous_tiles_from_obs(self, state: np.ndarray) -> List[int]:
        """Extract dangerous tiles from belief channels."""
        dangerous = []
        for tile_id in range(34):
            if state[tile_id, 0, 31] > 0.4:  # Riichi danger channel
                dangerous.append(tile_id)
        return dangerous

    def get_llm_stats(self) -> Dict[str, Any]:
        """Get LLM director statistics."""
        stats = {
            "llm_queries": self._llm_queries,
            "llm_advice_count": self._llm_advice_count,
            "llm_hit_rate": (
                self._llm_advice_count / self._llm_queries
                if self._llm_queries > 0 else 0.0
            ),
        }
        if self.llm_director is not None:
            stats["director_stats"] = self.llm_director.get_stats()
        return stats


# ==========================================
# Standalone Test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing MahjongMultiAgentEnv...")

    # Test 1: Default config (no LLM)
    print("\n[1/4] Default config (no LLM)")
    config = {
        "engine_type": "mock",
        "engine_kwargs": {"max_turns": 8},
    }
    env = MahjongMultiAgentEnv(config)
    obs, info = env.reset(seed=42)
    assert env.llm_director is None
    print(f"  ✅ Reset successful. LLM disabled as expected.")

    # Test 2: With LLM in mock mode
    print("\n[2/4] With LLM in mock mode")
    config = {
        "engine_type": "mock",
        "engine_kwargs": {"max_turns": 8},
        "llm_director_config": {
            "enabled": True,
            "llm": {"backend": "mock"},
        },
    }
    env = MahjongMultiAgentEnv(config)
    obs, info = env.reset(seed=42)
    assert env.llm_director is not None
    print(f"  ✅ Reset successful. LLM enabled in mock mode.")

    # Test 3: Full episode with LLM
    print("\n[3/4] Full episode with LLM")
    total_reward = {aid: 0.0 for aid in env.agent_ids}
    llm_advice_count = 0
    step = 0

    while True:
        action_dict = {}
        for agent_id, ob in obs.items():
            mask = ob["action_mask"]
            legal = np.where(mask == 1)[0]
            action_dict[agent_id] = int(np.random.choice(legal))

        obs, rewards, terminated, truncated, info = env.step(action_dict)

        for aid, r in rewards.items():
            total_reward[aid] += r

        # Count LLM advice
        for aid, inf in info.items():
            if "llm_advice" in inf:
                llm_advice_count += 1

        step += 1

        if all(terminated.values()):
            print(f"  🏁 Game over after {step} steps!")
            break

        if step > 100:
            print("  ⚠️  Safety limit reached (100 steps)")
            break

    print(f"\n📊 Total rewards per agent:")
    for aid, r in total_reward.items():
        rank = info.get(aid, {}).get("final_rank", "?")
        print(f"   {aid}: {r:+.4f} (rank: {rank})")

    print(f"\n🤖 LLM statistics:")
    llm_stats = env.get_llm_stats()
    print(f"   Queries: {llm_stats['llm_queries']}")
    print(f"   Advice given: {llm_stats['llm_advice_count']}")
    print(f"   Hit rate: {llm_stats['llm_hit_rate']:.1%}")

    # Test 4: Curriculum + LLM
    print("\n[4/4] Curriculum + LLM combined")
    config = {
        "engine_type": "mock",
        "engine_kwargs": {"max_turns": 8},
        "difficulty": 2,
        "curriculum_stage": "meld_decisions",
        "enabled_features": {
            "allow_discards": True,
            "allow_melds": True,
            "allow_riichi": False,
            "allow_tsumo": True,
            "allow_ron": True,
            "opponents_active": True,
            "opponents_riichi": True,
            "honba_pressure": False,
        },
        "llm_director_config": {
            "enabled": True,
            "llm": {"backend": "mock"},
        },
    }
    env = MahjongMultiAgentEnv(config)
    obs, info = env.reset(seed=42)

    # Verify curriculum filtering
    for agent_id, ob in obs.items():
        mask = ob["action_mask"]
        allowed = np.where(mask == 1)[0]
        # Riichi (35) should NOT be allowed
        assert 35 not in allowed, f"Riichi should be disabled in curriculum stage 2"

    print(f"  ✅ Curriculum + LLM combined works correctly")

    print("\n✅ Environment tests passed.")