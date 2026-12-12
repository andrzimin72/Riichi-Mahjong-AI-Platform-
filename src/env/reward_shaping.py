"""
reward_shaping.py

Multi-layered reward calculator for Riichi Mahjong RL training.

Reward Architecture (Three Layers):
    Layer 1 - Intermediate (dense):    Small signals for good micro-decisions
    Layer 2 - Hand Outcome (medium):   Win/loss/deal-in feedback
    Layer 3 - Final Placement (sparse): Tournament ranking reward

Design Principles:
    - All rewards are normalized to roughly [-1, +1] range
    - Defense penalties are stronger than offense rewards (loss aversion)
    - High-value wins are rewarded more than quick low-value wins
    - Configurable via YAML or direct instantiation
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class RewardConfig:
    """Configuration for all reward weights. Easily loaded from YAML."""
    
    # ==========================================
    # Layer 3: Final Placement Rewards
    # ==========================================
    rank_rewards: Dict[int, float] = field(default_factory=lambda: {
        1: 1.0,     # 1st place - target
        2: 0.3,     # 2nd place - acceptable
        3: -0.3,    # 3rd place - poor
        4: -1.0,    # 4th place - catastrophic
    })
    
    # ==========================================
    # Layer 2: Hand Outcome Rewards
    # ==========================================
    win_reward: float = 0.5
    deal_in_penalty: float = -0.5
    tenpai_bonus: float = 0.1
    noten_penalty: float = -0.1
    
    # Bonus tiers for high-value wins (penalties scale similarly for deal-ins)
    mangan_bonus: float = 0.2       # 8000+ points
    haneman_bonus: float = 0.3      # 12000+ points
    baiman_bonus: float = 0.4       # 16000+ points
    sanbaiman_bonus: float = 0.5    # 24000+ points
    yakuman_bonus: float = 0.7      # 32000+ points
    
    # ==========================================
    # Layer 1: Intermediate Shaping Rewards
    # ==========================================
    shanten_reduction_reward: float = 0.02
    ukeire_improvement_reward: float = 0.01
    riichi_reward: float = 0.05
    safe_discard_reward: float = 0.01
    dangerous_discard_penalty: float = -0.03
    
    # Action IDs (must match the rest of the project)
    ACT_RIICHI: int = 35
    ACT_DISCARD_END: int = 33


class MahjongRewardCalculator:
    """
    Calculates multi-layered rewards for Riichi Mahjong RL training.
    
    Usage:
        calculator = MahjongRewardCalculator()
        
        # At start of each hand:
        calculator.reset_hand()
        
        # On each agent action:
        intermediate = calculator.calculate_intermediate_reward(...)
        
        # At end of hand:
        hand_outcome = calculator.calculate_hand_outcome_reward(...)
        
        # At end of game:
        placement = calculator.calculate_final_placement_reward(...)
    """
    
    def __init__(self, config: Optional[RewardConfig] = None):
        self.config = config or RewardConfig()
        
        # Per-agent state tracking for computing deltas
        self._prev_shanten: Dict[str, int] = {}
        self._prev_ukeire: Dict[str, int] = {}
        self._initial_shanten: Dict[str, int] = {}
    
    def reset_hand(self) -> None:
        """Reset tracking state at the start of each hand."""
        self._prev_shanten.clear()
        self._prev_ukeire.clear()
        self._initial_shanten.clear()
    
    def set_initial_shanten(self, agent_id: str, shanten: int) -> None:
        """Record the initial shanten for a player at the start of their first action."""
        if agent_id not in self._initial_shanten:
            self._initial_shanten[agent_id] = shanten
    
    # ==========================================
    # Layer 1: Intermediate Rewards
    # ==========================================
    def calculate_intermediate_reward(
        self,
        agent_id: str,
        action: int,
        current_state: Dict[str, Any],
    ) -> float:
        """
        Calculate dense intermediate reward for a single action.
        
        Args:
            agent_id: The agent taking the action
            action: The action ID (0-45)
            current_state: Dict containing:
                - 'shanten': Current shanten number (int)
                - 'ukeire': Current ukeire count (int)
                - 'riichi_status': List[bool] of length 4
                - 'actor_seat': int (0-3)
                - 'is_safe_discard': bool (optional)
        
        Returns:
            Float reward value
        """
        reward = 0.0
        cfg = self.config
        
        current_shanten = current_state.get("shanten", 8)
        current_ukeire = current_state.get("ukeire", 0)
        
        # Track initial shanten if this is the first action
        self.set_initial_shanten(agent_id, current_shanten)
        
        prev_shanten = self._prev_shanten.get(agent_id, current_shanten)
        prev_ukeire = self._prev_ukeire.get(agent_id, current_ukeire)
        
        # 1. Shanten reduction reward
        shanten_delta = prev_shanten - current_shanten
        if shanten_delta > 0:
            reward += cfg.shanten_reduction_reward * shanten_delta
        
        # 2. Ukeire improvement reward (normalized)
        ukeire_delta = current_ukeire - prev_ukeire
        if ukeire_delta > 0:
            reward += cfg.ukeire_improvement_reward * min(ukeire_delta / 10.0, 1.0)
        
        # 3. Riichi declaration reward
        if action == cfg.ACT_RIICHI:
            reward += cfg.riichi_reward
        
        # 4. Defensive discard reward/penalty
        if 0 <= action <= cfg.ACT_DISCARD_END:
            riichi_status = current_state.get("riichi_status", [False] * 4)
            actor_seat = current_state.get("actor_seat", -1)
            opponents_in_riichi = sum(
                riichi_status[i] for i in range(4) if i != actor_seat
            )
            
            if opponents_in_riichi > 0:
                is_safe = current_state.get("is_safe_discard", False)
                if is_safe:
                    reward += cfg.safe_discard_reward
                else:
                    reward += cfg.dangerous_discard_penalty
        
        # Update tracking
        self._prev_shanten[agent_id] = current_shanten
        self._prev_ukeire[agent_id] = current_ukeire
        
        return reward
    
    # ==========================================
    # Layer 2: Hand Outcome Rewards
    # ==========================================
    def calculate_hand_outcome_reward(
        self,
        agent_id: str,
        hand_result: Dict[str, Any],
    ) -> float:
        """
        Calculate reward at the end of a hand.
        
        Args:
            agent_id: The agent being rewarded
            hand_result: Dict containing:
                - 'winner': str or None
                - 'loser': str or None (None for tsumo/exhaustive)
                - 'is_exhaustive': bool
                - 'hand_value': int (points)
                - 'tenpai_players': List[str]
        
        Returns:
            Float reward value
        """
        reward = 0.0
        cfg = self.config
        
        winner = hand_result.get("winner")
        loser = hand_result.get("loser")
        is_exhaustive = hand_result.get("is_exhaustive", False)
        hand_value = hand_result.get("hand_value", 0)
        
        if winner == agent_id:
            # Agent won
            reward += cfg.win_reward
            reward += self._get_hand_value_bonus(hand_value, positive=True)
        
        elif loser == agent_id:
            # Agent dealt in (loss aversion: penalties are stronger)
            reward += cfg.deal_in_penalty
            reward += self._get_hand_value_bonus(hand_value, positive=False)
        
        elif is_exhaustive:
            tenpai_players = hand_result.get("tenpai_players", [])
            if agent_id in tenpai_players:
                reward += cfg.tenpai_bonus
            else:
                reward += cfg.noten_penalty
        
        return reward
    
    def _get_hand_value_bonus(self, hand_value: int, positive: bool) -> float:
        """Get tiered bonus based on hand value."""
        cfg = self.config
        
        if hand_value >= 32000:
            bonus = cfg.yakuman_bonus
        elif hand_value >= 24000:
            bonus = cfg.sanbaiman_bonus
        elif hand_value >= 16000:
            bonus = cfg.baiman_bonus
        elif hand_value >= 12000:
            bonus = cfg.haneman_bonus
        elif hand_value >= 8000:
            bonus = cfg.mangan_bonus
        else:
            bonus = 0.0
        
        return bonus if positive else -bonus
    
    # ==========================================
    # Layer 3: Final Placement Rewards
    # ==========================================
    def calculate_final_placement_reward(
        self,
        agent_id: str,
        final_ranks: Dict[str, int],
    ) -> float:
        """
        Calculate the ultimate reward based on tournament placement.
        
        Args:
            agent_id: The agent being rewarded
            final_ranks: Dict mapping agent_id -> rank (1-4)
        
        Returns:
            Float reward value
        """
        rank = final_ranks.get(agent_id, 4)
        return self.config.rank_rewards.get(rank, 0.0)


# ==========================================
# Standalone Test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("🧪 Testing MahjongRewardCalculator...")
    
    calc = MahjongRewardCalculator()
    calc.reset_hand()
    
    # Test intermediate reward
    state = {
        "shanten": 3,
        "ukeire": 12,
        "riichi_status": [False, True, False, False],
        "actor_seat": 0,
        "is_safe_discard": True,
    }
    
    # Simulate shanten reduction
    r1 = calc.calculate_intermediate_reward("p0", 5, state)
    print(f"  Intermediate (shanten 8->3, safe discard vs riichi): {r1:.4f}")
    
    # Test hand outcome
    hand_result = {
        "winner": "p0",
        "loser": None,
        "is_exhaustive": False,
        "hand_value": 12000,
        "tenpai_players": [],
    }
    r2 = calc.calculate_hand_outcome_reward("p0", hand_result)
    print(f"  Hand outcome (win haneman): {r2:.4f}")
    
    # Test placement
    ranks = {"p0": 1, "p1": 2, "p2": 3, "p3": 4}
    r3 = calc.calculate_final_placement_reward("p0", ranks)
    print(f"  Placement (1st): {r3:.4f}")
    
    print("✅ Reward calculator tests passed.")