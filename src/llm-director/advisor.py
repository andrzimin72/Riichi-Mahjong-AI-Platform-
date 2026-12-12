"""
advisor.py

Real-time strategic advisor (Mode 2).

Called at KEY decision points only (not every decision):
    - Riichi decisions
    - Defensive choices (when opponents are in riichi)
    - Meld call decisions (chi/pon/kan)
    - Critical game state transitions

Uses the SemanticCache to avoid redundant LLM calls.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from .cache import SemanticCache
from .prompts import build_advisor_prompt
from .state_serializer import StateSerializer, StateSnapshot

logger = logging.getLogger(__name__)


# ==========================================
# Action classification
# ==========================================
# Action IDs that warrant LLM advice
STRATEGIC_ACTIONS = {
    35: "riichi",       # Riichi declaration
    38: "chi",          # Chi call
    39: "pon",          # Pon call
    40: "daiminkan",    # Open kan
    41: "ankan",        # Closed kan
    42: "kakan",        # Added kan
}

# Action IDs where we might want advice on whether to push or fold
DEFENSIVE_CONTEXT_ACTIONS = set(range(34))  # All discards


def is_strategic_decision(action_mask: List[int], state: Dict[str, Any]) -> bool:
    """
    Determine if this is a decision point worth consulting the LLM.

    We don't want to call the LLM for every discard — that would be too slow.
    We only call it when:
        - A strategic action is available (riichi, melds)
        - An opponent is in riichi (defensive decision)
        - It's a critical game state (late game, high honba)
    """
    # Riichi available?
    if 35 in action_mask:
        return True

    # Meld calls available?
    for meld_action in [38, 39, 40, 41, 42]:
        if meld_action in action_mask:
            return True

    # Opponent in riichi?
    riichi_players = state.get("riichi_players", [False] * 4)
    if any(riichi_players):
        # Check if we have a discard decision (not response phase)
        if not state.get("is_response_phase", False):
            return True

    # Critical game state?
    wall_remaining = state.get("wall_remaining", 70)
    honba = state.get("honba", 0)
    if wall_remaining < 15 or honba >= 3:
        return True

    return False


# ==========================================
# Advisor class
# ==========================================
class StrategicAdvisor:
    """
    Real-time strategic advisor using LLM.

    Usage:
        advisor = StrategicAdvisor(llm_client, cache=SemanticCache())

        # At a decision point:
        if advisor.should_consult(action_mask, state_dict):
            advice = advisor.get_advice(snapshot)
            # Use advice to inform the RL agent's decision
    """

    def __init__(
        self,
        llm_client: Any,  # vLLM client or mock
        cache: Optional[SemanticCache] = None,
        serializer: Optional[StateSerializer] = None,
        enable_cache: bool = True,
        include_few_shot: bool = True,
        timeout_seconds: float = 2.0,
    ):
        self.llm_client = llm_client
        self.cache = cache if enable_cache else None
        self.serializer = serializer or StateSerializer()
        self.include_few_shot = include_few_shot
        self.timeout_seconds = timeout_seconds

        # Statistics
        self.total_queries = 0
        self.cache_hits = 0
        self.llm_calls = 0
        self.timeouts = 0
        self.errors = 0

    def should_consult(
        self,
        action_mask: List[int],
        state_dict: Dict[str, Any],
    ) -> bool:
        """Determine if this decision point warrants LLM consultation."""
        return is_strategic_decision(action_mask, state_dict)

    def get_advice(self, snapshot: StateSnapshot) -> Optional[Dict[str, Any]]:
        """
        Get strategic advice for the given state.

        Returns a dict with keys:
            - situation_assessment: str
            - key_factors: List[str]
            - recommended_strategy: str
            - reasoning: str
            - specific_advice: str
            - confidence: float
            - source: "cache" | "llm" | "fallback"

        Returns None if the LLM fails and no fallback is available.
        """
        self.total_queries += 1
        start_time = time.time()

        # Serialize state to text
        state_text = self.serializer.serialize(snapshot)

        # Build state dict for caching
        state_dict = {
            "shanten": snapshot.shanten,
            "riichi_players": snapshot.riichi_players,
            "honba": snapshot.honba,
            "kyotaku": snapshot.kyotaku,
            "wall_remaining": snapshot.wall_remaining,
            "is_response_phase": snapshot.is_response_phase,
            "agent_seat": snapshot.agent_seat,
            "bakaze": snapshot.bakaze,
            "hand": snapshot.hand,
            "safe_tiles": snapshot.safe_tiles,
            "dangerous_tiles": snapshot.dangerous_tiles,
        }

        # Check cache first
        if self.cache is not None:
            cached = self.cache.get(state_dict)
            if cached is not None:
                self.cache_hits += 1
                logger.debug("Advisor: cache hit (%.1fms)", (time.time() - start_time) * 1000)
                return {**cached, "source": "cache"}

        # Call LLM
        try:
            messages = build_advisor_prompt(state_text, include_few_shot=self.include_few_shot)
            response_text = self._call_llm_with_timeout(messages)

            if response_text is None:
                self.timeouts += 1
                logger.warning("Advisor: LLM timeout")
                return self._fallback_advice(snapshot)

            # Parse JSON response
            advice = self._parse_response(response_text)
            if advice is None:
                self.errors += 1
                logger.warning("Advisor: failed to parse LLM response")
                return self._fallback_advice(snapshot)

            self.llm_calls += 1

            # Cache the response
            if self.cache is not None:
                self.cache.put(state_dict, advice)

            logger.debug(
                "Advisor: LLM call succeeded (%.1fms)",
                (time.time() - start_time) * 1000,
            )
            return {**advice, "source": "llm"}

        except Exception as e:
            self.errors += 1
            logger.error("Advisor: LLM call failed: %s", e)
            return self._fallback_advice(snapshot)

    def _call_llm_with_timeout(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """Call the LLM with a timeout."""
        # The actual LLM call depends on the client implementation
        # This is a placeholder — the real implementation would use vLLM
        try:
            # Assume llm_client has a generate(messages, timeout=...) method
            if hasattr(self.llm_client, "generate"):
                return self.llm_client.generate(
                    messages,
                    timeout=self.timeout_seconds,
                    max_tokens=500,
                    temperature=0.3,  # Low temperature for consistent advice
                )
            else:
                # Mock client for testing
                return self.llm_client(messages)
        except TimeoutError:
            return None
        except Exception as e:
            logger.error("LLM call error: %s", e)
            return None

    def _parse_response(self, response_text: str) -> Optional[Dict[str, Any]]:
        """Parse the LLM response as JSON."""
        # Try to extract JSON from the response
        # The LLM might wrap it in markdown code blocks
        text = response_text.strip()

        # Remove markdown code blocks if present
        if text.startswith("```"):
            lines = text.split("\n")
            # Find the JSON content
            json_lines = []
            in_json = False
            for line in lines:
                if line.strip().startswith("```") and not in_json:
                    in_json = True
                    continue
                elif line.strip().startswith("```") and in_json:
                    break
                elif in_json:
                    json_lines.append(line)
            text = "\n".join(json_lines)

        try:
            advice = json.loads(text)
            # Validate required fields
            required = [
                "situation_assessment", "key_factors", "recommended_strategy",
                "reasoning", "specific_advice", "confidence",
            ]
            for field in required:
                if field not in advice:
                    logger.warning("Missing field in LLM response: %s", field)
                    return None
            return advice
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse LLM response as JSON: %s", e)
            return None

    def _fallback_advice(self, snapshot: StateSnapshot) -> Dict[str, Any]:
        """
        Generate heuristic-based advice when the LLM is unavailable.

        This is a simple rule-based fallback that captures basic strategic principles.
        """
        # Determine strategy based on state
        riichi_count = sum(snapshot.riichi_players)
        wall_remaining = snapshot.wall_remaining

        if riichi_count >= 2 or (riichi_count == 1 and wall_remaining < 20):
            strategy = "defensive"
            reasoning = (
                f"Multiple opponents in riichi ({riichi_count}) or late game "
                f"({wall_remaining} tiles left). Prioritize defense."
            )
        elif snapshot.shanten == 0 and snapshot.ukeire >= 8:
            strategy = "aggressive"
            reasoning = (
                f"Tenpai with good ukeire ({snapshot.ukeire}). "
                f"Consider declaring riichi."
            )
        elif snapshot.shanten >= 4:
            strategy = "defensive"
            reasoning = (
                f"Far from tenpai (shanten {snapshot.shanten}). "
                f"Consider defensive play if threatened."
            )
        else:
            strategy = "balanced"
            reasoning = "Standard situation. Balance offense and defense."

        return {
            "situation_assessment": f"Shanten {snapshot.shanten}, ukeire {snapshot.ukeire}",
            "key_factors": [
                f"Shanten: {snapshot.shanten}",
                f"Ukeire: {snapshot.ukeire}",
                f"Riichi opponents: {riichi_count}",
                f"Wall remaining: {wall_remaining}",
            ],
            "recommended_strategy": strategy,
            "reasoning": reasoning,
            "specific_advice": f"Play {strategy}.",
            "confidence": 0.5,  # Low confidence for fallback
            "source": "fallback",
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return advisor statistics."""
        stats = {
            "total_queries": self.total_queries,
            "cache_hits": self.cache_hits,
            "llm_calls": self.llm_calls,
            "timeouts": self.timeouts,
            "errors": self.errors,
            "cache_hit_rate": (
                self.cache_hits / self.total_queries if self.total_queries > 0 else 0.0
            ),
        }
        if self.cache is not None:
            stats["cache"] = self.cache.stats()
        return stats


# ==========================================
# Mock LLM client for testing
# ==========================================
class MockLLMClient:
    """
    Mock LLM client for testing without a real model.

    Returns canned responses based on state features.
    """

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        """Generate a mock response."""
        # Extract state info from the last user message
        user_msg = messages[-1]["content"]

        # Simple heuristic response
        if "riichi" in user_msg.lower():
            return json.dumps({
                "situation_assessment": "Tenpai with riichi option available.",
                "key_factors": ["Tenpai", "Riichi available", "Consider hand value"],
                "recommended_strategy": "aggressive",
                "reasoning": "Riichi increases hand value by 1 han and opens tsumo win.",
                "specific_advice": "Declare riichi if hand value is good and defense is safe.",
                "confidence": 0.8,
            })
        else:
            return json.dumps({
                "situation_assessment": "Standard play situation.",
                "key_factors": ["Normal game state"],
                "recommended_strategy": "balanced",
                "reasoning": "No special considerations.",
                "specific_advice": "Play standard tile efficiency.",
                "confidence": 0.6,
            })


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing StrategicAdvisor...")
    print("=" * 70)

    from .state_serializer import StateSnapshot

    # Create advisor with mock client
    advisor = StrategicAdvisor(
        llm_client=MockLLMClient(),
        cache=SemanticCache(max_size=100),
    )

    # Test 1: Should consult
    print("\n[1/3] should_consult")
    assert advisor.should_consult([35, 0, 1, 2, 34], {"riichi_players": [False]*4})
    assert advisor.should_consult([0, 1, 2, 34], {"riichi_players": [True, False, False, False]})
    assert not advisor.should_consult([0, 1, 2, 34], {"riichi_players": [False]*4, "wall_remaining": 50})
    print("  ✅ should_consult works correctly")

    # Test 2: Get advice
    print("\n[2/3] get_advice")
    snapshot = StateSnapshot(
        hand=[0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29, 31, 31],
        discards=[[], [], [], []],
        melds=[[], [], [], []],
        dora_indicators=[4],
        riichi_players=[False, False, False, False],
        honba=0,
        kyotaku=0,
        wall_remaining=60,
        bakaze=27,
        agent_seat=0,
        shanten=0,
        ukeire=8,
        has_red_five=[False, False, False],
        safe_tiles=[],
        dangerous_tiles=[],
        legal_actions=[0, 1, 2, 34, 35],
    )

    advice = advisor.get_advice(snapshot)
    assert advice is not None
    assert "recommended_strategy" in advice
    print(f"  ✅ Got advice: {advice['recommended_strategy']}")
    print(f"     Source: {advice['source']}")

    # Test 3: Cache hit
    print("\n[3/3] Cache behavior")
    advice2 = advisor.get_advice(snapshot)
    assert advice2 is not None
    assert advice2["source"] == "cache"  # Should be cached
    print(f"  ✅ Second call used cache")
    print(f"     Stats: {advisor.get_stats()}")

    print("\n" + "=" * 70)
    print("✅ All advisor tests passed!")
    print("=" * 70)