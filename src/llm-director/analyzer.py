"""
analyzer.py

Post-game analyzer (Mode 1).

Called after a completed game to generate a strategic analysis report.
This is the LIGHTWEIGHT mode — it doesn't affect training speed at all.

Usage:
    analyzer = GameAnalyzer(llm_client)
    report = analyzer.analyze_game(game_result, metrics)
    print(report)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from .prompts import build_analyst_prompt

logger = logging.getLogger(__name__)


class GameAnalyzer:
    """
    Post-game analyzer using LLM.

    Generates strategic analysis reports after completed games.
    """

    def __init__(
        self,
        llm_client: Any,
        max_tokens: int = 1000,
        temperature: float = 0.5,
    ):
        self.llm_client = llm_client
        self.max_tokens = max_tokens
        self.temperature = temperature

    def analyze_game(
        self,
        game_result: Dict[str, Any],
        metrics: Dict[str, Any],
        key_hands: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Generate a strategic analysis of a completed game.

        Args:
            game_result: Dict with game outcome (rank, score, etc.)
            metrics: Dict with performance metrics (win rate, deal-in rate, etc.)
            key_hands: Optional list of notable hands to highlight

        Returns:
            Analysis text (300-500 words)
        """
        # Build key hands text
        key_hands_text = self._format_key_hands(key_hands or [])

        # Build prompt
        messages = build_analyst_prompt(
            player_name=game_result.get("agent_id", "player_0"),
            rank=game_result.get("rank", 0),
            score=game_result.get("final_score", 0),
            num_hands=metrics.get("total_hands", 0),
            wins=metrics.get("wins", 0),
            deal_ins=metrics.get("deal_ins", 0),
            riichi_count=metrics.get("riichi_declarations", 0),
            win_rate=metrics.get("win_rate", 0.0),
            deal_in_rate=metrics.get("deal_in_rate", 0.0),
            key_hands_text=key_hands_text,
        )

        # Call LLM
        try:
            if hasattr(self.llm_client, "generate"):
                return self.llm_client.generate(
                    messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            else:
                return self.llm_client(messages)
        except Exception as e:
            logger.error("Analyzer: LLM call failed: %s", e)
            return self._fallback_analysis(game_result, metrics)

    def _format_key_hands(self, key_hands: List[Dict[str, Any]]) -> str:
        """Format key hands for inclusion in the prompt."""
        if not key_hands:
            return "(No specific hands highlighted)"

        lines = []
        for i, hand in enumerate(key_hands[:5], 1):  # Limit to 5 hands
            outcome = hand.get("outcome", "unknown")
            value = hand.get("hand_value", 0)
            description = hand.get("description", "")
            lines.append(f"{i}. {outcome} ({value} points): {description}")

        return "\n".join(lines)

    def _fallback_analysis(
        self,
        game_result: Dict[str, Any],
        metrics: Dict[str, Any],
    ) -> str:
        """Generate a heuristic-based analysis when the LLM is unavailable."""
        rank = game_result.get("rank", 0)
        win_rate = metrics.get("win_rate", 0.0)
        deal_in_rate = metrics.get("deal_in_rate", 0.0)

        lines = [
            f"## Game Analysis (fallback — LLM unavailable)",
            "",
            f"**Final rank: {rank}/4**",
            f"**Win rate: {win_rate:.1%}**",
            f"**Deal-in rate: {deal_in_rate:.1%}**",
            "",
        ]

        if rank == 1:
            lines.append("Strong performance. First place finish indicates good overall play.")
        elif rank == 2:
            lines.append("Solid performance. Second place is a respectable result.")
        elif rank == 3:
            lines.append("Below-average performance. Consider reviewing defensive play.")
        else:
            lines.append("Poor performance. Last place suggests significant strategic issues.")

        if win_rate < 0.2:
            lines.append("- Low win rate: consider more aggressive tile efficiency.")
        elif win_rate > 0.4:
            lines.append("- High win rate: good offensive play.")

        if deal_in_rate > 0.2:
            lines.append("- High deal-in rate: improve defensive awareness.")
        elif deal_in_rate < 0.1:
            lines.append("- Low deal-in rate: good defensive play.")

        return "\n".join(lines)


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing GameAnalyzer...")
    print("=" * 70)

    from .advisor import MockLLMClient

    analyzer = GameAnalyzer(llm_client=MockLLMClient())

    game_result = {
        "agent_id": "player_0",
        "rank": 2,
        "final_score": 28000.0,
    }

    metrics = {
        "total_hands": 8,
        "wins": 2,
        "deal_ins": 1,
        "riichi_declarations": 3,
        "win_rate": 0.25,
        "deal_in_rate": 0.125,
    }

    key_hands = [
        {
            "outcome": "Win by riichi",
            "hand_value": 8000,
            "description": "Closed hand with dora, declared riichi on turn 8",
        },
        {
            "outcome": "Deal-in",
            "hand_value": 12000,
            "description": "Discarded 5m to opponent's riichi — should have defended",
        },
    ]

    report = analyzer.analyze_game(game_result, metrics, key_hands)
    print("\n" + report)
    print("\n" + "=" * 70)
    print("✅ Analyzer test passed!")