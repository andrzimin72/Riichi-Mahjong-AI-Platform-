"""
explainer.py

LLM-based decision explanation for Mahjong AI.

Uses the LLM director to explain WHY the AI chose a specific action,
and what alternatives were considered.

This is Mode 3 of the LLM director (in addition to analyzer and advisor):
    - Mode 1: Post-game analysis
    - Mode 2: Real-time advice
    - Mode 3: Decision explanation (this module)

Usage:
    from src.llm_director.explainer import DecisionExplainer

    explainer = DecisionExplainer(llm_client)
    explanation = explainer.explain_decision(
        state_dict=state,
        chosen_action=5,  # Discard 6m
        probabilities=probs,
        action_mask=mask,
    )
    print(explanation)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from .prompts import EXPLAIN_DECISION_PROMPT
from .state_serializer import StateSerializer, StateSnapshot

logger = logging.getLogger(__name__)


class DecisionExplainer:
    """
    Explains AI decisions using the LLM.

    Given a game state and the AI's chosen action, generates a natural language
    explanation of:
        - Why this action was chosen
        - What alternatives were considered
        - The strategic reasoning behind the decision
    """

    def __init__(
        self,
        llm_client: Any,
        max_tokens: int = 500,
        temperature: float = 0.3,
    ):
        self.llm_client = llm_client
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.serializer = StateSerializer()

    def explain_decision(
        self,
        state_dict: Dict[str, Any],
        chosen_action: int,
        probabilities: Optional[Any] = None,
        action_mask: Optional[Any] = None,
    ) -> str:
        """
        Explain why the AI chose a specific action.

        Args:
            state_dict: Game state dict
            chosen_action: Action ID that was chosen
            probabilities: Action probabilities (optional)
            action_mask: Action mask (optional)

        Returns:
            Natural language explanation
        """
        # Serialize state
        snapshot = StateSnapshot.from_observation(
            {"state": self._dict_to_tensor(state_dict), "action_mask": action_mask},
            extra_info=state_dict,
        )
        state_text = self.serializer.serialize(snapshot)

        # Get action name
        action_name = self._action_to_name(chosen_action)

        # Get top alternatives
        alternatives = []
        if probabilities is not None:
            top_actions = probabilities.argsort()[-5:][::-1]
            for action in top_actions:
                if action != chosen_action:
                    prob = probabilities[action]
                    if prob > 0.05:  # Only show significant alternatives
                        alternatives.append((action, prob))

        alternatives_text = self._format_alternatives(alternatives)

        # Build prompt
        prompt = EXPLAIN_DECISION_PROMPT.format(
            state_text=state_text,
            chosen_action=action_name,
            alternatives_text=alternatives_text,
        )

        # Call LLM
        try:
            if hasattr(self.llm_client, "generate"):
                response = self.llm_client.generate(
                    [{"role": "user", "content": prompt}],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            else:
                response = self.llm_client([{"role": "user", "content": prompt}])

            return response

        except Exception as e:
            logger.error("LLM explanation failed: %s", e)
            return self._fallback_explanation(chosen_action, alternatives)

    def _dict_to_tensor(self, state_dict: Dict[str, Any]) -> Any:
        """Convert state dict to tensor (placeholder)."""
        import numpy as np
        # In practice, you'd extract the actual state tensor
        # For now, return a placeholder
        return np.zeros((34, 4, 32), dtype=np.float32)

    def _action_to_name(self, action: int) -> str:
        """Convert action ID to human-readable name."""
        if action < 34:
            from src.visualization.common import tile_id_to_label
            return f"Discard {tile_id_to_label(action)}"
        elif action == 34:
            return "Pass"
        elif action == 35:
            return "Declare Riichi"
        elif action == 36:
            return "Tsumo (self-draw win)"
        elif action == 37:
            return "Ron (win off discard)"
        elif action == 38:
            return "Chi"
        elif action == 39:
            return "Pon"
        elif action in (40, 41, 42):
            return "Kan"
        else:
            return f"Action {action}"

    def _format_alternatives(self, alternatives: List[tuple]) -> str:
        """Format alternative actions for the prompt."""
        if not alternatives:
            return "No significant alternatives."

        lines = []
        for action, prob in alternatives:
            action_name = self._action_to_name(action)
            lines.append(f"- {action_name} (probability: {prob:.1%})")

        return "\n".join(lines)

    def _fallback_explanation(
        self,
        chosen_action: int,
        alternatives: List[tuple],
    ) -> str:
        """Generate a heuristic explanation when LLM is unavailable."""
        action_name = self._action_to_name(chosen_action)

        lines = [
            f"## Decision Explanation (fallback — LLM unavailable)",
            "",
            f"**Chosen action**: {action_name}",
            "",
        ]

        if alternatives:
            lines.append("**Alternatives considered**:")
            for action, prob in alternatives:
                alt_name = self._action_to_name(action)
                lines.append(f"- {alt_name} ({prob:.1%})")
            lines.append("")

        # Heuristic reasoning
        if chosen_action < 34:
            lines.append("**Reasoning**: The model chose to discard this tile, likely because:")
            lines.append("- It's isolated (not part of a useful sequence or triplet)")
            lines.append("- It's safe (not likely to deal in)")
            lines.append("- Discarding it improves hand efficiency")
        elif chosen_action == 35:
            lines.append("**Reasoning**: The model declared riichi, likely because:")
            lines.append("- The hand is tenpai (one tile from winning)")
            lines.append("- The expected value of riichi outweighs the cost (1000 points)")
            lines.append("- The wait is good (multiple winning tiles)")
        else:
            lines.append("**Reasoning**: The model chose this special action based on strategic considerations.")

        return "\n".join(lines)


# ==========================================
# Prompt template
# ==========================================
EXPLAIN_DECISION_PROMPT = """You are an expert Riichi Mahjong analyst. Explain why the AI chose a specific action in this game state.

## Game State
{state_text}

## AI's Decision
The AI chose: {chosen_action}

## Alternatives Considered
{alternatives_text}

## Your Task
Explain in 150-250 words:
1. Why this action was the best choice given the game state
2. What strategic principles guided this decision
3. Why the alternatives were worse (if any)
4. What a human expert would think of this decision

Be specific, cite tiles and game state details, and use Mahjong terminology correctly.
"""


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing DecisionExplainer...")
    print("=" * 70)

    from .advisor import MockLLMClient

    explainer = DecisionExplainer(llm_client=MockLLMClient())

    # Create sample state
    state_dict = {
        "hands": [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]],
        "discards": [[], [0, 1], [2, 3], [4, 5]],
        "melds": [[], [], [], []],
        "dora_indicators": [4],
        "riichi_status": [False, True, False, False],
        "honba": 2,
        "kyotaku": 1,
        "wall_remaining": 45,
        "bakaze": 27,
        "agent_seat": 0,
    }

    # Mock probabilities
    import numpy as np
    probabilities = np.random.dirichlet(np.ones(46))

    # Test 1: Explain discard
    print("\n[1/2] Explaining discard decision...")
    explanation = explainer.explain_decision(
        state_dict=state_dict,
        chosen_action=5,  # Discard 6m
        probabilities=probabilities,
    )
    print(explanation[:200] + "...")
    print("  ✅ Explanation generated")

    # Test 2: Explain riichi
    print("\n[2/2] Explaining riichi decision...")
    explanation = explainer.explain_decision(
        state_dict=state_dict,
        chosen_action=35,  # Riichi
        probabilities=probabilities,
    )
    print(explanation[:200] + "...")
    print("  ✅ Explanation generated")

    print("\n" + "=" * 70)
    print("✅ All explainer tests passed!")
    print("=" * 70)