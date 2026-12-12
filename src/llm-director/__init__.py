"""
src.llm_director — LLM Strategic Director for Mahjong AI.

Hybrid RL + LLM system providing:
    - Mode 1 (Analyzer): Post-game strategic analysis reports
    - Mode 2 (Advisor): Real-time strategic advice at key decision points
    - Mode 3 (Explainer): Decision explanation (NEW)

Design philosophy:
    The LLM is an ADVISOR, not a decision-maker. The RL agent remains the
    primary decision-maker. The LLM provides strategic context at key moments
    (riichi decisions, defensive choices, meld timing) but does not override
    the agent's learned policy.

Components:
    - StrategicDirector: Main orchestrator
    - GameAnalyzer: Post-game analysis (Mode 1)
    - StrategicAdvisor: Real-time advice (Mode 2)
    - DecisionExplainer: Decision explanation (Mode 3)
    - StateSerializer: Game state → text for LLM
    - SemanticCache: Response caching for performance

Backends:
    - mock:    For testing without a real model
    - vllm:    Local inference with vLLM (fastest, requires GPU)
    - openai:  API-based (Mistral via Together AI, etc.)

Usage:
    from src.llm_director import StrategicDirector, DecisionExplainer

    director = StrategicDirector.from_config("configs/llm_director.yaml")

    # Mode 1: Post-game analysis
    report = director.analyze_game(game_result, metrics)

    # Mode 2: Real-time advice
    if director.should_advise(action_mask, state_dict):
        advice = director.get_advice(snapshot)

    # Mode 3: Decision explanation
    explainer = DecisionExplainer(director.llm_client)
    explanation = explainer.explain_decision(state_dict, chosen_action, probabilities)
"""

from __future__ import annotations

# ==========================================
# Main director
# ==========================================
from .director import (
    StrategicDirector,
    create_llm_client,
)

# ==========================================
# Mode 1: Post-game analysis
# ==========================================
from .analyzer import GameAnalyzer

# ==========================================
# Mode 2: Real-time advice
# ==========================================
from .advisor import (
    StrategicAdvisor,
    MockLLMClient,
)

# ==========================================
# Mode 3: Decision explanation (NEW)
# ==========================================
from .explainer import DecisionExplainer

# ==========================================
# State serialization
# ==========================================
from .state_serializer import (
    StateSerializer,
    StateSnapshot,
    hand_to_str,
    tile_id_to_str,
    TILE_ID_TO_MJAI,
    SEAT_NAMES,
    WIND_NAMES,
)

# ==========================================
# Caching
# ==========================================
from .cache import SemanticCache, CacheEntry

# ==========================================
# Prompts
# ==========================================
from .prompts import (
    ANALYST_SYSTEM_PROMPT,
    ADVISOR_SYSTEM_PROMPT,
    CRITIQUE_SYSTEM_PROMPT,
    EXPLAIN_DECISION_PROMPT,
    build_advisor_prompt,
    build_analyst_prompt,
    build_critique_prompt,
)


__all__ = [
    # Director
    "StrategicDirector",
    "create_llm_client",
    # Analyzer (Mode 1)
    "GameAnalyzer",
    # Advisor (Mode 2)
    "StrategicAdvisor",
    "MockLLMClient",
    # Explainer (Mode 3)
    "DecisionExplainer",
    # Serialization
    "StateSerializer",
    "StateSnapshot",
    "hand_to_str",
    "tile_id_to_str",
    "TILE_ID_TO_MJAI",
    "SEAT_NAMES",
    "WIND_NAMES",
    # Cache
    "SemanticCache",
    "CacheEntry",
    # Prompts
    "ANALYST_SYSTEM_PROMPT",
    "ADVISOR_SYSTEM_PROMPT",
    "CRITIQUE_SYSTEM_PROMPT",
    "EXPLAIN_DECISION_PROMPT",
    "build_advisor_prompt",
    "build_analyst_prompt",
    "build_critique_prompt",
]