"""
src.evaluation — Comprehensive evaluation framework for Mahjong AI.

This package provides:
    - EvaluationMetrics: Multi-layered metrics tracker
    - HandResult: Result of a single hand (kyoku)
    - GameResult: Result of a single game (hanchan)
    - ModelComparator: Side-by-side comparison of two models
    - Tenhou PT calculation: The official ranking metric
    - Comparison utilities: Compare two sets of metrics

Metrics categories:
    1. Placement: rank, score, Tenhou PT, rank distribution
    2. Offensive: win rate, hand value, tsumo/ron ratio, riichi success
    3. Defensive: deal-in rate, win/deal-in ratio, riichi defense
    4. Efficiency: tenpai rate at exhaustive draw
    5. Advanced: expected value, risk/reward, UMAPT, performance index

Tenhou rank estimation:
    UMAPT >= 15:  雀神 (God) — Top 0.1%
    UMAPT >= 10:  雀聖 (Saint) — Top 1%
    UMAPT >= 5:   雀豪 (Expert) — Top 5%
    UMAPT >= 0:   雀傑 (Adept) — Above average
    UMAPT < 0:    初心 (Beginner) — Below average

Usage:
    from src.evaluation import EvaluationMetrics, HandResult, GameResult

    metrics = EvaluationMetrics(agent_id="player_0")

    for hand in hands:
        metrics.record_hand(hand)

    for game in games:
        metrics.record_game(game)

    metrics.print_summary()
    rank_est = metrics.estimate_tenhou_rank()

Model comparison:
    from src.evaluation import ModelComparator

    comparator = ModelComparator(model_a, model_b, name_a="CNN", name_b="Transformer")
    results = comparator.compare_states(states)
    comparator.print_summary(results)
    comparator.plot_comparison(results, output_path="comparison.png")
"""

from __future__ import annotations

# ==========================================
# Metrics
# ==========================================
from .metrics import (
    EvaluationMetrics,
    HandResult,
    GameResult,
    # Tenhou PT
    calculate_tenhou_pt,
    TENHOU_UMA,
    STARTING_POINTS,
    RETURN_NUMBER,
    # Comparison
    compare_metrics,
    print_comparison,
)

# ==========================================
# Model comparator (NEW)
# ==========================================
from .comparator import (
    ModelComparator,
    ComparisonResult,
    ComparisonSummary,
)


__all__ = [
    # Metrics
    "EvaluationMetrics",
    "HandResult",
    "GameResult",
    "calculate_tenhou_pt",
    "TENHOU_UMA",
    "STARTING_POINTS",
    "RETURN_NUMBER",
    "compare_metrics",
    "print_comparison",
    # Model comparator
    "ModelComparator",
    "ComparisonResult",
    "ComparisonSummary",
]