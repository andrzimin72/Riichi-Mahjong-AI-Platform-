"""
metrics.py

Comprehensive evaluation metrics for Mahjong AI.

Provides multi-layered analysis:
    1. Placement metrics (rank, score, Tenhou PT)
    2. Offensive metrics (win rate, hand value, riichi success)
    3. Defensive metrics (deal-in rate, win/deal-in ratio)
    4. Efficiency metrics (tenpai rate, shanten)
    5. Advanced metrics (UMAPT, expected value)

Usage:
    from src.evaluation.metrics import EvaluationMetrics
    
    metrics = EvaluationMetrics()
    
    # Record each hand
    metrics.record_hand(hand_result)
    
    # Record each game
    metrics.record_game(game_result)
    
    # Get summary
    summary = metrics.get_summary()
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ==========================================
# Constants
# ==========================================
# Tenhou PT uma (placement bonus) for 4-player mahjong
TENHOU_UMA = [20.0, 10.0, -10.0, -20.0]  # 1st, 2nd, 3rd, 4th

# Starting points in a standard game
STARTING_POINTS = 25000

# Return number (top player gets this back)
RETURN_NUMBER = 20000


# ==========================================
# Data Structures
# ==========================================
@dataclass
class HandResult:
    """Result of a single hand (kyoku)."""
    winner: Optional[str] = None          # Agent ID who won, or None
    loser: Optional[str] = None           # Agent ID who dealt in, or None
    win_type: Optional[str] = None        # "tsumo", "ron", or None
    hand_value: int = 0                   # Points won/lost
    is_exhaustive: bool = False           # True if no winner (ryuukyoku)
    tenpai_players: List[str] = field(default_factory=list)
    is_riichi_win: bool = False           # True if winner was in riichi
    riichi_declared_by: List[str] = field(default_factory=list)  # Who declared riichi
    dora_count: int = 0                   # Total dora in winning hand
    agent_id: str = "player_0"            # The agent we're evaluating
    round_wind: str = "E"                 # "E" or "S"
    honba: int = 0                        # Repeat counter
    
    @property
    def is_win(self) -> bool:
        return self.winner == self.agent_id
    
    @property
    def is_deal_in(self) -> bool:
        return self.loser == self.agent_id
    
    @property
    def was_in_riichi(self) -> bool:
        return self.agent_id in self.riichi_declared_by


@dataclass
class GameResult:
    """Result of a single game (hanchan)."""
    agent_id: str = "player_0"
    rank: int = 1                         # 1-4
    final_score: float = 0.0              # Final score in game points
    hands: List[HandResult] = field(default_factory=list)
    
    @property
    def tenhou_pt(self) -> float:
        """Calculate Tenhou PT for this game."""
        return calculate_tenhou_pt(self.rank, self.final_score)


# ==========================================
# Tenhou PT Calculator
# ==========================================
def calculate_tenhou_pt(rank: int, final_score: float) -> float:
    """
    Calculate Tenhou PT (the official ranking metric).
    
    Formula: uma_bonus + (final_score - return_number) / 1000
    
    Where:
        - uma_bonus: +20, +10, -10, -20 for 1st-4th
        - return_number: 20000 (standard)
        - final_score: actual score at end of game
    
    Args:
        rank: Final placement (1-4)
        final_score: Final score in game points
    
    Returns:
        Tenhou PT value
    """
    if not (1 <= rank <= 4):
        raise ValueError(f"Rank must be 1-4, got {rank}")
    
    uma = TENHOU_UMA[rank - 1]
    score_diff = (final_score - RETURN_NUMBER) / 1000.0
    
    return uma + score_diff


# ==========================================
# Evaluation Metrics
# ==========================================
class EvaluationMetrics:
    """
    Comprehensive evaluation metrics tracker.
    
    Accumulates statistics across hands and games, then computes
    aggregate metrics for analysis.
    
    Usage:
        metrics = EvaluationMetrics(agent_id="player_0")
        
        for hand in hands:
            metrics.record_hand(hand)
        
        for game in games:
            metrics.record_game(game)
        
        summary = metrics.get_summary()
    """
    
    def __init__(self, agent_id: str = "player_0"):
        self.agent_id = agent_id
        
        # Game-level stats
        self.games: List[GameResult] = []
        
        # Hand-level stats
        self.hands: List[HandResult] = []
        
        # Counters
        self.total_hands = 0
        self.total_games = 0
        self.wins = 0
        self.deal_ins = 0
        self.tsumo_wins = 0
        self.ron_wins = 0
        self.exhaustive_draws = 0
        self.tenpai_at_exhaustive = 0
        self.riichi_declarations = 0
        self.riichi_wins = 0
        self.riichi_deal_ins = 0
        
        # Value tracking
        self.win_values: List[int] = []
        self.deal_in_values: List[int] = []
        self.riichi_win_values: List[int] = []
        
        # Per-game tracking
        self.ranks: List[int] = []
        self.scores: List[float] = []
        self.tenhou_pts: List[float] = []
    
    # ==========================================
    # Recording Methods
    # ==========================================
    def record_hand(self, hand: HandResult) -> None:
        """Record the result of a single hand."""
        self.hands.append(hand)
        self.total_hands += 1
        
        if hand.is_win:
            self.wins += 1
            self.win_values.append(hand.hand_value)
            
            if hand.win_type == "tsumo":
                self.tsumo_wins += 1
            elif hand.win_type == "ron":
                self.ron_wins += 1
            
            if hand.is_riichi_win:
                self.riichi_wins += 1
                self.riichi_win_values.append(hand.hand_value)
        
        if hand.is_deal_in:
            self.deal_ins += 1
            self.deal_in_values.append(hand.hand_value)
            
            if hand.was_in_riichi:
                self.riichi_deal_ins += 1
        
        if hand.is_exhaustive:
            self.exhaustive_draws += 1
            if hand.agent_id in hand.tenpai_players:
                self.tenpai_at_exhaustive += 1
        
        if hand.agent_id in hand.riichi_declared_by:
            self.riichi_declarations += 1
    
    def record_game(self, game: GameResult) -> None:
        """Record the result of a single game."""
        self.games.append(game)
        self.total_games += 1
        
        self.ranks.append(game.rank)
        self.scores.append(game.final_score)
        self.tenhou_pts.append(game.tenhou_pt)
    
    # ==========================================
    # Metric Calculations
    # ==========================================
    def _safe_div(self, numerator: float, denominator: float, default: float = 0.0) -> float:
        """Safe division that returns default if denominator is 0."""
        return numerator / denominator if denominator > 0 else default
    
    def get_placement_metrics(self) -> Dict[str, Any]:
        """Get placement-related metrics."""
        if self.total_games == 0:
            return {}
        
        ranks_array = np.array(self.ranks)
        scores_array = np.array(self.scores)
        pts_array = np.array(self.tenhou_pts)
        
        rank_dist = {
            "1st": int((ranks_array == 1).sum()),
            "2nd": int((ranks_array == 2).sum()),
            "3rd": int((ranks_array == 3).sum()),
            "4th": int((ranks_array == 4).sum()),
        }
        
        return {
            "games_played": self.total_games,
            "avg_rank": float(ranks_array.mean()),
            "std_rank": float(ranks_array.std()),
            "avg_score": float(scores_array.mean()),
            "std_score": float(scores_array.std()),
            "avg_tenhou_pt": float(pts_array.mean()),
            "std_tenhou_pt": float(pts_array.std()),
            "total_tenhou_pt": float(pts_array.sum()),
            "rank_distribution": rank_dist,
            "first_place_rate": self._safe_div(rank_dist["1st"], self.total_games),
            "fourth_place_rate": self._safe_div(rank_dist["4th"], self.total_games),
        }
    
    def get_offensive_metrics(self) -> Dict[str, Any]:
        """Get offensive-related metrics."""
        if self.total_hands == 0:
            return {}
        
        win_rate = self._safe_div(self.wins, self.total_hands)
        avg_win_value = float(np.mean(self.win_values)) if self.win_values else 0.0
        
        tsumo_rate = self._safe_div(self.tsumo_wins, self.wins)
        ron_rate = self._safe_div(self.ron_wins, self.wins)
        
        # Riichi metrics
        riichi_rate = self._safe_div(self.riichi_declarations, self.total_hands)
        riichi_success_rate = self._safe_div(self.riichi_wins, self.riichi_declarations)
        avg_riichi_win_value = float(np.mean(self.riichi_win_values)) if self.riichi_win_values else 0.0
        
        return {
            "total_hands": self.total_hands,
            "wins": self.wins,
            "win_rate": win_rate,
            "avg_win_value": avg_win_value,
            "tsumo_wins": self.tsumo_wins,
            "ron_wins": self.ron_wins,
            "tsumo_rate": tsumo_rate,
            "ron_rate": ron_rate,
            "riichi_declarations": self.riichi_declarations,
            "riichi_rate": riichi_rate,
            "riichi_wins": self.riichi_wins,
            "riichi_success_rate": riichi_success_rate,
            "avg_riichi_win_value": avg_riichi_win_value,
        }
    
    def get_defensive_metrics(self) -> Dict[str, Any]:
        """Get defensive-related metrics."""
        if self.total_hands == 0:
            return {}
        
        deal_in_rate = self._safe_div(self.deal_ins, self.total_hands)
        avg_deal_in_value = float(np.mean(self.deal_in_values)) if self.deal_in_values else 0.0
        
        # Win/Deal-in ratio (key defensive metric)
        # Higher is better — winning more than dealing in
        win_deal_in_ratio = self._safe_div(self.wins, self.deal_ins, default=float('inf') if self.wins > 0 else 0.0)
        
        # Riichi defense
        riichi_deal_in_rate = self._safe_div(self.riichi_deal_ins, self.riichi_declarations)
        
        # Net score per hand (wins - deal-ins)
        total_won = sum(self.win_values)
        total_lost = sum(self.deal_in_values)
        net_per_hand = self._safe_div(total_won - total_lost, self.total_hands)
        
        return {
            "deal_ins": self.deal_ins,
            "deal_in_rate": deal_in_rate,
            "avg_deal_in_value": avg_deal_in_value,
            "win_deal_in_ratio": win_deal_in_ratio,
            "riichi_deal_ins": self.riichi_deal_ins,
            "riichi_deal_in_rate": riichi_deal_in_rate,
            "total_points_won": total_won,
            "total_points_lost": total_lost,
            "net_points": total_won - total_lost,
            "net_points_per_hand": net_per_hand,
        }
    
    def get_efficiency_metrics(self) -> Dict[str, Any]:
        """Get efficiency-related metrics."""
        if self.exhaustive_draws == 0:
            tenpai_rate = 0.0
        else:
            tenpai_rate = self._safe_div(self.tenpai_at_exhaustive, self.exhaustive_draws)
        
        return {
            "exhaustive_draws": self.exhaustive_draws,
            "tenpai_at_exhaustive": self.tenpai_at_exhaustive,
            "tenpai_rate_at_exhaustive": tenpai_rate,
        }
    
    def get_advanced_metrics(self) -> Dict[str, Any]:
        """Get advanced metrics (expert analysis)."""
        if self.total_hands == 0:
            return {}
        
        # Expected value per hand
        total_won = sum(self.win_values)
        total_lost = sum(self.deal_in_values)
        expected_value = self._safe_div(total_won - total_lost, self.total_hands)
        
        # Risk/reward ratio
        # Higher is better — winning more per risk taken
        avg_win = float(np.mean(self.win_values)) if self.win_values else 0.0
        avg_loss = float(np.mean(self.deal_in_values)) if self.deal_in_values else 0.0
        risk_reward_ratio = self._safe_div(avg_win, avg_loss, default=float('inf') if avg_win > 0 else 0.0)
        
        # UMAPT (Uma-adjusted Mean Average Points Tenhou)
        # This is avg_tenhou_pt, already calculated
        umapt = float(np.mean(self.tenhou_pts)) if self.tenhou_pts else 0.0
        
        # Performance index (composite score)
        # Combines multiple metrics into a single score
        # Higher is better
        placement = self.get_placement_metrics()
        offensive = self.get_offensive_metrics()
        defensive = self.get_defensive_metrics()
        
        if placement and offensive and defensive:
            # Weighted composite
            performance_index = (
                (2.5 - placement["avg_rank"]) * 10 +  # Placement (0-25)
                offensive["win_rate"] * 20 +           # Win rate (0-20)
                min(defensive["win_deal_in_ratio"], 3) * 10 +  # W/DI ratio (0-30)
                (1 - defensive["deal_in_rate"]) * 15 +  # Defense (0-15)
                offensive["riichi_success_rate"] * 10   # Riichi success (0-10)
            )
        else:
            performance_index = 0.0
        
        return {
            "expected_value_per_hand": expected_value,
            "risk_reward_ratio": risk_reward_ratio,
            "umapt": umapt,
            "performance_index": performance_index,
        }
    
    # ==========================================
    # Summary Methods
    # ==========================================
    def get_summary(self) -> Dict[str, Any]:
        """Get complete summary of all metrics."""
        return {
            "agent_id": self.agent_id,
            "placement": self.get_placement_metrics(),
            "offensive": self.get_offensive_metrics(),
            "defensive": self.get_defensive_metrics(),
            "efficiency": self.get_efficiency_metrics(),
            "advanced": self.get_advanced_metrics(),
        }
    
    def estimate_tenhou_rank(self) -> Dict[str, Any]:
        """
        Estimate Tenhou rank based on UMAPT.
        
        Tenhou rank thresholds (approximate):
            初心 (Beginner): UMAPT < 0
            雀傑 (Adept):    0 <= UMAPT < 5
            雀豪 (Expert):   5 <= UMAPT < 10
            雀聖 (Saint):    10 <= UMAPT < 15
            雀神 (God):      UMAPT >= 15
        """
        if not self.tenhou_pts:
            return {"rank": "Unknown", "umapt": 0.0}
        
        umapt = float(np.mean(self.tenhou_pts))
        
        if umapt >= 15:
            rank = "雀神 (God)"
        elif umapt >= 10:
            rank = "雀聖 (Saint)"
        elif umapt >= 5:
            rank = "雀豪 (Expert)"
        elif umapt >= 0:
            rank = "雀傑 (Adept)"
        else:
            rank = "初心 (Beginner)"
        
        return {"rank": rank, "umapt": umapt}
    
    def print_summary(self) -> None:
        """Print a formatted summary of all metrics."""
        summary = self.get_summary()
        rank_est = self.estimate_tenhou_rank()
        
        print("\n" + "=" * 70)
        print(f"📊 Evaluation Metrics for {self.agent_id}")
        print("=" * 70)
        
        # Placement
        if summary["placement"]:
            p = summary["placement"]
            print("\n🏆 PLACEMENT METRICS")
            print(f"   Games played:        {p['games_played']:>6}")
            print(f"   Average rank:        {p['avg_rank']:>6.2f} ± {p['std_rank']:.2f}")
            print(f"   Average score:       {p['avg_score']:>10.1f}")
            print(f"   Average Tenhou PT:   {p['avg_tenhou_pt']:>10.2f}")
            print(f"   Total Tenhou PT:     {p['total_tenhou_pt']:>10.2f}")
            print(f"   Rank distribution:")
            for rank_name, count in p['rank_distribution'].items():
                pct = count / p['games_played'] * 100
                print(f"      {rank_name}: {count:>4} ({pct:>5.1f}%)")
            print(f"   1st place rate:      {p['first_place_rate']:>10.1%}")
            print(f"   4th place rate:      {p['fourth_place_rate']:>10.1%}")
        
        # Offensive
        if summary["offensive"]:
            o = summary["offensive"]
            print("\n⚔️  OFFENSIVE METRICS")
            print(f"   Win rate:            {o['win_rate']:>10.1%}")
            print(f"   Avg win value:       {o['avg_win_value']:>10.0f}")
            print(f"   Tsumo / Ron:         {o['tsumo_wins']:>4} / {o['ron_wins']:<4} "
                  f"({o['tsumo_rate']:.0%} / {o['ron_rate']:.0%})")
            print(f"   Riichi declarations: {o['riichi_declarations']:>6} "
                  f"({o['riichi_rate']:.1%} of hands)")
            print(f"   Riichi success rate: {o['riichi_success_rate']:>10.1%}")
            print(f"   Avg riichi win:      {o['avg_riichi_win_value']:>10.0f}")
        
        # Defensive
        if summary["defensive"]:
            d = summary["defensive"]
            print("\n🛡️  DEFENSIVE METRICS")
            print(f"   Deal-in rate:        {d['deal_in_rate']:>10.1%}")
            print(f"   Avg deal-in value:   {d['avg_deal_in_value']:>10.0f}")
            print(f"   Win/Deal-in ratio:   {d['win_deal_in_ratio']:>10.2f}")
            print(f"   Riichi deal-in rate: {d['riichi_deal_in_rate']:>10.1%}")
            print(f"   Net points:          {d['net_points']:>+10,}")
            print(f"   Net per hand:        {d['net_points_per_hand']:>+10.1f}")
        
        # Efficiency
        if summary["efficiency"]:
            e = summary["efficiency"]
            print("\n⚡ EFFICIENCY METRICS")
            print(f"   Exhaustive draws:    {e['exhaustive_draws']:>6}")
            print(f"   Tenpai at exhaust:   {e['tenpai_at_exhaustive']:>6}")
            print(f"   Tenpai rate:         {e['tenpai_rate_at_exhaustive']:>10.1%}")
        
        # Advanced
        if summary["advanced"]:
            a = summary["advanced"]
            print("\n🎯 ADVANCED METRICS")
            print(f"   Expected value/hand: {a['expected_value_per_hand']:>+10.1f}")
            print(f"   Risk/reward ratio:   {a['risk_reward_ratio']:>10.2f}")
            print(f"   UMAPT:               {a['umapt']:>10.2f}")
            print(f"   Performance index:   {a['performance_index']:>10.2f}")
        
        # Rank estimate
        print("\n📈 ESTIMATED RANK")
        print(f"   {rank_est['rank']} (UMAPT: {rank_est['umapt']:.2f})")
        
        print("=" * 70)
    
    def save(self, path: Path) -> None:
        """Save metrics summary to JSON file."""
        summary = self.get_summary()
        summary["estimated_rank"] = self.estimate_tenhou_rank()
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ Metrics saved to {path}")
    
    @classmethod
    def load(cls, path: Path) -> Dict[str, Any]:
        """Load metrics summary from JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


# ==========================================
# Comparison Utilities
# ==========================================
def compare_metrics(metrics_a: EvaluationMetrics, metrics_b: EvaluationMetrics,
                   name_a: str = "A", name_b: str = "B") -> Dict[str, Any]:
    """
    Compare two sets of metrics side-by-side.
    
    Useful for comparing:
        - BC-only vs RL-trained
        - Different hyperparameter settings
        - Before/after improvements
    """
    summary_a = metrics_a.get_summary()
    summary_b = metrics_b.get_summary()
    
    comparison = {}
    
    # Compare key metrics
    key_metrics = [
        ("avg_rank", "placement", False),  # Lower is better
        ("avg_tenhou_pt", "placement", True),  # Higher is better
        ("win_rate", "offensive", True),
        ("deal_in_rate", "defensive", False),
        ("win_deal_in_ratio", "defensive", True),
        ("riichi_success_rate", "offensive", True),
    ]
    
    for metric_name, category, higher_is_better in key_metrics:
        val_a = summary_a.get(category, {}).get(metric_name, 0.0)
        val_b = summary_b.get(category, {}).get(metric_name, 0.0)
        
        diff = val_b - val_a
        if higher_is_better:
            winner = name_b if diff > 0 else name_a
        else:
            winner = name_b if diff < 0 else name_a
        
        comparison[metric_name] = {
            name_a: val_a,
            name_b: val_b,
            "diff": diff,
            "winner": winner,
        }
    
    return comparison


def print_comparison(comparison: Dict[str, Any], name_a: str = "A", name_b: str = "B") -> None:
    """Print a formatted comparison table."""
    print("\n" + "=" * 70)
    print(f"📊 Comparison: {name_a} vs {name_b}")
    print("=" * 70)
    print(f"{'Metric':<25} {name_a:>12} {name_b:>12} {'Diff':>12} {'Winner':>10}")
    print("-" * 70)
    
    for metric_name, data in comparison.items():
        val_a = data[name_a]
        val_b = data[name_b]
        diff = data["diff"]
        winner = data["winner"]
        
        # Format based on metric type
        if "rate" in metric_name:
            val_a_str = f"{val_a:.1%}"
            val_b_str = f"{val_b:.1%}"
            diff_str = f"{diff:+.1%}"
        elif "rank" in metric_name:
            val_a_str = f"{val_a:.2f}"
            val_b_str = f"{val_b:.2f}"
            diff_str = f"{diff:+.2f}"
        else:
            val_a_str = f"{val_a:.2f}"
            val_b_str = f"{val_b:.2f}"
            diff_str = f"{diff:+.2f}"
        
        winner_marker = "🏆" if winner == name_b else "  "
        print(f"{metric_name:<25} {val_a_str:>12} {val_b_str:>12} {diff_str:>12} {winner_marker}{winner:>8}")
    
    print("=" * 70)


# ==========================================
# Standalone Test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("🧪 Testing EvaluationMetrics...")
    print("=" * 70)
    
    # Create sample data
    metrics = EvaluationMetrics(agent_id="player_0")
    
    # Simulate 10 games with varying results
    np.random.seed(42)
    for game_idx in range(10):
        game_hands = []
        
        # Each game has ~8 hands
        for hand_idx in range(8):
            outcome = np.random.random()
            
            if outcome < 0.25:
                # Win by tsumo
                hand = HandResult(
                    winner="player_0",
                    win_type="tsumo",
                    hand_value=int(np.random.choice([2000, 4000, 6000, 8000])),
                    agent_id="player_0",
                    is_riichi_win=np.random.random() < 0.5,
                    riichi_declared_by=["player_0"] if np.random.random() < 0.5 else [],
                )
            elif outcome < 0.45:
                # Win by ron
                hand = HandResult(
                    winner="player_0",
                    win_type="ron",
                    hand_value=int(np.random.choice([3000, 6000, 8000, 12000])),
                    agent_id="player_0",
                    is_riichi_win=np.random.random() < 0.6,
                    riichi_declared_by=["player_0"] if np.random.random() < 0.6 else [],
                )
            elif outcome < 0.60:
                # Deal in
                hand = HandResult(
                    loser="player_0",
                    hand_value=int(np.random.choice([4000, 8000, 12000])),
                    agent_id="player_0",
                    was_in_riichi=np.random.random() < 0.3,
                    riichi_declared_by=["player_0"] if np.random.random() < 0.3 else [],
                )
            elif outcome < 0.80:
                # Exhaustive draw, tenpai
                hand = HandResult(
                    is_exhaustive=True,
                    tenpai_players=["player_0"],
                    agent_id="player_0",
                )
            else:
                # Exhaustive draw, noten
                hand = HandResult(
                    is_exhaustive=True,
                    tenpai_players=[],
                    agent_id="player_0",
                )
            
            game_hands.append(hand)
            metrics.record_hand(hand)
        
        # Game result
        rank = np.random.choice([1, 2, 3, 4], p=[0.3, 0.35, 0.25, 0.1])
        score = 25000 + np.random.normal(0, 15000)
        game = GameResult(
            agent_id="player_0",
            rank=rank,
            final_score=score,
            hands=game_hands,
        )
        metrics.record_game(game)
    
    # Print summary
    metrics.print_summary()
    
    # Test Tenhou PT calculation
    print("\n🧪 Testing Tenhou PT calculation:")
    test_cases = [
        (1, 35000, 20 + (35000 - 20000) / 1000),  # 1st with 35000
        (2, 25000, 10 + (25000 - 20000) / 1000),  # 2nd with 25000
        (3, 15000, -10 + (15000 - 20000) / 1000), # 3rd with 15000
        (4, 5000, -20 + (5000 - 20000) / 1000),   # 4th with 5000
    ]
    for rank, score, expected in test_cases:
        pt = calculate_tenhou_pt(rank, score)
        print(f"   Rank {rank}, Score {score}: PT = {pt:.2f} (expected {expected:.2f})")
        assert abs(pt - expected) < 0.01
    
    # Test save/load
    print("\n🧪 Testing save/load:")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        save_path = Path(tmp) / "metrics.json"
        metrics.save(save_path)
        loaded = EvaluationMetrics.load(save_path)
        print(f"   ✅ Saved and loaded metrics")
        print(f"   Loaded avg_rank: {loaded['placement']['avg_rank']:.2f}")
    
    print("\n" + "=" * 70)
    print("✅ All metrics tests passed!")
    print("=" * 70)