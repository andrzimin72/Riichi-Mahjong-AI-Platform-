"""
opponent_model.py

Opponent modeling for Riichi Mahjong.

Provides:
    - OpponentFeatureExtractor: computes 16 hand-crafted features per opponent
    - OpponentEmbedder: optional learned projection to D dimensions
    - OpponentContextFusion: integrates opponent context with main features

The opponent context is passed as a separate observation key:
    obs["opponent_context"] -> (B, 3, 16) tensor

Where 3 = three opponents (excluding self), 16 = feature dimension.

Usage:
    from src.models.opponent_model import OpponentFeatureExtractor, OpponentEmbedder

    extractor = OpponentFeatureExtractor()
    features = extractor.extract(opponent_states)  # (B, 3, 16)

    embedder = OpponentEmbedder(input_dim=16, output_dim=32)
    embedded = embedder(features)  # (B, 3, 32)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ==========================================
# Constants
# ==========================================
OPPONENT_FEATURE_DIM = 16
NUM_OPPONENTS = 3  # 4 players minus self


# ==========================================
# Per-opponent state tracker
# ==========================================
@dataclass
class OpponentState:
    """Tracks the behavioral state of a single opponent across a game."""
    seat: int
    hands_played: int = 0
    wins: int = 0
    deal_ins: int = 0
    riichi_declarations: int = 0
    meld_calls: int = 0
    meld_opportunities: int = 0
    safe_discards: int = 0
    threatened_discards: int = 0
    total_discards: int = 0
    total_hand_value: int = 0
    tsumo_wins: int = 0
    recent_melds: int = 0  # Melds in last 5 turns
    recent_discard_safety: List[float] = field(default_factory=list)
    river_length: int = 0
    is_riichi: bool = False
    is_dealer: bool = False
    points: float = 25000.0
    turn_counter: int = 0

    def reset(self) -> None:
        """Reset for a new game."""
        self.hands_played = 0
        self.wins = 0
        self.deal_ins = 0
        self.riichi_declarations = 0
        self.meld_calls = 0
        self.meld_opportunities = 0
        self.safe_discards = 0
        self.threatened_discards = 0
        self.total_discards = 0
        self.total_hand_value = 0
        self.tsumo_wins = 0
        self.recent_melds = 0
        self.recent_discard_safety = []
        self.river_length = 0
        self.is_riichi = False
        self.points = 25000.0
        self.turn_counter = 0

    def record_action(self, action: int, is_safe: bool = False,
                     is_threatened: bool = False) -> None:
        """Record an opponent's action for behavioral tracking."""
        from .engine_bridge import (
            ACT_RIICHI, ACT_CHI, ACT_PON, ACT_DAIMINKAN, ACT_ANKAN, ACT_KAKAN,
            ACT_DISCARD_END, ACT_PASS,
        )

        self.turn_counter += 1

        # Riichi
        if action == ACT_RIICHI:
            self.riichi_declarations += 1
            self.is_riichi = True

        # Melds
        if action in (ACT_CHI, ACT_PON, ACT_DAIMINKAN):
            self.meld_calls += 1
            self.recent_melds += 1
        if action in (ACT_CHI, ACT_PON, ACT_DAIMINKAN, ACT_ANKAN, ACT_KAKAN):
            self.meld_opportunities = max(self.meld_opportunities, self.meld_calls)

        # Discards
        if 0 <= action <= ACT_DISCARD_END:
            self.total_discards += 1
            self.river_length += 1
            if is_threatened:
                self.threatened_discards += 1
                if is_safe:
                    self.safe_discards += 1
                # Track safety trend (last 10 discards)
                self.recent_discard_safety.append(1.0 if is_safe else 0.0)
                if len(self.recent_discard_safety) > 10:
                    self.recent_discard_safety.pop(0)

        # Decay recent melds every 5 turns
        if self.turn_counter % 5 == 0:
            self.recent_melds = max(0, self.recent_melds - 1)

    def record_hand_end(self, won: bool, dealt_in: bool,
                       hand_value: int = 0, is_tsumo: bool = False) -> None:
        """Record the end of a hand for this opponent."""
        self.hands_played += 1
        if won:
            self.wins += 1
            self.total_hand_value += hand_value
            if is_tsumo:
                self.tsumo_wins += 1
        if dealt_in:
            self.deal_ins += 1
        self.is_riichi = False


class OpponentFeatureExtractor:
    """
    Extracts 16 hand-crafted features per opponent from their tracked state.

    Features are normalized to [0, 1] (or [-1, 1] for relative measures)
    for stable neural network input.
    """

    def extract(self, opponent_states: List[OpponentState],
                self_seat: int, self_points: float) -> np.ndarray:
        """
        Extract features for all opponents.

        Args:
            opponent_states: List of 3 OpponentState objects (one per opponent)
            self_seat: The seat of the agent (0-3)
            self_points: The agent's current points

        Returns:
            NumPy array of shape (3, 16), dtype float32
        """
        if len(opponent_states) != NUM_OPPONENTS:
            raise ValueError(
                f"Expected {NUM_OPPONENTS} opponent states, got {len(opponent_states)}"
            )

        features = np.zeros((NUM_OPPONENTS, OPPONENT_FEATURE_DIM), dtype=np.float32)

        for i, opp in enumerate(opponent_states):
            features[i] = self._extract_single(opp, self_seat, self_points)

        return features

    def _extract_single(self, opp: OpponentState, self_seat: int,
                       self_points: float) -> np.ndarray:
        """Extract 16 features for a single opponent."""
        f = np.zeros(OPPONENT_FEATURE_DIM, dtype=np.float32)

        # 0: is_riichi
        f[0] = 1.0 if opp.is_riichi else 0.0

        # 1: num_melds (normalized, cap at 4)
        f[1] = min(opp.num_melds if hasattr(opp, 'num_melds') else
                   sum(1 for _ in []), 4) / 4.0
        # Use meld_calls as proxy since num_melds isn't tracked directly
        f[1] = min(opp.meld_calls, 4) / 4.0

        # 2: aggression_score (calls / opportunities)
        f[2] = (opp.meld_calls / max(opp.meld_opportunities, 1))

        # 3: defense_score (safe discards when threatened)
        if opp.threatened_discards > 0:
            f[3] = opp.safe_discards / opp.threatened_discards
        else:
            f[3] = 0.5  # Neutral default

        # 4: riichi_rate
        f[4] = (opp.riichi_declarations / max(opp.hands_played, 1))

        # 5: win_rate
        f[5] = (opp.wins / max(opp.hands_played, 1))

        # 6: deal_in_rate
        f[6] = (opp.deal_ins / max(opp.hands_played, 1))

        # 7: avg_hand_value (normalized, cap at 32000 = yakuman)
        if opp.wins > 0:
            f[7] = min(opp.total_hand_value / opp.wins, 32000) / 32000.0
        else:
            f[7] = 0.0

        # 8: tsumo_ratio
        if opp.wins > 0:
            f[8] = opp.tsumo_wins / opp.wins
        else:
            f[8] = 0.5  # Neutral default

        # 9: seat_distance (1, 2, or 3 seats away, normalized)
        distance = (opp.seat - self_seat) % 4
        if distance == 0:
            distance = 4  # Shouldn't happen, but handle gracefully
        f[9] = distance / 4.0

        # 10: points_relative (normalized to [-1, 1])
        points_diff = opp.points - self_points
        f[10] = max(-1.0, min(1.0, points_diff / 50000.0))

        # 11: hands_played (normalized, cap at 20)
        f[11] = min(opp.hands_played, 20) / 20.0

        # 12: recent_activity (melds in last 5 turns, normalized)
        f[12] = min(opp.recent_melds, 3) / 3.0

        # 13: discard_safety_trend (average of last 10 discard safeties)
        if opp.recent_discard_safety:
            f[13] = sum(opp.recent_discard_safety) / len(opp.recent_discard_safety)
        else:
            f[13] = 0.5

        # 14: is_dealer
        f[14] = 1.0 if opp.is_dealer else 0.0

        # 15: river_length (normalized, cap at 30 discards)
        f[15] = min(opp.river_length, 30) / 30.0

        return f


# ==========================================
# Learned opponent embedder (optional)
# ==========================================
class OpponentEmbedder(nn.Module):
    """
    Optional learned projection from hand-crafted features to a D-dimensional
    embedding space.

    This allows the model to learn which combinations of opponent features
    matter most for decision-making.

    Args:
        input_dim: Input feature dimension (default 16)
        output_dim: Output embedding dimension (default 32)
        hidden_dim: Hidden layer dimension (default 64)
    """

    def __init__(self, input_dim: int = OPPONENT_FEATURE_DIM,
                 output_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (B, 3, input_dim) tensor
        Returns:
            embeddings: (B, 3, output_dim) tensor
        """
        return self.net(features)


# ==========================================
# Opponent context fusion
# ==========================================
class OpponentContextFusion(nn.Module):
    """
    Fuses opponent context embeddings with main features.

    Takes:
        - main_features: (B, D_main) from the backbone
        - opponent_embeddings: (B, 3, D_opp) from OpponentEmbedder

    Returns:
        - fused: (B, D_main + D_opp) concatenated

    Alternative fusion strategies can be added here (attention, gating, etc.)
    """

    def __init__(self, strategy: str = "concat"):
        super().__init__()
        self.strategy = strategy
        if strategy not in ("concat", "mean_pool", "max_pool"):
            raise ValueError(f"Unknown fusion strategy: {strategy}")

    def forward(self, main_features: torch.Tensor,
                opponent_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            main_features: (B, D_main)
            opponent_embeddings: (B, 3, D_opp)
        Returns:
            fused: (B, D_main + D_fused)
        """
        if self.strategy == "concat":
            # Flatten opponent embeddings: (B, 3*D_opp)
            opp_flat = opponent_embeddings.view(opponent_embeddings.size(0), -1)
            return torch.cat([main_features, opp_flat], dim=-1)

        elif self.strategy == "mean_pool":
            # Mean over opponents: (B, D_opp)
            opp_pooled = opponent_embeddings.mean(dim=1)
            return torch.cat([main_features, opp_pooled], dim=-1)

        elif self.strategy == "max_pool":
            # Max over opponents: (B, D_opp)
            opp_pooled, _ = opponent_embeddings.max(dim=1)
            return torch.cat([main_features, opp_pooled], dim=-1)

        raise ValueError(f"Unknown strategy: {self.strategy}")


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing opponent modeling...")
    print("=" * 70)

    # Test 1: Feature extractor
    print("\n[1/4] Testing OpponentFeatureExtractor")
    extractor = OpponentFeatureExtractor()

    # Create mock opponent states
    opp_states = [
        OpponentState(seat=1),
        OpponentState(seat=2),
        OpponentState(seat=3),
    ]

    # Simulate some behavior
    from src.env.engine_bridge import ACT_RIICHI, ACT_PON, ACT_PASS

    opp_states[0].record_action(ACT_RIICHI)
    opp_states[0].record_action(ACT_PASS, is_safe=True, is_threatened=True)
    opp_states[0].record_hand_end(won=True, dealt_in=False, hand_value=8000, is_tsumo=True)

    opp_states[1].record_action(ACT_PON)
    opp_states[1].record_action(ACT_PASS, is_safe=False, is_threatened=True)
    opp_states[1].record_hand_end(won=False, dealt_in=True, hand_value=12000)

    opp_states[2].is_dealer = True
    opp_states[2].points = 35000.0

    features = extractor.extract(opp_states, self_seat=0, self_points=25000.0)
    print(f"  Features shape: {features.shape}")
    assert features.shape == (3, 16)

    print(f"  Opponent 0 (riichi player):")
    print(f"    is_riichi: {features[0, 0]}")
    print(f"    win_rate: {features[0, 5]:.2f}")
    print(f"    defense_score: {features[0, 3]:.2f}")

    print(f"  Opponent 1 (meld caller):")
    print(f"    num_melds: {features[1, 1]:.2f}")
    print(f"    deal_in_rate: {features[1, 6]:.2f}")

    print(f"  Opponent 2 (dealer):")
    print(f"    is_dealer: {features[2, 14]}")
    print(f"    points_relative: {features[2, 10]:.2f}")

    print("  ✅ Feature extraction works")

    # Test 2: Opponent embedder
    print("\n[2/4] Testing OpponentEmbedder")
    embedder = OpponentEmbedder(input_dim=16, output_dim=32)

    features_tensor = torch.tensor(features).unsqueeze(0)  # (1, 3, 16)
    embeddings = embedder(features_tensor)
    print(f"  Embeddings shape: {embeddings.shape}")
    assert embeddings.shape == (1, 3, 32)
    print("  ✅ Embedder works")

    # Test 3: Fusion
    print("\n[3/4] Testing OpponentContextFusion")
    main_features = torch.randn(2, 512)  # (B, 512)
    opponent_embeddings = torch.randn(2, 3, 32)  # (B, 3, 32)

    for strategy in ["concat", "mean_pool", "max_pool"]:
        fusion = OpponentContextFusion(strategy=strategy)
        fused = fusion(main_features, opponent_embeddings)
        print(f"  {strategy}: {fused.shape}")

    # Verify concat dimension
    concat_fusion = OpponentContextFusion("concat")
    fused = concat_fusion(main_features, opponent_embeddings)
    assert fused.shape == (2, 512 + 3 * 32)

    print("  ✅ All fusion strategies work")

    # Test 4: Parameter count
    print("\n[4/4] Parameter count")
    embedder = OpponentEmbedder(input_dim=16, output_dim=32, hidden_dim=64)
    total_params = sum(p.numel() for p in embedder.parameters())
    print(f"  OpponentEmbedder params: {total_params:,}")
    print(f"  (Small — ~2K params, negligible overhead)")

    print("\n" + "=" * 70)
    print("✅ All opponent modeling tests passed!")
    print("=" * 70)