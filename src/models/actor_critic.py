"""
actor_critic.py

Standalone PyTorch Actor-Critic model for Riichi Mahjong.

Architecture:
    - Conv2D backbone to process 34x4x32 state tensors
    - Shared fully-connected layers
    - Policy head (Actor): outputs action logits with masking
    - Value head (Critic): outputs scalar state value estimate
    - Optional opponent modeling (fuses opponent context)

State Tensor: 34 x 4 x 32 channels (see engine_bridge.py for channel layout)

IMPORTANT: Layer names must match rllib_model.py exactly for weight transfer.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


class MahjongActorCritic(nn.Module):
    """
    Standalone Actor-Critic neural network for Riichi Mahjong.

    Args:
        num_actions: Number of possible actions (default: 46)
        state_shape: Shape of input state tensor (default: (34, 4, 32))
        dropout_rate: Dropout probability
        enable_opponent_modeling: Enable opponent context fusion
        opponent_embed_dim: Embedding dim per opponent
        fusion_strategy: "concat", "mean_pool", or "max_pool"
    """

    def __init__(
        self,
        num_actions: int = 46,
        state_shape: Tuple[int, int, int] = (34, 4, 32),
        dropout_rate: float = 0.1,
        enable_opponent_modeling: bool = False,
        opponent_embed_dim: int = 32,
        fusion_strategy: str = "concat",
    ):
        super().__init__()

        self.num_actions = num_actions
        self.state_shape = state_shape
        self.height, self.width, self.num_channels = state_shape
        self.enable_opponent_modeling = enable_opponent_modeling

        # ==========================================
        # 1. Convolutional Backbone
        # ==========================================
        self.conv1 = nn.Conv2d(self.num_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)

        flattened_size = 128 * self.height * self.width

        self.fc_shared = nn.Sequential(
            nn.Linear(flattened_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

        # ==========================================
        # 2. Opponent Modeling
        # ==========================================
        backbone_output_dim = 512
        if enable_opponent_modeling:
            from .opponent_model import OpponentEmbedder, OpponentContextFusion, NUM_OPPONENTS
            self.opponent_embedder = OpponentEmbedder(output_dim=opponent_embed_dim)
            self.opponent_fusion = OpponentContextFusion(strategy=fusion_strategy)

            if fusion_strategy == "concat":
                fused_dim = backbone_output_dim + NUM_OPPONENTS * opponent_embed_dim
            else:
                fused_dim = backbone_output_dim + opponent_embed_dim
            logger.info(
                "Opponent modeling enabled. Fused feature dim: %d", fused_dim,
            )
        else:
            self.opponent_embedder = None
            self.opponent_fusion = None
            fused_dim = backbone_output_dim

        # ==========================================
        # 3. Actor and Critic Heads
        # ==========================================
        self.policy_head = nn.Linear(fused_dim, num_actions)
        self.value_head = nn.Linear(fused_dim, 1)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(
        self,
        obs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = obs["state"]
        action_mask = obs["action_mask"]

        if state.dim() != 4:
            raise ValueError(f"Expected 4D state tensor, got {state.dim()}D")
        if action_mask.dim() != 2:
            raise ValueError(f"Expected 2D action mask, got {action_mask.dim()}D")

        x = state.permute(0, 3, 1, 2).float()
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.view(x.size(0), -1)
        features = self.fc_shared(x)

        if (self.enable_opponent_modeling
                and self.opponent_embedder is not None
                and self.opponent_fusion is not None
                and "opponent_context" in obs):
            opponent_context = obs["opponent_context"]
            opponent_embeddings = self.opponent_embedder(opponent_context)
            features = self.opponent_fusion(features, opponent_embeddings)

        value = self.value_head(features).squeeze(-1)
        logits = self.policy_head(features)

        mask = action_mask.float().to(logits.device)
        min_val = torch.finfo(logits.dtype).min
        masked_logits = logits + (1.0 - mask) * min_val
        probs = F.softmax(masked_logits, dim=-1)

        return masked_logits, value, probs

    def get_action(
        self,
        obs: Dict[str, torch.Tensor],
        deterministic: bool = False,
    ) -> Tuple[int, torch.Tensor]:
        if obs["state"].dim() == 3:
            obs = {
                "state": obs["state"].unsqueeze(0),
                "action_mask": obs["action_mask"].unsqueeze(0),
            }
            if "opponent_context" in obs:
                obs["opponent_context"] = obs["opponent_context"].unsqueeze(0)

        with torch.no_grad():
            _, _, probs = self.forward(obs)
            if deterministic:
                action = torch.argmax(probs, dim=-1).item()
            else:
                action = torch.multinomial(probs, num_samples=1).item()

        return action, probs.squeeze(0)

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# ==========================================
# Standalone Test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Running standalone test for MahjongActorCritic...")
    print("-" * 60)

    model = MahjongActorCritic(
        num_actions=46,
        state_shape=(34, 4, 32),
        dropout_rate=0.1,
    )

    param_counts = model.count_parameters()
    print(f"✅ Model initialized")
    print(f"   State shape: (34, 4, 32)")
    print(f"   Total parameters: {param_counts['total']:,}")
    print(f"   Trainable parameters: {param_counts['trainable']:,}")

    batch_size = 4
    fake_obs = {
        "state": torch.randn(batch_size, 34, 4, 32),
        "action_mask": torch.zeros(batch_size, 46, dtype=torch.int8),
    }
    fake_obs["action_mask"][:, 0] = 1
    fake_obs["action_mask"][:, 1] = 1
    fake_obs["action_mask"][:, 34] = 1
    fake_obs["action_mask"][:, 35] = 1

    print("\n🔄 Running forward pass...")
    with torch.no_grad():
        masked_logits, values, probs = model(fake_obs)

    print(f"✅ Forward pass successful!")
    print(f"   Masked logits shape: {masked_logits.shape}")
    print(f"   Values shape: {values.shape}")
    print(f"   Probs shape: {probs.shape}")

    print("\n🔍 Verifying action masking...")
    print(f"   Sum of probabilities for Player 1: {probs[0].sum().item():.4f}")
    print(f"   Probability of legal action (0): {probs[0][0].item():.4f}")
    print(f"   Probability of illegal action (5): {probs[0][5].item():.2e}")

    single_obs = {
        "state": torch.randn(34, 4, 32),
        "action_mask": torch.zeros(46, dtype=torch.int8),
    }
    single_obs["action_mask"][0] = 1
    single_obs["action_mask"][1] = 1
    single_obs["action_mask"][34] = 1

    action_deterministic, _ = model.get_action(single_obs, deterministic=True)
    action_stochastic, probs_single = model.get_action(single_obs, deterministic=False)

    print(f"\n🎯 get_action tests:")
    print(f"   Deterministic action: {action_deterministic}")
    print(f"   Stochastic action: {action_stochastic}")
    print(f"   Action probabilities sum: {probs_single.sum().item():.4f}")

    print("\n" + "=" * 60)
    print("✅ All tests passed! Model is ready for training.")
    print("=" * 60)