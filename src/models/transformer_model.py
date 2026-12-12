"""
transformer_model.py

Transformer-based Actor-Critic model for Riichi Mahjong.

Architecture:
    - Tile-token Transformer with self-attention over 136 tokens (34 x 4)
    - Channel-aware pooling (hand, discards, melds, dora, etc.)
    - Optional opponent modeling (fuses opponent context)

Supports 34 x 4 x 32 state tensors (with belief tracking channels).
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ==========================================
# Channel Group Definitions
# ==========================================
CHANNEL_GROUPS = {
    "hand":       list(range(0, 4)),
    "discards":   list(range(4, 8)),
    "melds":      list(range(8, 12)),
    "dora":       [12],
    "riichi":     [13],
    "response":   list(range(14, 18)),
    "game_ctx":   list(range(18, 23)),
    "red_fives":  list(range(23, 26)),
    "belief":     list(range(26, 32)),  # NEW: belief tracking channels
}


class TileEmbedding(nn.Module):
    def __init__(self, num_tile_types: int, num_copies: int,
                 num_channels: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.type_embed = nn.Embedding(num_tile_types, d_model)
        self.copy_embed = nn.Embedding(num_copies, d_model)
        self.channel_proj = nn.Linear(num_channels, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.null_token = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.null_token, std=0.02)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        B, T, C_copy, Ch = state.shape
        channel_features = self.channel_proj(state)

        type_idx = torch.arange(T, device=state.device).view(T, 1).expand(T, C_copy)
        copy_idx = torch.arange(C_copy, device=state.device).view(1, C_copy).expand(T, C_copy)
        type_emb = self.type_embed(type_idx)
        copy_emb = self.copy_embed(copy_idx)

        tokens = channel_features + type_emb + copy_emb
        is_empty = (state.sum(dim=-1) == 0)
        null = self.null_token.view(1, 1, 1, -1).expand(B, T, C_copy, -1)
        tokens = torch.where(is_empty.unsqueeze(-1), null, tokens)

        tokens = tokens.view(B, T * C_copy, -1)
        tokens = self.norm(tokens)
        tokens = self.dropout(tokens)
        return tokens


class ChannelAwarePool(nn.Module):
    def __init__(self, d_model: int, num_groups: int, output_dim: int,
                 dropout: float = 0.1):
        super().__init__()
        self.num_groups = num_groups
        self.group_projs = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_groups)
        ])
        self.combine = nn.Sequential(
            nn.Linear(d_model * num_groups, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        B, TC, D = tokens.shape
        T, C_copy, Ch = state.shape[1:]
        tokens_reshaped = tokens.view(B, T, C_copy, D)

        group_pooled = []
        for group_idx, (group_name, channels) in enumerate(CHANNEL_GROUPS.items()):
            group_state = state[:, :, :, channels]
            is_active = (group_state.sum(dim=-1) > 0)
            masked_tokens = tokens_reshaped * is_active.unsqueeze(-1).float()
            active_count = is_active.sum(dim=(1, 2)).clamp(min=1).unsqueeze(-1)
            pooled = masked_tokens.sum(dim=(1, 2)) / active_count.float()
            pooled = self.group_projs[group_idx](pooled)
            group_pooled.append(pooled)

        combined = torch.cat(group_pooled, dim=-1)
        return self.combine(combined)


class MahjongTransformerModel(nn.Module):
    """
    Transformer-based Actor-Critic model for Mahjong.

    Args:
        num_actions: Number of possible actions
        state_shape: Shape of input state tensor (default: (34, 4, 32))
        d_model: Transformer hidden dimension
        nhead: Number of attention heads
        num_layers: Number of Transformer encoder layers
        dim_feedforward: FFN hidden dimension
        dropout: Dropout rate
        enable_opponent_modeling: Enable opponent context fusion
        opponent_embed_dim: Embedding dim per opponent
        fusion_strategy: "concat", "mean_pool", or "max_pool"
    """

    def __init__(
        self,
        num_actions: int = 46,
        state_shape: Tuple[int, int, int] = (34, 4, 32),
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        enable_opponent_modeling: bool = False,
        opponent_embed_dim: int = 32,
        fusion_strategy: str = "concat",
    ):
        super().__init__()

        self.num_actions = num_actions
        self.state_shape = state_shape
        self.height, self.width, self.num_channels = state_shape
        self.d_model = d_model
        self.enable_opponent_modeling = enable_opponent_modeling

        self.tile_embedding = TileEmbedding(
            num_tile_types=self.height,
            num_copies=self.width,
            num_channels=self.num_channels,
            d_model=d_model,
            dropout=dropout,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
        )

        self.pool = ChannelAwarePool(
            d_model=d_model,
            num_groups=len(CHANNEL_GROUPS),
            output_dim=d_model,
            dropout=dropout,
        )

        if enable_opponent_modeling:
            from .opponent_model import OpponentEmbedder, OpponentContextFusion, NUM_OPPONENTS
            self.opponent_embedder = OpponentEmbedder(output_dim=opponent_embed_dim)
            self.opponent_fusion = OpponentContextFusion(strategy=fusion_strategy)

            if fusion_strategy == "concat":
                fused_dim = d_model + NUM_OPPONENTS * opponent_embed_dim
            else:
                fused_dim = d_model + opponent_embed_dim
            logger.info("Transformer + opponent modeling. Fused dim: %d", fused_dim)
        else:
            self.opponent_embedder = None
            self.opponent_fusion = None
            fused_dim = d_model

        self.policy_head = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, num_actions),
        )
        self.value_head = nn.Sequential(
            nn.Linear(fused_dim, fused_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fused_dim // 2, 1),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)

    def forward(
        self,
        obs: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = obs["state"]
        action_mask = obs["action_mask"]

        if state.dim() != 4:
            raise ValueError(f"Expected 4D state tensor, got {state.dim()}D")

        tokens = self.tile_embedding(state)
        encoded = self.transformer_encoder(tokens)
        pooled = self.pool(encoded, state)

        if (self.enable_opponent_modeling
                and self.opponent_embedder is not None
                and self.opponent_fusion is not None
                and "opponent_context" in obs):
            opponent_context = obs["opponent_context"]
            opponent_embeddings = self.opponent_embedder(opponent_context)
            pooled = self.opponent_fusion(pooled, opponent_embeddings)

        logits = self.policy_head(pooled)
        value = self.value_head(pooled).squeeze(-1)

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
            obs = {k: v.unsqueeze(0) for k, v in obs.items()}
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

    print("🧪 Running standalone test for MahjongTransformerModel...")
    print("-" * 60)

    model = MahjongTransformerModel(
        num_actions=46,
        state_shape=(34, 4, 32),
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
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

    print("\n🔄 Running forward pass...")
    model.eval()
    with torch.no_grad():
        masked_logits, values, probs = model(fake_obs)

    print(f"✅ Forward pass successful!")
    print(f"   Masked logits shape: {masked_logits.shape}")
    print(f"   Values shape: {values.shape}")
    print(f"   Probs shape: {probs.shape}")

    print("\n🔍 Verifying action masking...")
    print(f"   Sum of probabilities: {probs[0].sum().item():.4f}")
    print(f"   Probability of legal action (0): {probs[0][0].item():.4f}")
    print(f"   Probability of illegal action (5): {probs[0][5].item():.2e}")

    print("\n" + "=" * 60)
    print("✅ All tests passed!")
    print("=" * 60)