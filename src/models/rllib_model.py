"""
rllib_model.py

Ray RLlib wrapper supporting BOTH Conv2D and Transformer architectures,
with optional opponent modeling.

Supports 34 x 4 x 32 state tensors (with belief tracking channels).

Select via config:
    model_config["custom_model_config"]["model_type"] = "cnn" | "transformer"
    model_config["custom_model_config"]["enable_opponent_modeling"] = True | False
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override
from ray.rllib.utils.typing import TensorType
from ray.rllib.utils.framework import try_import_torch

torch, _ = try_import_torch()

from .actor_critic import MahjongActorCritic
from .transformer_model import MahjongTransformerModel

logger = logging.getLogger(__name__)


class MahjongRLlibModel(TorchModelV2, nn.Module):
    """
    RLlib wrapper supporting multiple architectures and optional opponent modeling.
    """

    def __init__(
        self,
        obs_space,
        action_space,
        num_outputs: int,
        model_config: Dict[str, Any],
        name: str,
    ):
        TorchModelV2.__init__(
            self, obs_space, action_space, num_outputs, model_config, name
        )
        nn.Module.__init__(self)

        custom_config = model_config.get("custom_model_config", {})
        self.state_shape = tuple(custom_config.get("state_shape", (34, 4, 32)))
        self.pretrained_weights_path = custom_config.get("pretrained_weights", None)
        self.model_type = custom_config.get("model_type", "cnn")
        self.enable_opponent_modeling = custom_config.get("enable_opponent_modeling", False)

        opponent_embed_dim = custom_config.get("opponent_embed_dim", 32)
        fusion_strategy = custom_config.get("opponent_fusion_strategy", "concat")

        if self.model_type == "transformer":
            logger.info("🤖 Using TRANSFORMER architecture")
            self.backbone = MahjongTransformerModel(
                num_actions=num_outputs,
                state_shape=self.state_shape,
                d_model=custom_config.get("transformer_d_model", 256),
                nhead=custom_config.get("transformer_nhead", 8),
                num_layers=custom_config.get("transformer_num_layers", 4),
                dim_feedforward=custom_config.get("transformer_dim_feedforward", 1024),
                dropout=custom_config.get("transformer_dropout", 0.1),
                enable_opponent_modeling=self.enable_opponent_modeling,
                opponent_embed_dim=opponent_embed_dim,
                fusion_strategy=fusion_strategy,
            )
        elif self.model_type == "cnn":
            logger.info("🧠 Using CNN architecture")
            self.backbone = MahjongActorCritic(
                num_actions=num_outputs,
                state_shape=self.state_shape,
                enable_opponent_modeling=self.enable_opponent_modeling,
                opponent_embed_dim=opponent_embed_dim,
                fusion_strategy=fusion_strategy,
            )
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        if self.enable_opponent_modeling:
            logger.info(
                "Opponent modeling enabled (embed_dim=%d, fusion=%s)",
                opponent_embed_dim, fusion_strategy,
            )

        if self.pretrained_weights_path:
            self._load_pretrained_weights(self.pretrained_weights_path)

    def _load_pretrained_weights(self, path: str) -> None:
        try:
            state_dict = torch.load(path, map_location="cpu")
            missing, unexpected = self.backbone.load_state_dict(state_dict, strict=False)
            if missing:
                logger.info("[%s] %d keys initialized randomly", self.model_type, len(missing))
            if unexpected:
                logger.warning("[%s] %d unexpected keys ignored", self.model_type, len(unexpected))
            logger.info("🚀 Loaded BC weights from %s", path)
        except FileNotFoundError:
            logger.warning("Pretrained weights not found: %s", path)
        except Exception as e:
            logger.error("Error loading weights: %s", e)

    @override(TorchModelV2)
    def forward(
        self,
        input_dict: Dict[str, TensorType],
        state: List[TensorType],
        seq_lens: TensorType,
    ):
        obs = input_dict["obs"]
        masked_logits, value, _ = self.backbone(obs)
        self._value_out = value
        return masked_logits, state

    @override(TorchModelV2)
    def value_function(self) -> TensorType:
        assert self._value_out is not None, "Must call forward first!"
        return self._value_out


# ==========================================
# Standalone Test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("🧪 Testing MahjongRLlibModel...")

    from gymnasium.spaces import Box, Discrete
    import numpy as np

    mock_obs_space = Box(low=0, high=1, shape=(34, 4, 32), dtype=np.float32)
    mock_action_space = Discrete(46)

    configs = [
        {"model_type": "cnn", "enable_opponent_modeling": False},
        {"model_type": "cnn", "enable_opponent_modeling": True},
        {"model_type": "transformer", "enable_opponent_modeling": False,
         "transformer_d_model": 64, "transformer_num_layers": 2,
         "transformer_nhead": 4, "transformer_dim_feedforward": 128},
        {"model_type": "transformer", "enable_opponent_modeling": True,
         "transformer_d_model": 64, "transformer_num_layers": 2,
         "transformer_nhead": 4, "transformer_dim_feedforward": 128},
    ]

    for cfg in configs:
        print(f"\n{'='*60}")
        print(f"Testing: {cfg['model_type'].upper()} + "
              f"opponent_modeling={cfg['enable_opponent_modeling']}")
        print('='*60)

        model = MahjongRLlibModel(
            obs_space=mock_obs_space,
            action_space=mock_action_space,
            num_outputs=46,
            model_config={"custom_model_config": cfg},
            name=f"test_{cfg['model_type']}_{cfg['enable_opponent_modeling']}",
        )

        obs = {
            "state": torch.randn(2, 34, 4, 32),
            "action_mask": torch.ones(2, 46, dtype=torch.int8),
        }
        if cfg["enable_opponent_modeling"]:
            obs["opponent_context"] = torch.randn(2, 3, 16)

        input_dict = {"obs": obs}
        with torch.no_grad():
            masked_logits, _ = model(input_dict, state=[], seq_lens=torch.tensor([1]))
            values = model.value_function()

        probs = F.softmax(masked_logits, dim=-1)
        print(f"   ✅ Forward pass OK. Probs sum: {probs[0].sum().item():.4f}")

    print("\n✅ All architecture combinations work!")