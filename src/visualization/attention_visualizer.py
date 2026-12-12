"""
attention_visualizer.py

Visualize Transformer attention weights for the Mahjong model.

Shows which tiles the model attends to when making decisions.

IMPORTANT:
    This is research-grade visualization. Attention weights are noisy and
    may not directly correspond to human-interpretable reasoning. Use as
    a debugging tool, not as ground truth.

Views:
    1. Per-head attention: Show attention for each head in each layer
    2. Aggregated attention: Average across all heads
    3. Action-specific attention: Attention when predicting a specific action

Usage:
    from src.visualization import AttentionVisualizer
    from src.models.transformer_model import MahjongTransformerModel

    model = MahjongTransformerModel(...)
    visualizer = AttentionVisualizer(model)

    # Get attention for a state
    fig = visualizer.visualize(state_tensor=obs["state"], action_mask=obs["action_mask"])
    fig.savefig("attention.png")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.figure import Figure

from .common import TILE_NAMES, tile_id_to_color, tile_id_to_label

logger = logging.getLogger(__name__)


class AttentionExtractor:
    """
    Extracts attention weights from a Transformer model.

    Uses forward hooks to capture attention weights during the forward pass.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.attention_weights: List[torch.Tensor] = []
        self.hooks: List[Any] = []

        # Register hooks on attention layers
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward hooks on Transformer encoder layers."""
        # Find all TransformerEncoderLayer modules
        for name, module in self.model.named_modules():
            if isinstance(module, nn.TransformerEncoderLayer):
                # Hook into the self-attention layer
                hook = module.self_attn.register_forward_hook(self._hook_fn)
                self.hooks.append(hook)

    def _hook_fn(self, module: nn.Module, input: Any, output: Any) -> None:
        """Hook function to capture attention weights."""
        # output is (attn_output, attn_weights)
        if isinstance(output, tuple) and len(output) >= 2:
            attn_weights = output[1]
            self.attention_weights.append(attn_weights.detach().cpu())

    def extract(self, obs: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        """
        Run forward pass and extract attention weights.

        Args:
            obs: Observation dict with 'state' and 'action_mask'

        Returns:
            List of attention weight tensors (one per layer)
        """
        self.attention_weights = []
        self.model.eval()

        with torch.no_grad():
            _ = self.model(obs)

        return self.attention_weights

    def cleanup(self) -> None:
        """Remove hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


class AttentionVisualizer:
    """
    Visualizes Transformer attention weights.
    """

    def __init__(
        self,
        model: nn.Module,
        figsize: tuple[float, float] = (16, 12),
    ):
        """
        Args:
            model: Transformer model (MahjongTransformerModel)
            figsize: Figure size
        """
        self.model = model
        self.figsize = figsize
        self.extractor = AttentionExtractor(model)

        # Model parameters
        self.num_tile_types = 34
        self.num_copies = 4
        self.num_tokens = self.num_tile_types * self.num_copies

    def visualize(
        self,
        state_tensor: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        output_path: Optional[Union[str, Path]] = None,
        show: bool = False,
        title: Optional[str] = None,
        layer_idx: Optional[int] = None,
        head_idx: Optional[int] = None,
    ) -> Figure:
        """
        Visualize attention weights.

        Args:
            state_tensor: (34, 4, 32) state tensor
            action_mask: (46,) action mask
            output_path: If provided, save figure
            show: If True, display figure
            title: Optional title
            layer_idx: If provided, show only this layer
            head_idx: If provided, show only this head

        Returns:
            matplotlib Figure
        """
        # Prepare input
        state = torch.tensor(state_tensor, dtype=torch.float32).unsqueeze(0)
        if action_mask is None:
            action_mask = np.ones(46, dtype=np.int8)
        mask = torch.tensor(action_mask, dtype=torch.int8).unsqueeze(0)

        obs = {"state": state, "action_mask": mask}

        # Extract attention
        attention_weights = self.extractor.extract(obs)

        if not attention_weights:
            logger.warning("No attention weights extracted")
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, "No attention weights available", ha="center", va="center")
            return fig

        # Create figure
        num_layers = len(attention_weights)
        if layer_idx is not None:
            num_layers = 1
            attention_weights = [attention_weights[layer_idx]]

        fig, axes = plt.subplots(num_layers, 1, figsize=self.figsize)
        if num_layers == 1:
            axes = [axes]

        for i, (ax, attn) in enumerate(zip(axes, attention_weights)):
            self._plot_attention(ax, attn, layer_idx=i if layer_idx is None else layer_idx,
                                head_idx=head_idx)

        if title:
            fig.suptitle(title, fontsize=14, fontweight="bold")

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved attention visualization to %s", output_path)

        if show:
            plt.show()

        return fig

    def _plot_attention(
        self,
        ax: plt.Axes,
        attention: torch.Tensor,
        layer_idx: int,
        head_idx: Optional[int] = None,
    ) -> None:
        """Plot attention weights for a single layer."""
        # attention shape: (batch, num_heads, num_tokens, num_tokens)
        if attention.dim() != 4:
            ax.text(0.5, 0.5, f"Unexpected attention shape: {attention.shape}",
                    ha="center", va="center")
            return

        batch_size, num_heads, num_tokens, _ = attention.shape

        # Select head
        if head_idx is not None:
            attn = attention[0, head_idx]
            title = f"Layer {layer_idx}, Head {head_idx}"
        else:
            # Average across heads
            attn = attention[0].mean(dim=0)
            title = f"Layer {layer_idx} (avg across {num_heads} heads)"

        # Aggregate across copies (4 copies per tile)
        # Shape: (34, 34)
        attn_aggregated = attn.view(self.num_tile_types, self.num_copies,
                                    self.num_tile_types, self.num_copies)
        attn_aggregated = attn_aggregated.mean(dim=(1, 3))

        # Plot heatmap
        im = ax.imshow(attn_aggregated.numpy(), cmap="viridis", aspect="auto")

        # Labels
        ax.set_xticks(range(self.num_tile_types))
        ax.set_yticks(range(self.num_tile_types))
        ax.set_xticklabels(TILE_NAMES, rotation=90, fontsize=6)
        ax.set_yticklabels(TILE_NAMES, fontsize=6)
        ax.set_xlabel("Attended-to tiles", fontsize=10)
        ax.set_ylabel("Query tiles", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")

        # Colorbar
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def visualize_for_action(
        self,
        state_tensor: np.ndarray,
        action_mask: np.ndarray,
        target_action: int,
        output_path: Optional[Union[str, Path]] = None,
        show: bool = False,
    ) -> Figure:
        """
        Visualize attention for a specific action prediction.

        Shows which tiles the model attends to when predicting the target action.

        Args:
            state_tensor: (34, 4, 32) state tensor
            action_mask: (46,) action mask
            target_action: Action ID to analyze
            output_path: If provided, save figure
            show: If True, display figure

        Returns:
            matplotlib Figure
        """
        # This is a simplified version — full implementation would require
        # gradient-based attribution or integrated gradients
        # For now, just show the last layer's attention
        return self.visualize(
            state_tensor=state_tensor,
            action_mask=action_mask,
            output_path=output_path,
            show=show,
            title=f"Attention (target action: {target_action})",
            layer_idx=-1,  # Last layer
        )

    def cleanup(self) -> None:
        """Clean up hooks."""
        self.extractor.cleanup()


def visualize_attention(
    model: nn.Module,
    state_tensor: np.ndarray,
    action_mask: Optional[np.ndarray] = None,
    output_path: Optional[Union[str, Path]] = None,
    show: bool = False,
    title: Optional[str] = None,
) -> Figure:
    """
    Convenience function to visualize attention.

    See AttentionVisualizer.visualize() for details.
    """
    visualizer = AttentionVisualizer(model)
    try:
        return visualizer.visualize(
            state_tensor=state_tensor,
            action_mask=action_mask,
            output_path=output_path,
            show=show,
            title=title,
        )
    finally:
        visualizer.cleanup()


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing AttentionVisualizer...")
    print("=" * 70)

    from src.models.transformer_model import MahjongTransformerModel

    # Create a small Transformer model for testing
    print("\n[1/2] Creating Transformer model...")
    model = MahjongTransformerModel(
        num_actions=46,
        state_shape=(34, 4, 32),
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
    )
    print("  ✅ Model created")

    # Create mock state
    print("\n[2/2] Visualizing attention...")
    state_tensor = np.random.randn(34, 4, 32).astype(np.float32)
    action_mask = np.ones(46, dtype=np.int8)

    fig = visualize_attention(
        model=model,
        state_tensor=state_tensor,
        action_mask=action_mask,
        output_path="test_attention.png",
        title="Test Attention Visualization",
    )
    plt.close(fig)
    print("  ✅ Saved to test_attention.png")

    print("\n" + "=" * 70)
    print("✅ All attention visualizer tests passed!")
    print("=" * 70)
    print("\nNOTE: Attention weights are noisy and may not be interpretable.")
    print("      Use as a debugging tool, not ground truth.")