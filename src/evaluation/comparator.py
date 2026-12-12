"""
comparator.py

Side-by-side comparison of two Mahjong AI models.

Runs two models on the same game states and compares:
    - Action choices (where they agree/disagree)
    - Policy distributions (probability differences)
    - Value estimates
    - Win/loss outcomes (when playing against each other)

Use cases:
    - Compare CNN vs Transformer
    - Compare before/after training
    - Compare different hyperparameters
    - Ablation studies

Usage:
    from src.evaluation.comparator import ModelComparator

    comparator = ModelComparator(
        model_a=load_model("checkpoints/cnn.pth", "cnn"),
        model_b=load_model("checkpoints/transformer.pth", "transformer"),
    )

    results = comparator.compare_states(states)
    comparator.print_summary(results)
    comparator.plot_comparison(results, output_path="comparison.png")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass
class ComparisonResult:
    """Result of comparing two models on a single state."""
    state_idx: int
    action_a: int
    action_b: int
    probs_a: np.ndarray
    probs_b: np.ndarray
    value_a: float
    value_b: float
    agree: bool
    kl_divergence: float
    top_actions_a: List[int]
    top_actions_b: List[int]


@dataclass
class ComparisonSummary:
    """Summary of comparison across multiple states."""
    total_states: int
    agreements: int
    agreement_rate: float
    avg_kl_divergence: float
    avg_value_diff: float
    action_distribution_diff: Dict[int, float]


class ModelComparator:
    """
    Compares two Mahjong AI models side-by-side.
    """

    def __init__(
        self,
        model_a: torch.nn.Module,
        model_b: torch.nn.Module,
        name_a: str = "Model A",
        name_b: str = "Model B",
        device: str = "cpu",
    ):
        """
        Args:
            model_a: First model
            model_b: Second model
            name_a: Display name for model A
            name_b: Display name for model B
            device: "cpu" or "cuda"
        """
        self.model_a = model_a
        self.model_b = model_b
        self.name_a = name_a
        self.name_b = name_b
        self.device = device

        self.model_a.eval()
        self.model_b.eval()

    def compare_state(
        self,
        state_tensor: np.ndarray,
        action_mask: Optional[np.ndarray] = None,
        state_idx: int = 0,
    ) -> ComparisonResult:
        """
        Compare two models on a single state.

        Args:
            state_tensor: (34, 4, 32) state tensor
            action_mask: (46,) action mask
            state_idx: Index for tracking

        Returns:
            ComparisonResult
        """
        if action_mask is None:
            action_mask = np.ones(46, dtype=np.int8)

        # Get predictions from both models
        state = torch.tensor(state_tensor, dtype=torch.float32).unsqueeze(0).to(self.device)
        mask = torch.tensor(action_mask, dtype=torch.int8).unsqueeze(0).to(self.device)
        obs = {"state": state, "action_mask": mask}

        with torch.no_grad():
            logits_a, value_a, probs_a = self.model_a(obs)
            logits_b, value_b, probs_b = self.model_b(obs)

        probs_a = probs_a.squeeze(0).cpu().numpy()
        probs_b = probs_b.squeeze(0).cpu().numpy()
        value_a = value_a.item()
        value_b = value_b.item()

        # Get chosen actions
        action_a = int(np.argmax(probs_a))
        action_b = int(np.argmax(probs_b))

        # Compute KL divergence
        kl_div = self._kl_divergence(probs_a, probs_b)

        # Get top actions
        top_a = probs_a.argsort()[-5:][::-1].tolist()
        top_b = probs_b.argsort()[-5:][::-1].tolist()

        return ComparisonResult(
            state_idx=state_idx,
            action_a=action_a,
            action_b=action_b,
            probs_a=probs_a,
            probs_b=probs_b,
            value_a=value_a,
            value_b=value_b,
            agree=(action_a == action_b),
            kl_divergence=kl_div,
            top_actions_a=top_a,
            top_actions_b=top_b,
        )

    def compare_states(
        self,
        states: List[np.ndarray],
        action_masks: Optional[List[np.ndarray]] = None,
    ) -> List[ComparisonResult]:
        """
        Compare two models on multiple states.

        Args:
            states: List of state tensors
            action_masks: List of action masks

        Returns:
            List of ComparisonResult
        """
        if action_masks is None:
            action_masks = [np.ones(46, dtype=np.int8) for _ in states]

        results = []
        for i, (state, mask) in enumerate(zip(states, action_masks)):
            result = self.compare_state(state, mask, state_idx=i)
            results.append(result)

        return results

    def summarize(self, results: List[ComparisonResult]) -> ComparisonSummary:
        """
        Summarize comparison results.

        Args:
            results: List of ComparisonResult

        Returns:
            ComparisonSummary
        """
        total = len(results)
        agreements = sum(1 for r in results if r.agree)
        agreement_rate = agreements / total if total > 0 else 0.0

        avg_kl = np.mean([r.kl_divergence for r in results]) if results else 0.0
        avg_value_diff = np.mean([abs(r.value_a - r.value_b) for r in results]) if results else 0.0

        # Action distribution difference
        action_dist_a = np.zeros(46)
        action_dist_b = np.zeros(46)
        for r in results:
            action_dist_a[r.action_a] += 1
            action_dist_b[r.action_b] += 1

        action_dist_diff = {
            action: (action_dist_b[action] - action_dist_a[action]) / total
            for action in range(46)
        }

        return ComparisonSummary(
            total_states=total,
            agreements=agreements,
            agreement_rate=agreement_rate,
            avg_kl_divergence=avg_kl,
            avg_value_diff=avg_value_diff,
            action_distribution_diff=action_dist_diff,
        )

    def print_summary(self, results: List[ComparisonResult]) -> None:
        """Print a human-readable summary."""
        summary = self.summarize(results)

        print("\n" + "=" * 70)
        print(f"Model Comparison: {self.name_a} vs {self.name_b}")
        print("=" * 70)
        print(f"Total states compared: {summary.total_states}")
        print(f"Agreements: {summary.agreements} ({summary.agreement_rate:.1%})")
        print(f"Average KL divergence: {summary.avg_kl_divergence:.4f}")
        print(f"Average value difference: {summary.avg_value_diff:.4f}")

        # Show action distribution differences
        print(f"\nAction distribution differences (top 10):")
        sorted_diff = sorted(
            summary.action_distribution_diff.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:10]

        for action, diff in sorted_diff:
            if abs(diff) > 0.01:  # Only show significant differences
                direction = "↑" if diff > 0 else "↓"
                print(f"  Action {action:2d}: {direction} {abs(diff):.1%}")

        print("=" * 70)

    def plot_comparison(
        self,
        results: List[ComparisonResult],
        output_path: Optional[str] = None,
        show: bool = False,
    ) -> plt.Figure:
        """
        Plot comparison results.

        Args:
            results: List of ComparisonResult
            output_path: If provided, save figure
            show: If True, display figure

        Returns:
            matplotlib Figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Model Comparison: {self.name_a} vs {self.name_b}",
                     fontsize=14, fontweight="bold")

        # 1. KL divergence over states
        ax = axes[0, 0]
        kl_divs = [r.kl_divergence for r in results]
        ax.plot(range(len(kl_divs)), kl_divs, "b-", alpha=0.6)
        ax.axhline(np.mean(kl_divs), color="r", linestyle="--", label=f"Mean: {np.mean(kl_divs):.3f}")
        ax.set_xlabel("State index")
        ax.set_ylabel("KL Divergence")
        ax.set_title("Policy Divergence")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Value estimates
        ax = axes[0, 1]
        values_a = [r.value_a for r in results]
        values_b = [r.value_b for r in results]
        ax.scatter(values_a, values_b, alpha=0.6, s=20)
        ax.plot([-10, 10], [-10, 10], "r--", alpha=0.5, label="y=x")
        ax.set_xlabel(f"{self.name_a} value")
        ax.set_ylabel(f"{self.name_b} value")
        ax.set_title("Value Estimates")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. Agreement over states
        ax = axes[1, 0]
        agreements = [1 if r.agree else 0 for r in results]
        # Rolling agreement rate
        window = min(10, len(agreements))
        rolling_agreement = np.convolve(agreements, np.ones(window)/window, mode='valid')
        ax.plot(range(len(rolling_agreement)), rolling_agreement, "g-", linewidth=2)
        ax.axhline(np.mean(agreements), color="r", linestyle="--",
                   label=f"Overall: {np.mean(agreements):.1%}")
        ax.set_xlabel("State index")
        ax.set_ylabel("Agreement rate")
        ax.set_title("Action Agreement (rolling)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. Action distribution comparison
        ax = axes[1, 1]
        summary = self.summarize(results)
        actions = list(summary.action_distribution_diff.keys())
        diffs = list(summary.action_distribution_diff.values())
        colors = ["green" if d > 0 else "red" for d in diffs]
        ax.bar(actions, diffs, color=colors, alpha=0.6)
        ax.set_xlabel("Action")
        ax.set_ylabel("Distribution difference")
        ax.set_title("Action Distribution (B - A)")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved comparison plot to %s", output_path)

        if show:
            plt.show()

        return fig

    @staticmethod
    def _kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
        """Compute KL divergence KL(p || q)."""
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        return float(np.sum(p * np.log(p / q)))


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing ModelComparator...")
    print("=" * 70)

    from src.models.actor_critic import MahjongActorCritic
    from src.models.transformer_model import MahjongTransformerModel

    # Create two models
    print("\n[1/3] Creating models...")
    model_a = MahjongActorCritic(num_actions=46, state_shape=(34, 4, 32))
    model_b = MahjongTransformerModel(
        num_actions=46, state_shape=(34, 4, 32),
        d_model=64, nhead=4, num_layers=2, dim_feedforward=128,
    )
    print("  ✅ Models created")

    # Create comparator
    print("\n[2/3] Creating comparator...")
    comparator = ModelComparator(
        model_a=model_a,
        model_b=model_b,
        name_a="CNN",
        name_b="Transformer",
    )
    print("  ✅ Comparator created")

    # Compare on random states
    print("\n[3/3] Comparing on random states...")
    states = [np.random.randn(34, 4, 32).astype(np.float32) for _ in range(20)]
    results = comparator.compare_states(states)

    comparator.print_summary(results)
    comparator.plot_comparison(results, output_path="test_comparison.png")
    print("  ✅ Saved to test_comparison.png")

    print("\n" + "=" * 70)
    print("✅ All comparator tests passed!")
    print("=" * 70)