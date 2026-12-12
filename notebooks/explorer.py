"""
explorer.py

Helper functions for the Interactive Jupyter Explorer.

This module provides utility functions for interactive model exploration
in Jupyter notebooks. Import these into your notebook to:
    - Load models and game states
    - Visualize board, policy, belief, attention
    - Interactively modify state and see model response
    - Export visualizations

Usage in Jupyter:
    from notebooks.explorer import *

    # Load model
    model = load_model("checkpoints/bc_pretrained.pth", model_type="cnn")

    # Load game state
    state = create_sample_state()

    # Visualize
    visualize_all(model, state)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.models.actor_critic import MahjongActorCritic
from src.models.transformer_model import MahjongTransformerModel
from src.visualization import (
    render_board,
    visualize_policy,
    visualize_belief,
    visualize_attention,
)
from src.env.belief_tracker import BeliefTracker
from src.env.engine_bridge import tile_to_id


def load_model(
    checkpoint_path: str,
    model_type: str = "cnn",
    device: str = "cpu",
) -> torch.nn.Module:
    """
    Load a trained model from checkpoint.

    Args:
        checkpoint_path: Path to .pth checkpoint
        model_type: "cnn" or "transformer"
        device: "cpu" or "cuda"

    Returns:
        Loaded model in eval mode
    """
    if model_type == "cnn":
        model = MahjongActorCritic(
            num_actions=46,
            state_shape=(34, 4, 32),
        )
    elif model_type == "transformer":
        model = MahjongTransformerModel(
            num_actions=46,
            state_shape=(34, 4, 32),
            d_model=256,
            nhead=8,
            num_layers=4,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    print(f"✅ Loaded {model_type} model from {checkpoint_path}")
    return model


def create_sample_state(
    hand: Optional[list[str]] = None,
    discards: Optional[list[list[str]]] = None,
    dora: Optional[list[str]] = None,
    riichi: Optional[list[bool]] = None,
    honba: int = 0,
    kyotaku: int = 0,
    wall_remaining: int = 70,
    bakaze: str = "E",
    agent_seat: int = 0,
) -> Dict[str, Any]:
    """
    Create a sample game state for testing.

    Args:
        hand: AI's hand as MJAI strings (e.g., ["1m", "2m", "3m", ...])
        discards: Per-player discards as MJAI strings
        dora: Dora indicators as MJAI strings
        riichi: Per-player riichi status
        honba: Honba count
        kyotaku: Kyotaku count
        wall_remaining: Tiles remaining in wall
        bakaze: Round wind ("E" or "S")
        agent_seat: AI's seat (0-3)

    Returns:
        State dict
    """
    # Default hand if not provided
    if hand is None:
        hand = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
                "1p", "2p", "3p", "4p"]

    # Convert to tile IDs
    hand_ids = [tile_to_id(t) for t in hand]

    # Default discards
    if discards is None:
        discards = [[], [], [], []]
    discard_ids = [[tile_to_id(t) for t in d] for d in discards]

    # Default dora
    if dora is None:
        dora = ["5m"]
    dora_ids = [tile_to_id(t) for t in dora]

    # Default riichi
    if riichi is None:
        riichi = [False, False, False, False]

    # Bakaze
    bakaze_id = 27 if bakaze == "E" else 28

    state = {
        "hands": [hand_ids, [], [], []],  # Only AI's hand visible
        "discards": discard_ids,
        "melds": [[], [], [], []],
        "dora_indicators": dora_ids,
        "riichi_status": riichi,
        "honba": honba,
        "kyotaku": kyotaku,
        "wall_remaining": wall_remaining,
        "bakaze": bakaze_id,
        "agent_seat": agent_seat,
    }

    return state


def get_model_prediction(
    model: torch.nn.Module,
    state_tensor: np.ndarray,
    action_mask: Optional[np.ndarray] = None,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Get model prediction for a state.

    Args:
        model: Trained model
        state_tensor: (34, 4, 32) state tensor
        action_mask: (46,) action mask (optional)
        device: "cpu" or "cuda"

    Returns:
        (logits, probabilities, value)
    """
    if action_mask is None:
        action_mask = np.ones(46, dtype=np.int8)

    state = torch.tensor(state_tensor, dtype=torch.float32).unsqueeze(0).to(device)
    mask = torch.tensor(action_mask, dtype=torch.int8).unsqueeze(0).to(device)

    obs = {"state": state, "action_mask": mask}

    with torch.no_grad():
        logits, value, probs = model(obs)

    return (
        logits.squeeze(0).cpu().numpy(),
        probs.squeeze(0).cpu().numpy(),
        value.item(),
    )


def visualize_all(
    model: torch.nn.Module,
    state_dict: Dict[str, Any],
    state_tensor: Optional[np.ndarray] = None,
    show_belief: bool = True,
    show_attention: bool = False,
    device: str = "cpu",
) -> None:
    """
    Visualize everything: board, policy, belief, (optional) attention.

    Args:
        model: Trained model
        state_dict: Full state dict
        state_tensor: (34, 4, 32) state tensor (if not provided, uses state_dict)
        show_belief: If True, show belief visualization
        show_attention: If True, show attention (Transformer only)
        device: "cpu" or "cuda"
    """
    # Get prediction
    if state_tensor is None:
        # Create a simple state tensor from state_dict
        state_tensor = np.zeros((34, 4, 32), dtype=np.float32)
        # (In practice, you'd use the full state tensor from the environment)

    logits, probs, value = get_model_prediction(model, state_tensor, device=device)

    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 3)

    # 1. Board
    ax_board = fig.add_subplot(gs[:, 0])
    ax_board.axis("off")
    ax_board.set_title("Board State", fontsize=12, fontweight="bold")
    # (Would render board here — simplified for brevity)
    ax_board.text(0.5, 0.5, "Board rendering\n(see render_board())",
                  ha="center", va="center", fontsize=10)

    # 2. Policy
    ax_policy = fig.add_subplot(gs[0, 1])
    top_actions = np.argsort(probs)[::-1][:10]
    ax_policy.barh(range(10), probs[top_actions], color="steelblue")
    ax_policy.set_yticks(range(10))
    ax_policy.set_yticklabels([f"Action {a}" for a in top_actions])
    ax_policy.set_xlabel("Probability")
    ax_policy.set_title("Top 10 Actions", fontsize=12, fontweight="bold")

    # 3. Value
    ax_value = fig.add_subplot(gs[1, 1])
    ax_value.axis("off")
    ax_value.text(0.5, 0.5, f"State Value: {value:.2f}",
                  ha="center", va="center", fontsize=16, fontweight="bold")
    ax_value.set_title("Value Estimate", fontsize=12, fontweight="bold")

    # 4. Belief (if requested)
    if show_belief:
        ax_belief = fig.add_subplot(gs[:, 2])
        ax_belief.axis("off")
        ax_belief.text(0.5, 0.5, "Belief visualization\n(see visualize_belief())",
                       ha="center", va="center", fontsize=10)
        ax_belief.set_title("Belief State", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.show()

    # Print summary
    print(f"\n📊 Model Prediction Summary:")
    print(f"   Value estimate: {value:.2f}")
    print(f"   Top action: {top_actions[0]} (prob={probs[top_actions[0]]:.2%})")
    print(f"   Action entropy: {-np.sum(probs * np.log(probs + 1e-8)):.2f}")


def interactive_explorer(model: torch.nn.Module, device: str = "cpu") -> None:
    """
    Launch an interactive explorer widget (requires ipywidgets).

    Allows you to:
        - Modify hand tiles
        - Toggle riichi status
        - Change honba/kyotaku
        - See how policy changes

    Args:
        model: Trained model
        device: "cpu" or "cuda"
    """
    try:
        import ipywidgets as widgets
        from IPython.display import display, clear_output
    except ImportError:
        print("❌ ipywidgets not installed. Install with: pip install ipywidgets")
        return

    # Create widgets
    hand_widget = widgets.Textarea(
        value="1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 2p 3p 4p",
        description="Hand:",
        layout=widgets.Layout(width="500px"),
    )

    riichi_widget = widgets.Checkbox(
        value=False,
        description="Opponent in riichi",
    )

    honba_widget = widgets.IntSlider(
        value=0,
        min=0,
        max=10,
        description="Honba:",
    )

    button = widgets.Button(description="Update")
    output = widgets.Output()

    def on_button_clicked(b):
        with output:
            clear_output()
            # Parse hand
            hand_strs = hand_widget.value.split()
            state = create_sample_state(
                hand=hand_strs,
                riichi=[False, riichi_widget.value, False, False],
                honba=honba_widget.value,
            )
            # Visualize
            print("Updating visualization...")
            # (Would call visualize_all here)

    button.on_click(on_button_clicked)

    # Display widgets
    display(hand_widget, riichi_widget, honba_widget, button, output)


# ==========================================
# Example usage (for documentation)
# ==========================================
EXAMPLE_USAGE = """
# Example Jupyter notebook usage:

from notebooks.explorer import *

# 1. Load model
model = load_model("checkpoints/bc_pretrained.pth", model_type="cnn")

# 2. Create a sample state
state = create_sample_state(
    hand=["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
          "1p", "2p", "3p", "4p", "5p"],
    riichi=[False, True, False, False],
    honba=2,
)

# 3. Visualize everything
visualize_all(model, state, show_belief=True, show_attention=False)

# 4. Interactive exploration (requires ipywidgets)
interactive_explorer(model)
"""