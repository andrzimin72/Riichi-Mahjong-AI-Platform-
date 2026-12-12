"""
tests/test_visualization.py

Tests for visualization components.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.visualization import (
    BoardRenderer,
    PolicyVisualizer,
    BeliefVisualizer,
    ReplayAnimator,
    AttentionVisualizer,
    TileRenderer,
    render_board,
    visualize_policy,
    visualize_belief,
    animate_mock_game,
)


class TestTileRenderer:
    def test_draw_tile(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        renderer = TileRenderer()
        renderer.draw_tile(ax, 0, 0, 0)  # 1m
        plt.close(fig)

    def test_draw_tile_back(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        renderer = TileRenderer()
        renderer.draw_tile_back(ax, 0, 0)
        plt.close(fig)


class TestBoardRenderer:
    def test_render_from_dict(self, tmp_path):
        state_dict = {
            "hands": [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
            "discards": [[], [0], [1], [2]],
            "melds": [[], [], [], []],
            "dora_indicators": [4],
            "riichi_status": [False, False, False, False],
            "honba": 0,
            "kyotaku": 0,
            "wall_remaining": 70,
            "bakaze": 27,
            "agent_seat": 0,
        }

        output_path = tmp_path / "board.png"
        fig = render_board(state_dict=state_dict, output_path=output_path)
        assert output_path.exists()
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_render_from_tensor(self, tmp_path):
        state_tensor = np.zeros((34, 4, 32), dtype=np.float32)
        state_tensor[0, 0, 0] = 1.0  # 1m in hand

        output_path = tmp_path / "board_tensor.png"
        fig = render_board(state_tensor=state_tensor, output_path=output_path)
        assert output_path.exists()
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPolicyVisualizer:
    def test_visualize_with_probabilities(self, tmp_path):
        state_dict = {
            "hands": [[0, 1, 2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13]],
            "discards": [[], [], [], []],
            "melds": [[], [], [], []],
            "dora_indicators": [],
            "riichi_status": [False, False, False, False],
            "honba": 0,
            "kyotaku": 0,
            "wall_remaining": 70,
            "bakaze": 27,
            "agent_seat": 0,
        }

        probabilities = np.random.dirichlet(np.ones(46))
        action_mask = np.ones(46, dtype=np.int8)

        output_path = tmp_path / "policy.png"
        fig = visualize_policy(
            state_dict=state_dict,
            probabilities=probabilities,
            action_mask=action_mask,
            output_path=output_path,
        )
        assert output_path.exists()
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestBeliefVisualizer:
    def test_visualize_with_tracker(self, tmp_path):
        from src.env.belief_tracker import BeliefTracker

        tracker = BeliefTracker()
        tracker.record_hand_start(hands=[[] for _ in range(4)], dora_indicators=[4])
        tracker.record_discard(1, 4)
        tracker.record_riichi(1)
        tracker.update_features(own_hand=[0, 1, 2], self_seat=0)

        state_dict = {
            "hands": [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
            "discards": [[], [4], [], []],
            "melds": [[], [], [], []],
            "dora_indicators": [4],
            "riichi_status": [False, True, False, False],
            "honba": 0,
            "kyotaku": 0,
            "wall_remaining": 70,
            "bakaze": 27,
            "agent_seat": 0,
        }

        output_path = tmp_path / "belief.png"
        fig = visualize_belief(
            state_dict=state_dict,
            tracker=tracker,
            output_path=output_path,
        )
        assert output_path.exists()
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestReplayAnimator:
    def test_animate_mock_game(self, tmp_path):
        output_path = tmp_path / "replay.gif"
        animate_mock_game(output_path=str(output_path), num_turns=5, fps=2)
        assert output_path.exists()

    def test_save_frames(self, tmp_path):
        from src.visualization.replay_animator import record_mock_game

        states = record_mock_game(num_turns=3)
        animator = ReplayAnimator(states=states)
        frames = animator.save_frames(tmp_path / "frames", prefix="frame")
        assert len(frames) == 3
        assert all(f.exists() for f in frames)


class TestAttentionVisualizer:
    def test_visualize_attention(self, tmp_path):
        from src.models.transformer_model import MahjongTransformerModel

        model = MahjongTransformerModel(
            num_actions=46,
            state_shape=(34, 4, 32),
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
        )

        state_tensor = np.random.randn(34, 4, 32).astype(np.float32)
        action_mask = np.ones(46, dtype=np.int8)

        output_path = tmp_path / "attention.png"
        fig = visualize_attention(
            model=model,
            state_tensor=state_tensor,
            action_mask=action_mask,
            output_path=output_path,
        )
        assert output_path.exists()
        import matplotlib.pyplot as plt
        plt.close(fig)