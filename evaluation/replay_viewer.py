"""
replay_viewer.py

Visualizes Mahjong game replays saved by evaluate.py.

Supports multiple output modes:
    - terminal:  Text-based display (no dependencies)
    - matplotlib: Visual plots of game progression
    - html:       Interactive HTML report

Usage:
    python evaluation/replay_viewer.py --input evaluation_results/game_replays.json
    python evaluation/replay_viewer.py --input evaluation_results/game_replays.json --mode html
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ==========================================
# Action ID Mapping (must match rest of project)
# ==========================================
ACTION_NAMES = {
    **{i: f"discard_{i}" for i in range(34)},
    34: "pass",
    35: "riichi",
    36: "tsumo",
    37: "ron",
    38: "chi",
    39: "pon",
    40: "daiminkan",
    41: "ankan",
    42: "kakan",
}


# ==========================================
# Data Structures
# ==========================================
@dataclass
class ReplayStats:
    """Aggregated statistics across all games in a replay file."""
    num_games: int = 0
    total_steps: int = 0
    rank_distribution: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    score_distribution: List[float] = field(default_factory=list)
    action_counts: Counter = field(default_factory=Counter)
    avg_reward_per_game: List[float] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_games": self.num_games,
            "total_steps": self.total_steps,
            "rank_distribution": dict(self.rank_distribution),
            "avg_score": float(np.mean(self.score_distribution)) if self.score_distribution else 0.0,
            "std_score": float(np.std(self.score_distribution)) if self.score_distribution else 0.0,
            "avg_reward_per_game": float(np.mean(self.avg_reward_per_game)) if self.avg_reward_per_game else 0.0,
            "top_actions": dict(self.action_counts.most_common(10)),
        }


# ==========================================
# Replay Loader
# ==========================================
def load_replay(replay_path: Path) -> List[Dict[str, Any]]:
    """Load a replay JSON file."""
    if not replay_path.exists():
        raise FileNotFoundError(f"Replay file not found: {replay_path}")
    
    with open(replay_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        raise ValueError(f"Expected list of games, got {type(data).__name__}")
    
    logger.info(f"Loaded {len(data)} games from {replay_path}")
    return data


def compute_stats(games: List[Dict[str, Any]]) -> ReplayStats:
    """Compute aggregate statistics across all games."""
    stats = ReplayStats(num_games=len(games))
    
    for game in games:
        steps = game.get("steps", game) if isinstance(game, dict) else []
        if not isinstance(steps, list):
            continue
        
        stats.total_steps += len(steps)
        
        # Collect rewards and actions
        game_rewards: List[float] = []
        
        for step in steps:
            rewards = step.get("rewards", {})
            actions = step.get("actions", {})
            
            for agent_id, reward in rewards.items():
                if agent_id == "player_0":  # Focus on the trained agent
                    game_rewards.append(reward)
            
            for agent_id, action in actions.items():
                if agent_id == "player_0":
                    action_name = ACTION_NAMES.get(action, f"unknown_{action}")
                    stats.action_counts[action_name] += 1
        
        if game_rewards:
            stats.avg_reward_per_game.append(sum(game_rewards))
    
    return stats


# ==========================================
# Display Modes
# ==========================================
def display_terminal(games: List[Dict[str, Any]], stats: ReplayStats, max_games: int = 3) -> None:
    """Display replays in the terminal as text."""
    print("\n" + "=" * 70)
    print("🀄 Mahjong Replay Viewer — Terminal Mode")
    print("=" * 70)
    
    # Summary
    print(f"\n📊 Summary:")
    print(f"   Games: {stats.num_games}")
    print(f"   Total steps: {stats.total_steps}")
    print(f"   Avg reward/game: {np.mean(stats.avg_reward_per_game):+.4f}" if stats.avg_reward_per_game else "   No reward data")
    
    if stats.action_counts:
        print(f"\n🎯 Top 10 actions (player_0):")
        for action, count in stats.action_counts.most_common(10):
            print(f"   {action:15s}: {count:6d}")
    
    # Show first N games in detail
    games_to_show = min(max_games, len(games))
    print(f"\n📜 Showing first {games_to_show} games in detail:")
    
    for game_idx in range(games_to_show):
        game = games[game_idx]
        steps = game.get("steps", game) if isinstance(game, dict) else []
        
        print(f"\n{'─' * 70}")
        print(f"Game {game_idx + 1} ({len(steps)} steps)")
        print(f"{'─' * 70}")
        
        for step_idx, step in enumerate(steps[:20]):  # Limit to 20 steps for readability
            actions = step.get("actions", {})
            rewards = step.get("rewards", {})
            
            action_strs = []
            for agent_id, action in actions.items():
                action_name = ACTION_NAMES.get(action, f"?{action}")
                reward = rewards.get(agent_id, 0.0)
                action_strs.append(f"{agent_id}: {action_name:12s} (r={reward:+.3f})")
            
            print(f"  Step {step_idx + 1:3d} | " + " | ".join(action_strs))
        
        if len(steps) > 20:
            print(f"  ... ({len(steps) - 20} more steps)")


def display_matplotlib(games: List[Dict[str, Any]], stats: ReplayStats, output_path: Optional[Path] = None) -> None:
    """Display replays using matplotlib plots."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.error("matplotlib not installed. Install with: pip install matplotlib")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Mahjong AI Replay Analysis", fontsize=14, fontweight="bold")
    
    # 1. Action distribution
    ax1 = axes[0, 0]
    if stats.action_counts:
        top_actions = stats.action_counts.most_common(10)
        names = [a[0] for a in top_actions]
        counts = [a[1] for a in top_actions]
        ax1.barh(names[::-1], counts[::-1], color="steelblue")
        ax1.set_xlabel("Count")
        ax1.set_title("Top 10 Actions (player_0)")
    
    # 2. Reward per game
    ax2 = axes[0, 1]
    if stats.avg_reward_per_game:
        ax2.hist(stats.avg_reward_per_game, bins=20, color="coral", edgecolor="black")
        ax2.axvline(np.mean(stats.avg_reward_per_game), color="red", linestyle="--", label="Mean")
        ax2.set_xlabel("Total Reward per Game")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Reward Distribution")
        ax2.legend()
    
    # 3. Reward progression across games
    ax3 = axes[1, 0]
    if stats.avg_reward_per_game:
        ax3.plot(range(len(stats.avg_reward_per_game)), stats.avg_reward_per_game, 
                 marker="o", markersize=3, color="green")
        ax3.set_xlabel("Game Index")
        ax3.set_ylabel("Total Reward")
        ax3.set_title("Reward Progression")
        ax3.grid(True, alpha=0.3)
    
    # 4. Action category breakdown
    ax4 = axes[1, 1]
    if stats.action_counts:
        categories = {
            "Discards": sum(c for a, c in stats.action_counts.items() if a.startswith("discard")),
            "Pass": stats.action_counts.get("pass", 0),
            "Riichi": stats.action_counts.get("riichi", 0),
            "Melds": sum(c for a, c in stats.action_counts.items() 
                        if a in ("chi", "pon", "daiminkan", "ankan", "kakan")),
            "Wins": sum(c for a, c in stats.action_counts.items() if a in ("tsumo", "ron")),
        }
        categories = {k: v for k, v in categories.items() if v > 0}
        if categories:
            ax4.pie(categories.values(), labels=categories.keys(), autopct="%1.1f%%", 
                    colors=["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"])
            ax4.set_title("Action Category Breakdown")
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved plot to {output_path}")
    else:
        plt.show()


def display_html(games: List[Dict[str, Any]], stats: ReplayStats, output_path: Path) -> None:
    """Generate an interactive HTML report."""
    stats_dict = stats.to_dict()
    
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Mahjong AI Replay Report</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               max-width: 1200px; margin: 0 auto; padding: 20px; background: #f5f5f5; }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; }}
        .card {{ background: white; padding: 20px; border-radius: 8px; 
                box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 15px 0; }}
        .stat {{ display: inline-block; margin: 10px 20px 10px 0; }}
        .stat-value {{ font-size: 24px; font-weight: bold; color: #3498db; }}
        .stat-label {{ font-size: 12px; color: #7f8c8d; text-transform: uppercase; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #ecf0f1; }}
        th {{ background: #3498db; color: white; }}
        tr:hover {{ background: #f8f9fa; }}
        .action-bar {{ background: #3498db; height: 20px; display: inline-block; }}
    </style>
</head>
<body>
    <h1>🀄 Mahjong AI Replay Report</h1>
    
    <div class="card">
        <h2>📊 Summary</h2>
        <div class="stat">
            <div class="stat-value">{stats_dict['num_games']}</div>
            <div class="stat-label">Games Played</div>
        </div>
        <div class="stat">
            <div class="stat-value">{stats_dict['total_steps']:,}</div>
            <div class="stat-label">Total Steps</div>
        </div>
        <div class="stat">
            <div class="stat-value">{stats_dict['avg_score']:+.1f}</div>
            <div class="stat-label">Avg Score</div>
        </div>
        <div class="stat">
            <div class="stat-value">{stats_dict['avg_reward_per_game']:+.4f}</div>
            <div class="stat-label">Avg Reward/Game</div>
        </div>
    </div>
    
    <div class="card">
        <h2>🎯 Action Distribution (player_0)</h2>
        <table>
            <tr><th>Action</th><th>Count</th><th>Visual</th></tr>
"""
    
    max_count = max(stats.action_counts.values()) if stats.action_counts else 1
    for action, count in stats.action_counts.most_common(15):
        bar_width = int(count / max_count * 300)
        html += f"""
            <tr>
                <td>{action}</td>
                <td>{count:,}</td>
                <td><div class="action-bar" style="width: {bar_width}px;"></div></td>
            </tr>
"""
    
    html += """
        </table>
    </div>
    
    <div class="card">
        <h2>📜 Game Samples</h2>
"""
    
    for game_idx, game in enumerate(games[:5]):
        steps = game.get("steps", game) if isinstance(game, dict) else []
        html += f"<h3>Game {game_idx + 1} ({len(steps)} steps)</h3><table>"
        html += "<tr><th>Step</th><th>Actions</th></tr>"
        
        for step_idx, step in enumerate(steps[:15]):
            actions = step.get("actions", {})
            rewards = step.get("rewards", {})
            action_strs = []
            for agent_id, action in actions.items():
                action_name = ACTION_NAMES.get(action, f"?{action}")
                reward = rewards.get(agent_id, 0.0)
                action_strs.append(f"{agent_id}: {action_name} ({reward:+.3f})")
            html += f"<tr><td>{step_idx + 1}</td><td>{' | '.join(action_strs)}</td></tr>"
        
        if len(steps) > 15:
            html += f"<tr><td colspan='2'><em>... {len(steps) - 15} more steps</em></td></tr>"
        
        html += "</table>"
    
    html += """
    </div>
</body>
</html>
"""
    
    output_path.write_text(html, encoding="utf-8")
    logger.info(f"✅ HTML report saved to {output_path}")


# ==========================================
# CLI
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="View Mahjong game replays")
    parser.add_argument("--input", type=str, required=True, help="Path to replay JSON file")
    parser.add_argument("--mode", type=str, default="terminal",
                        choices=["terminal", "matplotlib", "html"],
                        help="Display mode")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path (for html/matplotlib modes)")
    parser.add_argument("--max-games", type=int, default=3,
                        help="Max games to show in terminal mode")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    
    input_path = Path(args.input)
    games = load_replay(input_path)
    stats = compute_stats(games)
    
    if args.mode == "terminal":
        display_terminal(games, stats, max_games=args.max_games)
    elif args.mode == "matplotlib":
        output_path = Path(args.output) if args.output else None
        display_matplotlib(games, stats, output_path)
    elif args.mode == "html":
        output_path = Path(args.output) if args.output else input_path.with_suffix(".html")
        display_html(games, stats, output_path)


if __name__ == "__main__":
    main()