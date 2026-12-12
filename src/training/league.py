"""
league.py

League training manager for Mahjong RL (AlphaStar-style).

Maintains a league of policies:
    - Main agent: the primary agent we're training
    - Exploiters: specialized agents that find weaknesses
    - Historical opponents: past checkpoints to prevent forgetting

The manager handles:
    - Matchmaking (who plays whom)
    - Checkpoint management (save/load/prune)
    - Policy sampling for training

Usage:
    from src.training.league import LeagueManager, LeagueConfig

    config = LeagueConfig.from_yaml("configs/league.yaml")
    league = LeagueManager(config)

    # In training loop:
    opponents = league.sample_opponents(num_opponents=3)
    # ... train main agent against these opponents ...

    # Periodically:
    league.checkpoint_policy("main_agent", checkpoint_path, metrics)
    league.prune(max_historical=50)
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)


# ==========================================
# Data structures
# ==========================================
@dataclass
class PolicySpec:
    """Specification for a policy in the league."""
    policy_id: str
    checkpoint_path: Optional[str] = None
    agent_type: str = "main"  # "main", "league_exploiter", "main_exploiter", "historical"
    win_rate: float = 0.5  # Current win rate against the league
    games_played: int = 0
    created_at_iteration: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchmakingConfig:
    """Configuration for opponent sampling."""
    historical_weight: float = 0.5      # Weight for historical opponents
    current_league_weight: float = 0.3  # Weight for current league agents
    self_play_weight: float = 0.2       # Weight for self-play (same policy)

    # Priority sampling: favor opponents the main agent struggles against
    priority_sampling: bool = True
    priority_temperature: float = 1.0   # Lower = more uniform, higher = more priority

    def __post_init__(self):
        total = (self.historical_weight + self.current_league_weight +
                 self.self_play_weight)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Matchmaking weights must sum to 1.0, got {total}"
            )


@dataclass
class LeagueConfig:
    """Full league training configuration."""
    enabled: bool = False

    # Agent counts
    num_league_exploiters: int = 2
    num_main_exploiters: int = 1

    # Checkpointing
    checkpoint_frequency: int = 10      # Iterations between checkpoints
    max_historical: int = 50            # Max historical opponents to keep
    checkpoint_dir: str = "./checkpoints/league"

    # Matchmaking
    matchmaking: MatchmakingConfig = field(default_factory=MatchmakingConfig)

    # Exploiter training
    exploiter_reset_frequency: int = 50  # Iterations between exploiter resets
    exploiter_learning_rate_multiplier: float = 2.0  # Exploiters learn faster

    @classmethod
    def from_yaml(cls, path: str | Path) -> LeagueConfig:
        path = Path(path)
        if not path.exists():
            logger.warning("League config not found: %s — using defaults", path)
            return cls()

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        matchmaking_data = data.get("matchmaking", {})
        matchmaking = MatchmakingConfig(**matchmaking_data)

        return cls(
            enabled=data.get("enabled", False),
            num_league_exploiters=data.get("num_league_exploiters", 2),
            num_main_exploiters=data.get("num_main_exploiters", 1),
            checkpoint_frequency=data.get("checkpoint_frequency", 10),
            max_historical=data.get("max_historical", 50),
            checkpoint_dir=data.get("checkpoint_dir", "./checkpoints/league"),
            matchmaking=matchmaking,
            exploiter_reset_frequency=data.get("exploiter_reset_frequency", 50),
            exploiter_learning_rate_multiplier=data.get(
                "exploiter_learning_rate_multiplier", 2.0
            ),
        )


# ==========================================
# League Manager
# ==========================================
class LeagueManager:
    """
    Manages a league of policies for AlphaStar-style training.

    The league consists of:
        - 1 main agent (the agent we care about)
        - N league exploiters (find weaknesses in main)
        - M main exploiters (find weaknesses in league exploiters)
        - Historical opponents (past checkpoints)
    """

    def __init__(self, config: LeagueConfig):
        self.config = config
        self.current_iteration = 0

        # Policy registry
        self.main_agent: Optional[PolicySpec] = None
        self.league_exploiters: List[PolicySpec] = []
        self.main_exploiters: List[PolicySpec] = []
        self.historical_opponents: List[PolicySpec] = []

        # Initialize checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Initialize the league
        self._initialize_league()

    def _initialize_league(self) -> None:
        """Create the initial league structure."""
        # Main agent
        self.main_agent = PolicySpec(
            policy_id="main_agent",
            agent_type="main",
        )

        # League exploiters
        for i in range(self.config.num_league_exploiters):
            self.league_exploiters.append(PolicySpec(
                policy_id=f"league_exploiter_{i}",
                agent_type="league_exploiter",
            ))

        # Main exploiters
        for i in range(self.config.num_main_exploiters):
            self.main_exploiters.append(PolicySpec(
                policy_id=f"main_exploiter_{i}",
                agent_type="main_exploiter",
            ))

        logger.info(
            "League initialized: 1 main, %d league exploiters, %d main exploiters",
            len(self.league_exploiters),
            len(self.main_exploiters),
        )

    # ------------------------------------------------------------------
    # Policy management
    # ------------------------------------------------------------------
    def get_all_policy_ids(self) -> List[str]:
        """Return all policy IDs in the league."""
        ids = ["main_agent"]
        ids.extend(e.policy_id for e in self.league_exploiters)
        ids.extend(e.policy_id for e in self.main_exploiters)
        ids.extend(h.policy_id for h in self.historical_opponents)
        return ids

    def get_policy(self, policy_id: str) -> Optional[PolicySpec]:
        """Get a policy by ID."""
        if self.main_agent and self.main_agent.policy_id == policy_id:
            return self.main_agent
        for e in self.league_exploiters:
            if e.policy_id == policy_id:
                return e
        for e in self.main_exploiters:
            if e.policy_id == policy_id:
                return e
        for h in self.historical_opponents:
            if h.policy_id == policy_id:
                return h
        return None

    def update_policy_metrics(
        self,
        policy_id: str,
        win_rate: float,
        games_played: int,
    ) -> None:
        """Update win rate and games played for a policy."""
        policy = self.get_policy(policy_id)
        if policy is None:
            logger.warning("Unknown policy: %s", policy_id)
            return

        # Exponential moving average for win rate
        alpha = 0.1
        policy.win_rate = (1 - alpha) * policy.win_rate + alpha * win_rate
        policy.games_played += games_played

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def checkpoint_policy(
        self,
        policy_id: str,
        checkpoint_path: str,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Optional[PolicySpec]:
        """
        Save a checkpoint of a policy and add it to historical opponents.

        Args:
            policy_id: ID of the policy to checkpoint
            checkpoint_path: Path to the RLlib checkpoint
            metrics: Optional metrics to store with the checkpoint

        Returns:
            The new historical PolicySpec, or None if checkpointing failed
        """
        policy = self.get_policy(policy_id)
        if policy is None:
            logger.warning("Cannot checkpoint unknown policy: %s", policy_id)
            return None

        # Create a unique ID for this historical checkpoint
        hist_id = f"{policy_id}_hist_{self.current_iteration}"
        hist_path = self.checkpoint_dir / hist_id

        # Copy the checkpoint
        try:
            src = Path(checkpoint_path)
            if not src.exists():
                logger.warning("Checkpoint path does not exist: %s", checkpoint_path)
                return None

            if hist_path.exists():
                shutil.rmtree(hist_path)
            shutil.copytree(src, hist_path)
        except Exception as e:
            logger.error("Failed to copy checkpoint: %s", e)
            return None

        # Create historical policy spec
        hist_policy = PolicySpec(
            policy_id=hist_id,
            checkpoint_path=str(hist_path),
            agent_type="historical",
            win_rate=policy.win_rate,
            games_played=policy.games_played,
            created_at_iteration=self.current_iteration,
            metadata={
                "source_policy": policy_id,
                "source_agent_type": policy.agent_type,
                "metrics": metrics or {},
            },
        )

        self.historical_opponents.append(hist_policy)
        logger.info(
            "Checkpointed %s → %s (iteration %d, win_rate=%.2f)",
            policy_id, hist_id, self.current_iteration, policy.win_rate,
        )

        # Prune if needed
        self.prune()

        return hist_policy

    def prune(self, max_historical: Optional[int] = None) -> None:
        """
        Remove old historical checkpoints to manage memory.

        Keeps the most recent checkpoints and those with extreme win rates
        (very strong or very weak opponents are more valuable).
        """
        max_hist = max_historical or self.config.max_historical
        if len(self.historical_opponents) <= max_hist:
            return

        # Score each historical opponent
        # Higher score = more valuable to keep
        def score(policy: PolicySpec) -> float:
            # Recency bonus (newer is better)
            recency = (policy.created_at_iteration /
                       max(1, self.current_iteration))

            # Diversity bonus (extreme win rates are more interesting)
            # Win rate of 0.5 is boring; 0.0 or 1.0 is interesting
            diversity = abs(policy.win_rate - 0.5) * 2

            return recency * 0.5 + diversity * 0.5

        # Sort by score (descending) and keep top N
        scored = [(score(p), p) for p in self.historical_opponents]
        scored.sort(key=lambda x: x[0], reverse=True)

        to_keep = [p for _, p in scored[:max_hist]]
        to_remove = [p for _, p in scored[max_hist:]]

        # Remove old checkpoints from disk
        for policy in to_remove:
            if policy.checkpoint_path:
                try:
                    path = Path(policy.checkpoint_path)
                    if path.exists():
                        shutil.rmtree(path)
                except Exception as e:
                    logger.warning("Failed to remove checkpoint %s: %s",
                                   policy.checkpoint_path, e)

        self.historical_opponents = to_keep
        logger.info(
            "Pruned league: kept %d historical, removed %d",
            len(to_keep), len(to_remove),
        )

    # ------------------------------------------------------------------
    # Matchmaking
    # ------------------------------------------------------------------
    def sample_opponents(
        self,
        num_opponents: int = 3,
        for_policy: str = "main_agent",
    ) -> List[str]:
        """
        Sample opponents for a training episode.

        Args:
            num_opponents: Number of opponents to sample
            for_policy: Which policy is training (affects sampling strategy)

        Returns:
            List of policy IDs to use as opponents
        """
        if not self.config.enabled:
            # No league — just self-play
            return [for_policy] * num_opponents

        mm = self.config.matchmaking
        opponents: List[str] = []

        # Determine how many of each type to sample
        n_historical = int(round(num_opponents * mm.historical_weight))
        n_current = int(round(num_opponents * mm.current_league_weight))
        n_self = num_opponents - n_historical - n_current

        # Sample historical opponents
        if self.historical_opponents and n_historical > 0:
            hist_ids = [h.policy_id for h in self.historical_opponents]
            if mm.priority_sampling and for_policy == "main_agent":
                # Prioritize opponents the main agent struggles against
                win_rates = np.array([
                    self.get_policy(h).win_rate if self.get_policy(h) else 0.5
                    for h in hist_ids
                ])
                # Lower win rate = higher priority (main agent loses more)
                priorities = 1.0 - win_rates
                priorities = np.power(priorities, 1.0 / mm.priority_temperature)
                priorities = priorities / priorities.sum()
                sampled = np.random.choice(
                    hist_ids, size=n_historical, p=priorities, replace=True,
                )
            else:
                sampled = np.random.choice(hist_ids, size=n_historical, replace=True)
            opponents.extend(sampled.tolist())

        # Sample current league agents
        if n_current > 0:
            current_ids = []
            if for_policy == "main_agent":
                # Main agent trains against exploiters
                current_ids = [e.policy_id for e in self.league_exploiters]
            elif for_policy.startswith("league_exploiter"):
                # League exploiters train against main agent
                current_ids = ["main_agent"]
            elif for_policy.startswith("main_exploiter"):
                # Main exploiters train against league exploiters
                current_ids = [e.policy_id for e in self.league_exploiters]

            if current_ids:
                sampled = np.random.choice(current_ids, size=n_current, replace=True)
                opponents.extend(sampled.tolist())

        # Self-play
        if n_self > 0:
            opponents.extend([for_policy] * n_self)

        # Shuffle to avoid ordering bias
        np.random.shuffle(opponents)

        return opponents[:num_opponents]

    # ------------------------------------------------------------------
    # Training loop integration
    # ------------------------------------------------------------------
    def step(self, iteration: int) -> None:
        """
        Called at the end of each training iteration.

        Handles:
            - Checkpointing (if frequency reached)
            - Exploiter resets (if frequency reached)
        """
        self.current_iteration = iteration

        # Checkpoint main agent periodically
        if iteration % self.config.checkpoint_frequency == 0:
            # This would be called by the training script with the actual checkpoint path
            logger.debug("Iteration %d: checkpoint due", iteration)

        # Reset exploiters periodically to prevent overfitting
        if (self.config.exploiter_reset_frequency > 0 and
                iteration % self.config.exploiter_reset_frequency == 0):
            logger.info(
                "Iteration %d: resetting exploiters to prevent overfitting",
                iteration,
            )
            # Reset would be handled by the training script

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def save_state(self, path: Optional[str] = None) -> Dict[str, Any]:
        """Save league state to a JSON file."""
        state = {
            "current_iteration": self.current_iteration,
            "main_agent": self._policy_to_dict(self.main_agent),
            "league_exploiters": [
                self._policy_to_dict(e) for e in self.league_exploiters
            ],
            "main_exploiters": [
                self._policy_to_dict(e) for e in self.main_exploiters
            ],
            "historical_opponents": [
                self._policy_to_dict(h) for h in self.historical_opponents
            ],
        }

        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
            logger.info("Saved league state to %s", path)

        return state

    def load_state(self, path: str) -> None:
        """Load league state from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)

        self.current_iteration = state["current_iteration"]
        self.main_agent = self._dict_to_policy(state["main_agent"])
        self.league_exploiters = [
            self._dict_to_policy(e) for e in state["league_exploiters"]
        ]
        self.main_exploiters = [
            self._dict_to_policy(e) for e in state["main_exploiters"]
        ]
        self.historical_opponents = [
            self._dict_to_policy(h) for h in state["historical_opponents"]
        ]

        logger.info("Loaded league state from %s", path)

    @staticmethod
    def _policy_to_dict(policy: Optional[PolicySpec]) -> Optional[Dict[str, Any]]:
        if policy is None:
            return None
        return {
            "policy_id": policy.policy_id,
            "checkpoint_path": policy.checkpoint_path,
            "agent_type": policy.agent_type,
            "win_rate": policy.win_rate,
            "games_played": policy.games_played,
            "created_at_iteration": policy.created_at_iteration,
            "metadata": policy.metadata,
        }

    @staticmethod
    def _dict_to_policy(data: Optional[Dict[str, Any]]) -> Optional[PolicySpec]:
        if data is None:
            return None
        return PolicySpec(**data)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------
    def get_stats(self) -> Dict[str, Any]:
        """Get league statistics."""
        return {
            "current_iteration": self.current_iteration,
            "num_historical": len(self.historical_opponents),
            "num_league_exploiters": len(self.league_exploiters),
            "num_main_exploiters": len(self.main_exploiters),
            "main_win_rate": self.main_agent.win_rate if self.main_agent else 0.0,
            "historical_avg_win_rate": (
                np.mean([h.win_rate for h in self.historical_opponents])
                if self.historical_opponents else 0.0
            ),
        }


# ==========================================
# RLlib integration helpers
# ==========================================
def build_league_policies(config: LeagueConfig) -> Dict[str, Tuple]:
    """
    Build the policy configuration for RLlib multi-policy training.

    Returns a dict mapping policy_id -> (obs_space, action_space, config)
    The actual spaces will be filled in by the training script.
    """
    policies = {}

    # Main agent
    policies["main_agent"] = (None, None, None, {
        "lr_multiplier": 1.0,
    })

    # League exploiters (higher learning rate)
    for i in range(config.num_league_exploiters):
        policies[f"league_exploiter_{i}"] = (None, None, None, {
            "lr_multiplier": config.exploiter_learning_rate_multiplier,
        })

    # Main exploiters
    for i in range(config.num_main_exploiters):
        policies[f"main_exploiter_{i}"] = (None, None, None, {
            "lr_multiplier": config.exploiter_learning_rate_multiplier,
        })

    return policies


def league_policy_mapping_fn(
    agent_id: str,
    episode: Any,
    worker: Any,
    league: LeagueManager,
    **kwargs,
) -> str:
    """
    Policy mapping function for RLlib that uses league matchmaking.

    This is called for each agent at the start of each episode to determine
    which policy they should use.
    """
    if agent_id == "player_0":
        # Main agent always uses the main policy
        return "main_agent"

    # Other players are opponents — sample from the league
    # Note: This is a simplified version. In practice, you'd want to
    # sample opponents once per episode and reuse them for all seats.
    opponents = league.sample_opponents(num_opponents=1, for_policy="main_agent")
    return opponents[0]


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing LeagueManager...")
    print("=" * 70)

    # Test 1: Basic initialization
    print("\n[1/5] Basic initialization")
    config = LeagueConfig(enabled=True)
    league = LeagueManager(config)

    assert league.main_agent is not None
    assert len(league.league_exploiters) == 2
    assert len(league.main_exploiters) == 1
    print(f"   ✅ League initialized: {len(league.get_all_policy_ids())} policies")

    # Test 2: Matchmaking
    print("\n[2/5] Matchmaking")
    # Add some historical opponents
    for i in range(5):
        league.historical_opponents.append(PolicySpec(
            policy_id=f"hist_{i}",
            agent_type="historical",
            win_rate=0.3 + i * 0.1,
            created_at_iteration=i * 10,
        ))

    opponents = league.sample_opponents(num_opponents=3, for_policy="main_agent")
    print(f"   Sampled opponents: {opponents}")
    assert len(opponents) == 3
    print("   ✅ Matchmaking works")

    # Test 3: Checkpointing
    print("\n[3/5] Checkpointing")
    # Create a dummy checkpoint
    dummy_checkpoint = league.checkpoint_dir / "dummy_checkpoint"
    dummy_checkpoint.mkdir(exist_ok=True)
    (dummy_checkpoint / "test.txt").write_text("test")

    hist = league.checkpoint_policy(
        "main_agent",
        str(dummy_checkpoint),
        metrics={"win_rate": 0.6},
    )
    assert hist is not None
    assert len(league.historical_opponents) == 6  # 5 existing + 1 new
    print(f"   ✅ Checkpointed: {hist.policy_id}")

    # Test 4: Pruning
    print("\n[4/5] Pruning")
    # Add more historical opponents to trigger pruning
    for i in range(100):
        league.historical_opponents.append(PolicySpec(
            policy_id=f"hist_extra_{i}",
            agent_type="historical",
            win_rate=0.5,
            created_at_iteration=i,
        ))

    print(f"   Before prune: {len(league.historical_opponents)} historical")
    league.prune(max_historical=50)
    print(f"   After prune: {len(league.historical_opponents)} historical")
    assert len(league.historical_opponents) <= 50
    print("   ✅ Pruning works")

    # Test 5: Serialization
    print("\n[5/5] Serialization")
    state_path = league.checkpoint_dir / "league_state.json"
    league.save_state(str(state_path))

    new_league = LeagueManager(config)
    new_league.load_state(str(state_path))
    assert new_league.current_iteration == league.current_iteration
    assert len(new_league.historical_opponents) == len(league.historical_opponents)
    print("   ✅ Serialization works")

    # Cleanup
    shutil.rmtree(league.checkpoint_dir)

    print("\n" + "=" * 70)
    print("✅ All league tests passed!")
    print("=" * 70)