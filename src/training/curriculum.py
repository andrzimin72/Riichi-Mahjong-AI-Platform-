"""
curriculum.py

Curriculum learning for Mahjong RL training.

Defines a progression of training stages, each enabling more game features.
The curriculum manager tracks the current stage and decides when to advance
based on configurable criteria (fixed iterations, reward threshold, or both).

Stages:
    0 - Tile Efficiency:  discards only, opponents passive
    1 - Basic Defense:    + one opponent in riichi
    2 - Meld Decisions:   + chi/pon available
    3 - Full Game:        + riichi, all melds, all opponents active
    4 - Pressure Play:    + honba pressure, last-round scenarios

Usage:
    from src.training.curriculum import CurriculumManager, CurriculumConfig

    config = CurriculumConfig.from_yaml("configs/curriculum.yaml")
    manager = CurriculumManager(config)

    # In training loop:
    current_stage = manager.current_stage()
    env_config = {"difficulty": current_stage.difficulty}

    # After each training iteration:
    manager.update(metrics={"episode_reward_mean": 12.5})
    if manager.should_advance():
        manager.advance()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

logger = logging.getLogger(__name__)


# ======================================================================
# Stage definitions
# ======================================================================
@dataclass(frozen=True)
class CurriculumStage:
    """
    A single stage in the curriculum.

    Attributes:
        name:          Human-readable stage name
        difficulty:    Integer difficulty level (passed to environment)
        description:   What this stage teaches
        enabled_features: Dict of feature flags passed to the environment
    """
    name: str
    difficulty: int
    description: str
    enabled_features: Dict[str, bool] = field(default_factory=dict)


# Default stages — these are the canonical curriculum for Mahjong.
DEFAULT_STAGES: List[CurriculumStage] = [
    CurriculumStage(
        name="tile_efficiency",
        difficulty=0,
        description="Learn basic hand building. Only discards, no melds, no riichi.",
        enabled_features={
            "allow_discards": True,
            "allow_melds": False,
            "allow_riichi": False,
            "allow_tsumo": True,
            "allow_ron": False,
            "opponents_active": False,
            "opponents_riichi": False,
            "honba_pressure": False,
        },
    ),
    CurriculumStage(
        name="basic_defense",
        difficulty=1,
        description="Learn to avoid dealing in. One opponent in riichi.",
        enabled_features={
            "allow_discards": True,
            "allow_melds": False,
            "allow_riichi": False,
            "allow_tsumo": True,
            "allow_ron": True,
            "opponents_active": True,
            "opponents_riichi": True,  # At least one opponent will be in riichi
            "honba_pressure": False,
        },
    ),
    CurriculumStage(
        name="meld_decisions",
        difficulty=2,
        description="Learn when to call chi/pon.",
        enabled_features={
            "allow_discards": True,
            "allow_melds": True,
            "allow_riichi": False,
            "allow_tsumo": True,
            "allow_ron": True,
            "opponents_active": True,
            "opponents_riichi": True,
            "honba_pressure": False,
        },
    ),
    CurriculumStage(
        name="full_game",
        difficulty=3,
        description="Full Mahjong rules. All skills integrated.",
        enabled_features={
            "allow_discards": True,
            "allow_melds": True,
            "allow_riichi": True,
            "allow_tsumo": True,
            "allow_ron": True,
            "opponents_active": True,
            "opponents_riichi": True,
            "honba_pressure": False,
        },
    ),
    CurriculumStage(
        name="pressure_play",
        difficulty=4,
        description="Endgame strategy under honba pressure.",
        enabled_features={
            "allow_discards": True,
            "allow_melds": True,
            "allow_riichi": True,
            "allow_tsumo": True,
            "allow_ron": True,
            "opponents_active": True,
            "opponents_riichi": True,
            "honba_pressure": True,
        },
    ),
]


# ======================================================================
# Transition criteria
# ======================================================================
@dataclass(frozen=True)
class TransitionCriteria:
    """
    Criteria for advancing from one stage to the next.

    Supports three modes:
        - fixed:        advance after `min_iterations` training iterations
        - threshold:    advance when `metric_name >= metric_threshold`
        - combined:     advance when BOTH conditions are met

    Attributes:
        mode:              "fixed", "threshold", or "combined"
        min_iterations:    Minimum iterations before advancing (for fixed/combined)
        metric_name:       Metric to check (for threshold/combined)
        metric_threshold:  Threshold value (for threshold/combined)
    """
    mode: str = "fixed"
    min_iterations: int = 10
    metric_name: str = "episode_reward_mean"
    metric_threshold: float = 0.0

    def __post_init__(self):
        if self.mode not in ("fixed", "threshold", "combined"):
            raise ValueError(f"Invalid mode: {self.mode}")


# ======================================================================
# Curriculum configuration
# ======================================================================
@dataclass
class CurriculumConfig:
    """
    Full curriculum configuration.

    Attributes:
        enabled:         Whether curriculum learning is active
        stages:          List of CurriculumStage objects
        criteria:        Transition criteria (one per stage transition, or one global)
        start_stage:     Index of the starting stage (default 0)
        reset_on_advance: Whether to reset reward tracking on advance
    """
    enabled: bool = False
    stages: List[CurriculumStage] = field(default_factory=lambda: list(DEFAULT_STAGES))
    criteria: List[TransitionCriteria] = field(default_factory=list)
    start_stage: int = 0
    reset_on_advance: bool = True

    def __post_init__(self):
        if not self.stages:
            raise ValueError("Curriculum must have at least one stage")
        if not (0 <= self.start_stage < len(self.stages)):
            raise ValueError(f"start_stage {self.start_stage} out of range")

        # If no per-stage criteria provided, use a single default criterion
        if not self.criteria:
            self.criteria = [TransitionCriteria()] * (len(self.stages) - 1)

        # Pad criteria list if needed (use last criterion for remaining transitions)
        while len(self.criteria) < len(self.stages) - 1:
            self.criteria.append(self.criteria[-1] if self.criteria else TransitionCriteria())

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> CurriculumConfig:
        """Load curriculum config from YAML file."""
        path = Path(path)
        if not path.exists():
            logger.warning("Curriculum config not found: %s — using defaults", path)
            return cls()

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> CurriculumConfig:
        """Build config from a dictionary."""
        enabled = data.get("enabled", False)
        start_stage = data.get("start_stage", 0)
        reset_on_advance = data.get("reset_on_advance", True)

        # Parse stages
        stages_data = data.get("stages")
        if stages_data:
            stages = [cls._parse_stage(s) for s in stages_data]
        else:
            stages = list(DEFAULT_STAGES)

        # Parse criteria
        criteria_data = data.get("criteria")
        if criteria_data:
            if isinstance(criteria_data, dict):
                # Single global criterion applied to all transitions
                criteria = [cls._parse_criterion(criteria_data)] * max(1, len(stages) - 1)
            elif isinstance(criteria_data, list):
                criteria = [cls._parse_criterion(c) for c in criteria_data]
            else:
                criteria = []
        else:
            criteria = []

        return cls(
            enabled=enabled,
            stages=stages,
            criteria=criteria,
            start_stage=start_stage,
            reset_on_advance=reset_on_advance,
        )

    @staticmethod
    def _parse_stage(data: Dict[str, Any]) -> CurriculumStage:
        return CurriculumStage(
            name=data["name"],
            difficulty=data["difficulty"],
            description=data.get("description", ""),
            enabled_features=data.get("enabled_features", {}),
        )

    @staticmethod
    def _parse_criterion(data: Dict[str, Any]) -> TransitionCriteria:
        return TransitionCriteria(
            mode=data.get("mode", "fixed"),
            min_iterations=data.get("min_iterations", 10),
            metric_name=data.get("metric_name", "episode_reward_mean"),
            metric_threshold=data.get("metric_threshold", 0.0),
        )


# ======================================================================
# Curriculum manager
# ======================================================================
class CurriculumManager:
    """
    Tracks the current curriculum stage and decides when to advance.

    Usage:
        manager = CurriculumManager(config)

        # In training loop:
        stage = manager.current_stage()
        env_config["difficulty"] = stage.difficulty
        env_config["enabled_features"] = stage.enabled_features

        # After each iteration:
        manager.update({"episode_reward_mean": 12.5})
        if manager.should_advance():
            manager.advance()
    """

    def __init__(self, config: CurriculumConfig):
        self.config = config
        self._stage_idx = config.start_stage
        self._iterations_at_stage = 0
        self._total_iterations = 0
        self._best_metric: Optional[float] = None
        self._history: List[Dict[str, Any]] = []
        self._advanced = False  # True if we advanced at least once

        # Record initial stage
        self._record_history(event="start")

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------
    def current_stage(self) -> CurriculumStage:
        """Return the current curriculum stage."""
        return self.config.stages[self._stage_idx]

    def stage_index(self) -> int:
        """Return the current stage index."""
        return self._stage_idx

    def is_final_stage(self) -> bool:
        """Return True if we're on the last stage."""
        return self._stage_idx >= len(self.config.stages) - 1

    def iterations_at_stage(self) -> int:
        """Return iterations spent at the current stage."""
        return self._iterations_at_stage

    def total_iterations(self) -> int:
        """Return total iterations across all stages."""
        return self._total_iterations

    def history(self) -> List[Dict[str, Any]]:
        """Return the full history of stage transitions."""
        return list(self._history)

    # ------------------------------------------------------------------
    # Updates
    # ------------------------------------------------------------------
    def update(self, metrics: Dict[str, Any]) -> None:
        """
        Update the manager with metrics from the latest training iteration.

        Call this after each training iteration.
        """
        self._iterations_at_stage += 1
        self._total_iterations += 1

        # Track the best value of the criterion metric
        criterion = self._current_criterion()
        if criterion is not None:
            metric_value = metrics.get(criterion.metric_name)
            if metric_value is not None:
                if self._best_metric is None or metric_value > self._best_metric:
                    self._best_metric = metric_value

    def should_advance(self) -> bool:
        """
        Decide whether to advance to the next stage.

        Returns False if already on the final stage.
        """
        if self.is_final_stage():
            return False

        criterion = self._current_criterion()
        if criterion is None:
            return False

        # Check minimum iterations
        if self._iterations_at_stage < criterion.min_iterations:
            return False

        # Check metric threshold
        if criterion.mode in ("threshold", "combined"):
            if self._best_metric is None:
                return False
            if self._best_metric < criterion.metric_threshold:
                return False

        return True

    def advance(self) -> Optional[CurriculumStage]:
        """
        Advance to the next stage.

        Returns the new stage, or None if already on the final stage.
        """
        if self.is_final_stage():
            logger.warning("Already on final stage; cannot advance.")
            return None

        old_stage = self.current_stage()
        self._stage_idx += 1
        self._iterations_at_stage = 0
        self._best_metric = None if self.config.reset_on_advance else self._best_metric
        self._advanced = True

        new_stage = self.current_stage()
        logger.info(
            "📈 Curriculum advance: %s (difficulty %d) → %s (difficulty %d)",
            old_stage.name, old_stage.difficulty,
            new_stage.name, new_stage.difficulty,
        )
        self._record_history(event="advance", old_stage=old_stage.name)
        return new_stage

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _current_criterion(self) -> Optional[TransitionCriteria]:
        """Return the criterion for transitioning out of the current stage."""
        if self._stage_idx >= len(self.config.criteria):
            return None
        return self.config.criteria[self._stage_idx]

    def _record_history(self, event: str, **extra: Any) -> None:
        """Record a history entry."""
        entry = {
            "event": event,
            "stage_idx": self._stage_idx,
            "stage_name": self.current_stage().name,
            "difficulty": self.current_stage().difficulty,
            "iterations_at_stage": self._iterations_at_stage,
            "total_iterations": self._total_iterations,
            "best_metric": self._best_metric,
            **extra,
        }
        self._history.append(entry)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def state_dict(self) -> Dict[str, Any]:
        """Return a serializable state dict for checkpointing."""
        return {
            "stage_idx": self._stage_idx,
            "iterations_at_stage": self._iterations_at_stage,
            "total_iterations": self._total_iterations,
            "best_metric": self._best_metric,
            "history": self._history,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore state from a state dict."""
        self._stage_idx = state["stage_idx"]
        self._iterations_at_stage = state["iterations_at_stage"]
        self._total_iterations = state["total_iterations"]
        self._best_metric = state.get("best_metric")
        self._history = state.get("history", [])


# ======================================================================
# RLlib callback
# ======================================================================
def create_curriculum_callback(manager: CurriculumManager):
    """
    Create a Ray RLlib callback that drives curriculum advancement.

    The callback:
        1. Reads the current stage's difficulty and enabled_features
        2. Passes them to the environment via env_config
        3. After each training iteration, updates the manager with metrics
        4. Advances the stage if criteria are met

    Returns:
        A callback class (not an instance) suitable for Ray Tune.
    """
    if not manager.config.enabled:
        return None

    try:
        from ray.tune.callback import Callback
    except ImportError:
        from ray.tune.logger import LoggerCallback as Callback  # older Ray

    class CurriculumCallback(Callback):
        """RLlib callback that drives curriculum advancement."""

        def __init__(self, manager: CurriculumManager):
            self.manager = manager
            self._last_stage_idx = manager.stage_index()

        def on_trial_result(self, iteration, trials, trial, result, **kwargs):
            """Called after each training iteration."""
            # Update manager with metrics from this iteration
            self.manager.update(result)

            # Check if we should advance
            if self.manager.should_advance():
                new_stage = self.manager.advance()
                if new_stage is not None:
                    # Broadcast new difficulty to all trials via env_config
                    # NOTE: This requires the environment to read from
                    # the worker's env_config, which may need a reset.
                    # For true dynamic difficulty, the environment must
                    # poll the manager or use a shared state.
                    logger.info(
                        "Curriculum advanced to stage %d (%s) at iteration %d",
                        new_stage.difficulty, new_stage.name, iteration,
                    )

            # Log curriculum state as a metric
            result["curriculum/stage"] = self.manager.stage_index()
            result["curriculum/stage_name"] = self.manager.current_stage().name
            result["curriculum/difficulty"] = self.manager.current_stage().difficulty
            result["curriculum/iterations_at_stage"] = self.manager.iterations_at_stage()

            self._last_stage_idx = self.manager.stage_index()

    return CurriculumCallback(manager)


# ======================================================================
# Utility: merge curriculum features into env_config
# ======================================================================
def apply_curriculum_to_env_config(
    env_config: Dict[str, Any],
    manager: CurriculumManager,
) -> Dict[str, Any]:
    """
    Merge the current curriculum stage's features into an env_config dict.

    Returns a new dict (does not mutate the input).
    """
    if not manager.config.enabled:
        return dict(env_config)

    stage = manager.current_stage()
    merged = dict(env_config)
    merged["difficulty"] = stage.difficulty
    merged["curriculum_stage"] = stage.name

    # Merge enabled_features into a top-level key for the environment to read
    existing_features = merged.get("enabled_features", {})
    merged_features = dict(existing_features)
    merged_features.update(stage.enabled_features)
    merged["enabled_features"] = merged_features

    return merged


# ======================================================================
# Standalone test
# ======================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing CurriculumManager...")
    print("=" * 70)

    # Test 1: Default config
    print("\n[1/5] Default config (curriculum disabled)")
    config = CurriculumConfig()
    manager = CurriculumManager(config)
    assert not config.enabled
    assert manager.current_stage().name == "tile_efficiency"
    print(f"  ✅ Default stage: {manager.current_stage().name}")

    # Test 2: Fixed iteration advancement
    print("\n[2/5] Fixed iteration advancement")
    config = CurriculumConfig(
        enabled=True,
        criteria=[TransitionCriteria(mode="fixed", min_iterations=3)],
    )
    manager = CurriculumManager(config)

    for i in range(10):
        manager.update({"episode_reward_mean": float(i)})
        if manager.should_advance():
            manager.advance()
        print(f"  iter {i}: stage={manager.current_stage().name}, "
              f"iters_at_stage={manager.iterations_at_stage()}")

    assert manager.stage_index() == 3  # advanced 3 times (stages 0→1→2→3)
    print(f"  ✅ Final stage: {manager.current_stage().name}")

    # Test 3: Threshold advancement
    print("\n[3/5] Threshold advancement")
    config = CurriculumConfig(
        enabled=True,
        criteria=[TransitionCriteria(
            mode="threshold",
            min_iterations=1,
            metric_name="episode_reward_mean",
            metric_threshold=5.0,
        )],
    )
    manager = CurriculumManager(config)

    # Feed increasing metrics
    for reward in [1.0, 3.0, 6.0, 10.0, 15.0]:
        manager.update({"episode_reward_mean": reward})
        if manager.should_advance():
            manager.advance()
        print(f"  reward={reward}: stage={manager.current_stage().name}")

    # Should have advanced once (at reward=6.0)
    assert manager.stage_index() == 1
    print(f"  ✅ Advanced at threshold 5.0")

    # Test 4: Combined mode
    print("\n[4/5] Combined mode (min_iterations AND threshold)")
    config = CurriculumConfig(
        enabled=True,
        criteria=[TransitionCriteria(
            mode="combined",
            min_iterations=3,
            metric_name="episode_reward_mean",
            metric_threshold=10.0,
        )],
    )
    manager = CurriculumManager(config)

    # High reward but not enough iterations
    for _ in range(2):
        manager.update({"episode_reward_mean": 100.0})
        assert not manager.should_advance()
    print(f"  ✅ High reward, low iterations: no advance")

    # Enough iterations but low reward
    manager = CurriculumManager(config)
    for _ in range(5):
        manager.update({"episode_reward_mean": 1.0})
        assert not manager.should_advance()
    print(f"  ✅ Low reward, enough iterations: no advance")

    # Both conditions met
    manager = CurriculumManager(config)
    for _ in range(3):
        manager.update({"episode_reward_mean": 1.0})
    for _ in range(2):
        manager.update({"episode_reward_mean": 15.0})
        if manager.should_advance():
            manager.advance()
            break
    assert manager.stage_index() == 1
    print(f"  ✅ Both conditions met: advanced")

    # Test 5: Serialization
    print("\n[5/5] State dict serialization")
    state = manager.state_dict()
    new_manager = CurriculumManager(config)
    new_manager.load_state_dict(state)
    assert new_manager.stage_index() == manager.stage_index()
    assert new_manager.total_iterations() == manager.total_iterations()
    print(f"  ✅ State preserved across serialization")

    # Test 6: YAML loading
    print("\n[6/6] YAML config loading")
    import tempfile
    yaml_content = """
enabled: true
start_stage: 0
criteria:
  mode: fixed
  min_iterations: 5
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        yaml_path = f.name

    config = CurriculumConfig.from_yaml(yaml_path)
    assert config.enabled
    assert config.criteria[0].min_iterations == 5
    print(f"  ✅ YAML config loaded correctly")
    Path(yaml_path).unlink()

    print("\n" + "=" * 70)
    print("✅ All curriculum tests passed!")
    print("=" * 70)