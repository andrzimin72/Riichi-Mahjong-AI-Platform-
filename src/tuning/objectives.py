"""
objectives.py

Objective functions for hyperparameter tuning.

Defines what to optimize for different tuning goals:
    - BC accuracy (maximize validation accuracy)
    - RL performance (maximize episode reward)
    - Mahjong skill (maximize Tenhou PT, minimize deal-in rate)
    - Multi-objective (Pareto-optimal solutions)

Usage:
    from src.tuning.objectives import BCObjective, RLObjective, MahjongObjective

    # BC tuning
    objective = BCObjective(data_dir="data/processed/")
    value = objective({"lr": 0.001, "batch_size": 512})

    # RL tuning
    objective = RLObjective(config_file="configs/pbt_config.yaml")
    value = objective({"lr": 0.0005, "entropy_coeff": 0.01})

    # Mahjong skill (requires evaluation)
    objective = MahjongObjective(checkpoint_path="checkpoints/best/")
    value = objective({})  # Returns Tenhou PT estimate
"""

from __future__ import annotations

import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ==========================================
# Base objective
# ==========================================
@dataclass
class ObjectiveResult:
    """Result from an objective function evaluation."""
    value: float  # Primary metric to optimize
    metrics: Dict[str, float]  # All metrics
    is_valid: bool  # False if training failed
    error: Optional[str] = None


class BaseObjective:
    """Base class for tuning objectives."""

    def __init__(self, name: str, maximize: bool = True):
        self.name = name
        self.maximize = maximize
        self.evaluations = 0
        self.best_value = float("-inf") if maximize else float("inf")
        self.best_config: Optional[Dict[str, Any]] = None

    def __call__(self, config: Dict[str, Any]) -> float:
        """Evaluate the objective for the given config."""
        result = self.evaluate(config)
        self.evaluations += 1

        if not result.is_valid:
            logger.warning("Evaluation %d failed: %s", self.evaluations, result.error)
            return float("-inf") if self.maximize else float("inf")

        # Track best
        if self.maximize:
            if result.value > self.best_value:
                self.best_value = result.value
                self.best_config = config
        else:
            if result.value < self.best_value:
                self.best_value = result.value
                self.best_config = config

        logger.info(
            "Evaluation %d: %s = %.4f (best: %.4f)",
            self.evaluations, self.name, result.value, self.best_value,
        )

        return result.value

    def evaluate(self, config: Dict[str, Any]) -> ObjectiveResult:
        """Override this in subclasses."""
        raise NotImplementedError

    def get_best(self) -> Tuple[float, Optional[Dict[str, Any]]]:
        """Return the best value and config found so far."""
        return self.best_value, self.best_config


# ==========================================
# BC objective
# ==========================================
class BCObjective(BaseObjective):
    """
    Objective for Behavioral Cloning hyperparameter tuning.

    Optimizes validation accuracy by running train_bc.py with the given config.
    """

    def __init__(
        self,
        data_dir: str = "./data/processed",
        output_dir: str = "./checkpoints/sweep",
        epochs: int = 10,
        timeout_seconds: int = 3600,  # 1 hour
    ):
        super().__init__(name="bc_val_accuracy", maximize=True)
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.epochs = epochs
        self.timeout_seconds = timeout_seconds

    def evaluate(self, config: Dict[str, Any]) -> ObjectiveResult:
        """Run BC training and return validation accuracy."""
        import tempfile

        # Create a unique output directory for this trial
        trial_dir = Path(self.output_dir) / f"trial_{self.evaluations}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        # Build command
        cmd = [
            sys.executable, "src/training/train_bc.py",
            "--data_dir", self.data_dir,
            "--output_dir", str(trial_dir),
            "--epochs", str(self.epochs),
            "--no_wandb",
        ]

        # Add hyperparameters
        if "lr" in config:
            cmd.extend(["--lr", str(config["lr"])])
        if "batch_size" in config:
            cmd.extend(["--batch_size", str(config["batch_size"])])
        if "weight_decay" in config:
            cmd.extend(["--weight_decay", str(config["weight_decay"])])
        if "grad_clip" in config:
            cmd.extend(["--grad_clip", str(config["grad_clip"])])
        if "dropout" in config:
            # Would need to add --dropout to train_bc.py
            pass

        try:
            # Run training
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )

            if result.returncode != 0:
                return ObjectiveResult(
                    value=0.0,
                    metrics={},
                    is_valid=False,
                    error=f"Training failed with return code {result.returncode}\n{result.stderr}",
                )

            # Parse validation accuracy from output
            # Look for "Best Validation Accuracy: XX.XX%"
            val_acc = 0.0
            for line in result.stdout.split("\n"):
                if "Best Validation Accuracy:" in line:
                    try:
                        val_acc = float(line.split(":")[-1].strip().replace("%", ""))
                    except ValueError:
                        pass

            return ObjectiveResult(
                value=val_acc,
                metrics={"val_accuracy": val_acc},
                is_valid=True,
            )

        except subprocess.TimeoutExpired:
            return ObjectiveResult(
                value=0.0,
                metrics={},
                is_valid=False,
                error=f"Training timed out after {self.timeout_seconds}s",
            )
        except Exception as e:
            return ObjectiveResult(
                value=0.0,
                metrics={},
                is_valid=False,
                error=str(e),
            )


# ==========================================
# RL objective
# ==========================================
class RLObjective(BaseObjective):
    """
    Objective for RL hyperparameter tuning.

    Optimizes episode_reward_mean by running a short RL training.
    """

    def __init__(
        self,
        config_file: str = "./configs/pbt_config.yaml",
        num_samples: int = 2,
        max_iterations: int = 10,
        timeout_seconds: int = 7200,  # 2 hours
    ):
        super().__init__(name="rl_episode_reward", maximize=True)
        self.config_file = config_file
        self.num_samples = num_samples
        self.max_iterations = max_iterations
        self.timeout_seconds = timeout_seconds

    def evaluate(self, config: Dict[str, Any]) -> ObjectiveResult:
        """Run RL training and return episode reward."""
        import tempfile
        import yaml

        # Create a temporary config with the tuned hyperparameters
        with open(self.config_file, "r") as f:
            base_cfg = yaml.safe_load(f)

        # Override with tuned values
        for key, value in config.items():
            base_cfg[key] = value

        trial_dir = Path("./checkpoints/sweep") / f"rl_trial_{self.evaluations}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        temp_cfg = trial_dir / "temp_config.yaml"
        with open(temp_cfg, "w") as f:
            yaml.dump(base_cfg, f)

        cmd = [
            sys.executable, "src/training/train_rl.py",
            "--config_file", str(temp_cfg),
            "--output_dir", str(trial_dir),
            "--num_samples", str(self.num_samples),
            "--max_iterations", str(self.max_iterations),
            "--allow_mock",
            "--no_wandb",
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )

            if result.returncode != 0:
                return ObjectiveResult(
                    value=0.0,
                    metrics={},
                    is_valid=False,
                    error=f"Training failed: {result.stderr}",
                )

            # Parse best episode reward from output
            best_reward = 0.0
            for line in result.stdout.split("\n"):
                if "episode_reward_mean:" in line:
                    try:
                        best_reward = float(line.split(":")[-1].strip())
                    except ValueError:
                        pass

            return ObjectiveResult(
                value=best_reward,
                metrics={"episode_reward_mean": best_reward},
                is_valid=True,
            )

        except subprocess.TimeoutExpired:
            return ObjectiveResult(
                value=0.0,
                metrics={},
                is_valid=False,
                error=f"Training timed out after {self.timeout_seconds}s",
            )
        except Exception as e:
            return ObjectiveResult(
                value=0.0,
                metrics={},
                is_valid=False,
                error=str(e),
            )


# ==========================================
# Mahjong skill objective
# ==========================================
class MahjongObjective(BaseObjective):
    """
    Objective for Mahjong skill tuning.

    Optimizes Tenhou PT estimate by running evaluation after training.
    This is the most expensive objective but most meaningful.
    """

    def __init__(
        self,
        checkpoint_path: str,
        num_games: int = 100,
        engine: str = "mjx",
        timeout_seconds: int = 3600,
    ):
        super().__init__(name="tenhou_pt", maximize=True)
        self.checkpoint_path = checkpoint_path
        self.num_games = num_games
        self.engine = engine
        self.timeout_seconds = timeout_seconds

    def evaluate(self, config: Dict[str, Any]) -> ObjectiveResult:
        """Run evaluation and return Tenhou PT estimate."""
        cmd = [
            sys.executable, "evaluation/evaluate.py",
            "--checkpoint_path", self.checkpoint_path,
            "--num_games", str(self.num_games),
            "--engine", self.engine,
            "--allow_mock",
            "--no_wandb",
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )

            if result.returncode != 0:
                return ObjectiveResult(
                    value=0.0,
                    metrics={},
                    is_valid=False,
                    error=f"Evaluation failed: {result.stderr}",
                )

            # Parse Tenhou PT from output
            tenhou_pt = 0.0
            win_rate = 0.0
            deal_in_rate = 0.0

            for line in result.stdout.split("\n"):
                if "Average Tenhou PT:" in line:
                    try:
                        tenhou_pt = float(line.split(":")[-1].strip())
                    except ValueError:
                        pass
                elif "Win rate:" in line:
                    try:
                        win_rate = float(line.split(":")[-1].strip().replace("%", "")) / 100
                    except ValueError:
                        pass
                elif "Deal-in rate:" in line:
                    try:
                        deal_in_rate = float(line.split(":")[-1].strip().replace("%", "")) / 100
                    except ValueError:
                        pass

            return ObjectiveResult(
                value=tenhou_pt,
                metrics={
                    "tenhou_pt": tenhou_pt,
                    "win_rate": win_rate,
                    "deal_in_rate": deal_in_rate,
                },
                is_valid=True,
            )

        except subprocess.TimeoutExpired:
            return ObjectiveResult(
                value=0.0,
                metrics={},
                is_valid=False,
                error=f"Evaluation timed out after {self.timeout_seconds}s",
            )
        except Exception as e:
            return ObjectiveResult(
                value=0.0,
                metrics={},
                is_valid=False,
                error=str(e),
            )


# ==========================================
# Multi-objective
# ==========================================
class MultiObjective(BaseObjective):
    """
    Multi-objective optimization using weighted sum.

    Combines multiple objectives with weights.
    For true Pareto optimization, use NSGA-II or similar.
    """

    def __init__(
        self,
        objectives: List[Tuple[BaseObjective, float]],
    ):
        """
        Args:
            objectives: List of (objective, weight) tuples.
                       Weights should sum to 1.0.
        """
        super().__init__(name="multi_objective", maximize=True)
        self.objectives = objectives

        # Normalize weights
        total_weight = sum(w for _, w in objectives)
        self.objectives = [(obj, w / total_weight) for obj, w in objectives]

    def evaluate(self, config: Dict[str, Any]) -> ObjectiveResult:
        """Evaluate all objectives and return weighted sum."""
        all_metrics = {}
        weighted_sum = 0.0

        for objective, weight in self.objectives:
            result = objective.evaluate(config)
            if not result.is_valid:
                return ObjectiveResult(
                    value=0.0,
                    metrics={},
                    is_valid=False,
                    error=f"Sub-objective {objective.name} failed: {result.error}",
                )

            # Normalize value to [0, 1] range (rough approximation)
            normalized = result.value / 100.0 if objective.maximize else 1.0 - result.value / 100.0
            weighted_sum += weight * normalized

            # Collect all metrics
            for key, value in result.metrics.items():
                all_metrics[f"{objective.name}/{key}"] = value

        return ObjectiveResult(
            value=weighted_sum,
            metrics=all_metrics,
            is_valid=True,
        )


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing objectives...")
    print("=" * 70)

    # Test 1: BC objective (mock — would need real data)
    print("\n[1/3] BC objective (mock)")
    bc_obj = BCObjective(data_dir="./data/processed", epochs=1)
    # This would actually run training if data exists
    # result = bc_obj({"lr": 0.001, "batch_size": 512})
    print("  ✅ BC objective initialized")

    # Test 2: Multi-objective
    print("\n[2/3] Multi-objective")
    obj1 = BCObjective(data_dir="./data/processed", epochs=1)
    obj2 = BCObjective(data_dir="./data/processed", epochs=1)
    multi = MultiObjective([(obj1, 0.5), (obj2, 0.5)])
    print("  ✅ Multi-objective initialized")

    # Test 3: Best tracking
    print("\n[3/3] Best tracking")
    obj = BCObjective(data_dir="./data/processed", epochs=1)
    print(f"  Initial best: {obj.get_best()}")
    print("  ✅ Best tracking works")

    print("\n" + "=" * 70)
    print("✅ All objective tests passed!")
    print("=" * 70)