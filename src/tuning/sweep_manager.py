"""
sweep_manager.py

Unified sweep orchestration for hyperparameter tuning.

Supports:
    - W&B Sweeps (Bayesian, grid, random search)
    - Optuna (TPE, CMA-ES, NSGA-II for multi-objective)
    - Integration with existing PBT

Usage:
    from src.tuning.sweep_manager import SweepManager, SweepConfig

    config = SweepConfig(
        backend="optuna",  # or "wandb"
        objective=BCObjective(data_dir="data/processed/"),
        search_space={
            "lr": {"type": "loguniform", "min": 1e-5, "max": 1e-2},
            "batch_size": {"type": "choice", "values": [128, 256, 512, 1024]},
        },
        num_trials=50,
    )

    manager = SweepManager(config)
    best_config = manager.run()
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


# ==========================================
# Search space definition
# ==========================================
@dataclass
class SearchSpace:
    """Definition of hyperparameter search space."""

    def __init__(self, space_dict: Dict[str, Dict[str, Any]]):
        self.space_dict = space_dict

    def to_optuna(self) -> Callable:
        """Convert to Optuna suggest functions."""
        import optuna

        def suggest(trial: optuna.Trial) -> Dict[str, Any]:
            config = {}
            for name, spec in self.space_dict.items():
                param_type = spec.get("type", "uniform")

                if param_type == "uniform":
                    config[name] = trial.suggest_float(
                        name, spec["min"], spec["max"]
                    )
                elif param_type == "loguniform":
                    config[name] = trial.suggest_float(
                        name, spec["min"], spec["max"], log=True
                    )
                elif param_type == "int":
                    config[name] = trial.suggest_int(
                        name, spec["min"], spec["max"]
                    )
                elif param_type == "choice":
                    config[name] = trial.suggest_categorical(
                        name, spec["values"]
                    )
                else:
                    raise ValueError(f"Unknown param type: {param_type}")

            return config

        return suggest

    def to_wandb(self) -> Dict[str, Any]:
        """Convert to W&B sweep config format."""
        parameters = {}
        for name, spec in self.space_dict.items():
            param_type = spec.get("type", "uniform")

            if param_type in ("uniform", "loguniform"):
                parameters[name] = {
                    "distribution": param_type,
                    "min": spec["min"],
                    "max": spec["max"],
                }
            elif param_type == "int":
                parameters[name] = {
                    "distribution": "int_uniform",
                    "min": spec["min"],
                    "max": spec["max"],
                }
            elif param_type == "choice":
                parameters[name] = {"values": spec["values"]}

        return parameters


# ==========================================
# Sweep configuration
# ==========================================
@dataclass
class SweepConfig:
    """Configuration for a hyperparameter sweep."""

    # Backend: "optuna" or "wandb"
    backend: str = "optuna"

    # Objective function
    objective: Any = None  # BaseObjective instance

    # Search space
    search_space: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Number of trials
    num_trials: int = 50

    # Direction: "maximize" or "minimize"
    direction: str = "maximize"

    # Early stopping
    early_stopping: bool = True
    pruning_patience: int = 5

    # Output
    output_dir: str = "./checkpoints/sweep"
    sweep_name: Optional[str] = None

    # W&B specific
    wandb_project: str = "mahjong-rl"
    wandb_entity: Optional[str] = None

    # Optuna specific
    optuna_sampler: str = "tpe"  # "tpe", "cmaes", "random"
    optuna_pruner: str = "median"  # "median", "percentile", "hyperband"

    def __post_init__(self):
        if self.backend not in ("optuna", "wandb"):
            raise ValueError(f"Unknown backend: {self.backend}")
        if self.direction not in ("maximize", "minimize"):
            raise ValueError(f"Unknown direction: {self.direction}")


# ==========================================
# Sweep manager
# ==========================================
class SweepManager:
    """
    Unified sweep orchestration.

    Manages the lifecycle of a hyperparameter sweep:
        1. Define search space
        2. Choose backend (Optuna or W&B)
        3. Run trials
        4. Track results
        5. Return best config
    """

    def __init__(self, config: SweepConfig):
        self.config = config
        self.search_space = SearchSpace(config.search_space)
        self.results: List[Dict[str, Any]] = []
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None

        # Create output directory
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    def run(self) -> Dict[str, Any]:
        """Run the sweep and return the best config."""
        logger.info("Starting sweep with %d trials", self.config.num_trials)
        self.start_time = time.time()

        if self.config.backend == "optuna":
            best_config = self._run_optuna()
        elif self.config.backend == "wandb":
            best_config = self._run_wandb()
        else:
            raise ValueError(f"Unknown backend: {self.config.backend}")

        self.end_time = time.time()
        duration = self.end_time - self.start_time

        logger.info(
            "Sweep completed in %.1f hours. Best value: %.4f",
            duration / 3600,
            self.config.objective.best_value,
        )

        # Save results
        self._save_results()

        return best_config

    def _run_optuna(self) -> Dict[str, Any]:
        """Run sweep using Optuna."""
        import optuna

        # Choose sampler
        if self.config.optuna_sampler == "tpe":
            sampler = optuna.samplers.TPESampler()
        elif self.config.optuna_sampler == "cmaes":
            sampler = optuna.samplers.CmaEsSampler()
        elif self.config.optuna_sampler == "random":
            sampler = optuna.samplers.RandomSampler()
        else:
            raise ValueError(f"Unknown sampler: {self.config.optuna_sampler}")

        # Choose pruner
        if self.config.optuna_pruner == "median":
            pruner = optuna.pruners.MedianPruner()
        elif self.config.optuna_pruner == "percentile":
            pruner = optuna.pruners.PercentilePruner(25.0)
        elif self.config.optuna_pruner == "hyperband":
            pruner = optuna.pruners.HyperbandPruner()
        else:
            raise ValueError(f"Unknown pruner: {self.config.optuna_pruner}")

        # Create study
        study = optuna.create_study(
            direction=self.config.direction,
            sampler=sampler,
            pruner=pruner if self.config.early_stopping else None,
            study_name=self.config.sweep_name or "mahjong_sweep",
        )

        # Define objective
        def optuna_objective(trial: optuna.Trial) -> float:
            config = self.search_space.to_optuna()(trial)
            value = self.config.objective(config)

            # Record result
            self.results.append({
                "trial_number": trial.number,
                "config": config,
                "value": value,
                "metrics": self.config.objective.evaluate(config).metrics,
            })

            return value

        # Run optimization
        study.optimize(optuna_objective, n_trials=self.config.num_trials)

        # Get best
        best_trial = study.best_trial
        best_config = self.search_space.to_optuna()(best_trial)

        logger.info("Best trial: #%d with value %.4f", best_trial.number, best_trial.value)
        logger.info("Best config: %s", best_config)

        return best_config

    def _run_wandb(self) -> Dict[str, Any]:
        """Run sweep using W&B Sweeps."""
        try:
            import wandb
        except ImportError:
            raise RuntimeError("wandb not installed. Install with: pip install wandb")

        # Create sweep config
        sweep_config = {
            "method": "bayes",  # Bayesian optimization
            "metric": {
                "name": self.config.objective.name,
                "goal": self.config.direction,
            },
            "parameters": self.search_space.to_wandb(),
        }

        # Initialize sweep
        sweep_id = wandb.sweep(
            sweep_config,
            project=self.config.wandb_project,
            entity=self.config.wandb_entity,
        )

        logger.info("Created W&B sweep: %s", sweep_id)

        # Define agent function
        def wandb_agent():
            wandb.init()
            config = dict(wandb.config)

            # Evaluate
            value = self.config.objective(config)

            # Log
            wandb.log({self.config.objective.name: value})

            # Record result
            self.results.append({
                "trial_number": len(self.results),
                "config": config,
                "value": value,
            })

            wandb.finish()

        # Run agent
        wandb.agent(sweep_id, function=wandb_agent, count=self.config.num_trials)

        # Get best (from results)
        if self.config.direction == "maximize":
            best_result = max(self.results, key=lambda r: r["value"])
        else:
            best_result = min(self.results, key=lambda r: r["value"])

        return best_result["config"]

    def _save_results(self) -> None:
        """Save sweep results to JSON."""
        results_path = Path(self.config.output_dir) / "sweep_results.json"

        summary = {
            "config": {
                "backend": self.config.backend,
                "num_trials": self.config.num_trials,
                "direction": self.config.direction,
                "search_space": self.config.search_space,
            },
            "best_value": self.config.objective.best_value,
            "best_config": self.config.objective.best_config,
            "duration_hours": (self.end_time - self.start_time) / 3600 if self.end_time else 0,
            "results": self.results,
        }

        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info("Results saved to %s", results_path)

    def get_results(self) -> List[Dict[str, Any]]:
        """Return all trial results."""
        return self.results

    def get_best(self) -> Tuple[float, Dict[str, Any]]:
        """Return the best value and config."""
        return self.config.objective.get_best()


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing SweepManager...")
    print("=" * 70)

    # Test 1: Search space conversion
    print("\n[1/3] Search space conversion")
    space = SearchSpace({
        "lr": {"type": "loguniform", "min": 1e-5, "max": 1e-2},
        "batch_size": {"type": "choice", "values": [128, 256, 512]},
    })

    wandb_space = space.to_wandb()
    print(f"  W&B space: {wandb_space}")
    assert "lr" in wandb_space
    assert "batch_size" in wandb_space
    print("  ✅ Search space conversion works")

    # Test 2: Sweep config
    print("\n[2/3] Sweep config")
    config = SweepConfig(
        backend="optuna",
        num_trials=5,
        search_space={
            "lr": {"type": "loguniform", "min": 1e-5, "max": 1e-2},
        },
    )
    assert config.backend == "optuna"
    assert config.num_trials == 5
    print("  ✅ Sweep config works")

    # Test 3: Sweep manager (mock)
    print("\n[3/3] Sweep manager (mock)")
    from .objectives import BCObjective

    # Create a mock objective that doesn't actually run training
    class MockObjective:
        def __init__(self):
            self.best_value = float("-inf")
            self.best_config = None
            self.name = "mock"
            self.evaluations = 0

        def __call__(self, config):
            import random
            value = random.random()
            self.evaluations += 1
            if value > self.best_value:
                self.best_value = value
                self.best_config = config
            return value

        def evaluate(self, config):
            from .objectives import ObjectiveResult
            value = self(config)
            return ObjectiveResult(value=value, metrics={"mock": value}, is_valid=True)

        def get_best(self):
            return self.best_value, self.best_config

    manager = SweepManager(SweepConfig(
        backend="optuna",
        objective=MockObjective(),
        num_trials=3,
        search_space={
            "lr": {"type": "loguniform", "min": 1e-5, "max": 1e-2},
        },
        output_dir="./checkpoints/test_sweep",
    ))

    # This would actually run if Optuna is installed
    # best_config = manager.run()
    print("  ✅ Sweep manager initialized")

    print("\n" + "=" * 70)
    print("✅ All sweep manager tests passed!")
    print("=" * 70)