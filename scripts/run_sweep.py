"""
run_sweep.py

Main entry point for running hyperparameter sweeps.

Usage:
    # BC hyperparameter sweep
    python scripts/run_sweep.py --config configs/sweeps/bc_sweep.yaml

    # Architecture comparison
    python scripts/run_sweep.py --config configs/sweeps/architecture_sweep.yaml

    # Reward weight tuning (requires mjx!)
    python scripts/run_sweep.py --config configs/sweeps/reward_sweep.yaml

    # Custom objective
    python scripts/run_sweep.py --objective bc --num_trials 30
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tuning.objectives import BCObjective, RLObjective, MahjongObjective
from src.tuning.sweep_manager import SweepConfig, SweepManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_sweep_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_objective(sweep_cfg: dict):
    """Create the appropriate objective based on sweep config."""
    objective_name = sweep_cfg.get("objective", "bc_val_accuracy")

    if objective_name == "bc_val_accuracy":
        training_cfg = sweep_cfg.get("training", {})
        return BCObjective(
            data_dir=training_cfg.get("data_dir", "./data/processed"),
            output_dir=training_cfg.get("output_dir", "./checkpoints/sweep/bc"),
            epochs=training_cfg.get("epochs", 15),
            timeout_seconds=training_cfg.get("timeout_seconds", 3600),
        )
    elif objective_name == "rl_episode_reward":
        training_cfg = sweep_cfg.get("training", {})
        return RLObjective(
            config_file=training_cfg.get("config_file", "./configs/pbt_config.yaml"),
            num_samples=training_cfg.get("num_samples", 2),
            max_iterations=training_cfg.get("max_iterations", 10),
            timeout_seconds=training_cfg.get("timeout_seconds", 7200),
        )
    elif objective_name == "tenhou_pt":
        eval_cfg = sweep_cfg.get("evaluation", {})
        return MahjongObjective(
            checkpoint_path=eval_cfg.get("checkpoint_path", "./checkpoints/sweep/reward/best/"),
            num_games=eval_cfg.get("num_games", 200),
            engine=eval_cfg.get("engine", "mjx"),
            timeout_seconds=sweep_cfg.get("training", {}).get("timeout_seconds", 14400),
        )
    else:
        raise ValueError(f"Unknown objective: {objective_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run hyperparameter sweep")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to sweep config YAML")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print config and exit without running")
    args = parser.parse_args()

    # Load config
    sweep_cfg = load_sweep_config(args.config)

    print("=" * 70)
    print(f"🔍 Hyperparameter Sweep: {sweep_cfg.get('name', 'unnamed')}")
    print("=" * 70)
    print(f"Objective: {sweep_cfg.get('objective')}")
    print(f"Direction: {sweep_cfg.get('direction')}")
    print(f"Backend: {sweep_cfg.get('backend')}")
    print(f"Trials: {sweep_cfg.get('optuna', {}).get('n_trials', sweep_cfg.get('wandb', {}).get('n_trials', 50))}")
    print(f"Search space: {len(sweep_cfg.get('search_space', {}))} hyperparameters")
    print("=" * 70)

    if args.dry_run:
        print("\nDry run — exiting without executing sweep.")
        return 0

    # Create objective
    objective = create_objective(sweep_cfg)

    # Create sweep config
    optuna_cfg = sweep_cfg.get("optuna", {})
    wandb_cfg = sweep_cfg.get("wandb", {})

    sweep_config = SweepConfig(
        backend=sweep_cfg.get("backend", "optuna"),
        objective=objective,
        search_space=sweep_cfg.get("search_space", {}),
        num_trials=optuna_cfg.get("n_trials", wandb_cfg.get("n_trials", 50)),
        direction=sweep_cfg.get("direction", "maximize"),
        early_stopping=sweep_cfg.get("early_stopping", {}).get("enabled", True),
        output_dir=sweep_cfg.get("training", {}).get("output_dir", "./checkpoints/sweep"),
        sweep_name=sweep_cfg.get("name"),
        wandb_project=wandb_cfg.get("project", "mahjong-rl"),
        optuna_sampler=optuna_cfg.get("sampler", "tpe"),
        optuna_pruner=optuna_cfg.get("pruner", "median"),
    )

    # Run sweep
    manager = SweepManager(sweep_config)

    try:
        best_config = manager.run()

        print("\n" + "=" * 70)
        print("✅ Sweep completed!")
        print("=" * 70)
        print(f"Best value: {objective.best_value:.4f}")
        print(f"Best config: {best_config}")
        print(f"Results saved to: {sweep_config.output_dir}/sweep_results.json")
        print("=" * 70)

        # Analyze results
        from src.tuning.analysis import SweepAnalyzer
        analyzer = SweepAnalyzer(f"{sweep_config.output_dir}/sweep_results.json")
        analyzer.print_summary()

        return 0

    except KeyboardInterrupt:
        logger.warning("\nSweep interrupted by user.")
        return 130
    except Exception as e:
        logger.exception("Sweep failed: %s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())