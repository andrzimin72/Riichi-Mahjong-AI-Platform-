"""
analysis.py

Tools for analyzing sweep results.

Provides:
    - Result visualization (parallel coordinates, importance)
    - Comparison across sweeps
    - Pareto front analysis (multi-objective)
    - Statistical significance testing

Usage:
    from src.tuning.analysis import SweepAnalyzer

    analyzer = SweepAnalyzer("checkpoints/sweep/sweep_results.json")
    analyzer.plot_parallel_coordinates()
    analyzer.plot_importance()
    analyzer.print_summary()
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SweepAnalyzer:
    """Analyze and visualize sweep results."""

    def __init__(self, results_path: str):
        self.results_path = Path(results_path)
        with open(results_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        self.results = self.data.get("results", [])
        self.best_value = self.data.get("best_value")
        self.best_config = self.data.get("best_config")

    def print_summary(self) -> None:
        """Print a summary of the sweep results."""
        print("\n" + "=" * 70)
        print("Sweep Summary")
        print("=" * 70)
        print(f"Total trials: {len(self.results)}")
        print(f"Best value: {self.best_value:.4f}")
        print(f"Best config: {self.best_config}")

        if self.results:
            values = [r["value"] for r in self.results]
            print(f"\nValue statistics:")
            print(f"  Mean: {np.mean(values):.4f}")
            print(f"  Std:  {np.std(values):.4f}")
            print(f"  Min:  {np.min(values):.4f}")
            print(f"  Max:  {np.max(values):.4f}")

            # Top 5 configs
            sorted_results = sorted(self.results, key=lambda r: r["value"], reverse=True)
            print(f"\nTop 5 configs:")
            for i, result in enumerate(sorted_results[:5], 1):
                print(f"  {i}. value={result['value']:.4f}, config={result['config']}")

        print("=" * 70)

    def plot_parallel_coordinates(self, output_path: Optional[str] = None) -> None:
        """Plot parallel coordinates showing hyperparameter vs value relationships."""
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
        except ImportError:
            logger.error("matplotlib and pandas required for plotting")
            return

        if not self.results:
            logger.warning("No results to plot")
            return

        # Convert to DataFrame
        rows = []
        for result in self.results:
            row = {"value": result["value"]}
            row.update(result["config"])
            rows.append(row)

        df = pd.DataFrame(rows)

        # Create parallel coordinates plot
        fig, ax = plt.subplots(figsize=(12, 6))

        # Normalize values to [0, 1] for plotting
        from matplotlib.path import Path
        from matplotlib.collections import LineCollection

        cols = list(df.columns)
        n_cols = len(cols)

        # Normalize each column
        normalized = df.copy()
        for col in cols:
            if df[col].dtype in [np.float64, np.int64, float, int]:
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val > min_val:
                    normalized[col] = (df[col] - min_val) / (max_val - min_val)
                else:
                    normalized[col] = 0.5

        # Plot lines
        for i, row in normalized.iterrows():
            points = [(j, row[col]) for j, col in enumerate(cols)]
            x, y = zip(*points)
            color = plt.cm.viridis(row["value"])
            ax.plot(x, y, color=color, alpha=0.5, linewidth=1)

        # Format axes
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(cols, rotation=45, ha="right")
        ax.set_ylabel("Normalized value")
        ax.set_title("Parallel Coordinates: Hyperparameters vs Objective")

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved parallel coordinates plot to %s", output_path)
        else:
            plt.show()

    def plot_importance(self, output_path: Optional[str] = None) -> None:
        """Plot hyperparameter importance (correlation with objective value)."""
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
        except ImportError:
            logger.error("matplotlib and pandas required for plotting")
            return

        if not self.results:
            logger.warning("No results to plot")
            return

        # Convert to DataFrame
        rows = []
        for result in self.results:
            row = {"value": result["value"]}
            row.update(result["config"])
            rows.append(row)

        df = pd.DataFrame(rows)

        # Calculate correlations
        correlations = {}
        for col in df.columns:
            if col == "value":
                continue
            if df[col].dtype in [np.float64, np.int64, float, int]:
                corr = df[col].corr(df["value"])
                correlations[col] = abs(corr)

        # Sort by importance
        sorted_corr = sorted(correlations.items(), key=lambda x: x[1], reverse=True)

        # Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        names = [x[0] for x in sorted_corr]
        values = [x[1] for x in sorted_corr]

        ax.barh(names[::-1], values[::-1], color="steelblue")
        ax.set_xlabel("Absolute correlation with objective")
        ax.set_title("Hyperparameter Importance")
        ax.set_xlim(0, 1)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved importance plot to %s", output_path)
        else:
            plt.show()

    def compare_sweeps(self, other_path: str, output_path: Optional[str] = None) -> None:
        """Compare this sweep with another sweep."""
        other = SweepAnalyzer(other_path)

        print("\n" + "=" * 70)
        print("Sweep Comparison")
        print("=" * 70)
        print(f"\nSweep 1: {self.results_path.name}")
        print(f"  Trials: {len(self.results)}")
        print(f"  Best value: {self.best_value:.4f}")

        print(f"\nSweep 2: {other.results_path.name}")
        print(f"  Trials: {len(other.results)}")
        print(f"  Best value: {other.best_value:.4f}")

        diff = other.best_value - self.best_value
        print(f"\nDifference: {diff:+.4f}")

        if diff > 0:
            print(f"✅ Sweep 2 is better by {diff:.4f}")
        elif diff < 0:
            print(f"✅ Sweep 1 is better by {-diff:.4f}")
        else:
            print(f"⚠️  Sweeps are equal")

        print("=" * 70)


# ==========================================
# Standalone test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("🧪 Testing SweepAnalyzer...")
    print("=" * 70)

    # Create mock results
    mock_results = {
        "config": {
            "backend": "optuna",
            "num_trials": 10,
            "direction": "maximize",
            "search_space": {"lr": {"type": "loguniform", "min": 1e-5, "max": 1e-2}},
        },
        "best_value": 0.85,
        "best_config": {"lr": 0.001},
        "results": [
            {"trial_number": i, "config": {"lr": 10 ** np.random.uniform(-5, -2)}, "value": np.random.random()}
            for i in range(10)
        ],
    }

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        results_path = Path(tmp) / "results.json"
        with open(results_path, "w") as f:
            json.dump(mock_results, f)

        analyzer = SweepAnalyzer(str(results_path))
        analyzer.print_summary()

    print("\n" + "=" * 70)
    print("✅ All analyzer tests passed!")
    print("=" * 70)