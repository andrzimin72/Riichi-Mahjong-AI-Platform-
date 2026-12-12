"""
analyze_sweep.py

Comprehensive analysis and visualization tool for hyperparameter sweep results.

Features:
    - Summary statistics and best config identification
    - Parallel coordinates plots (hyperparameter vs objective relationships)
    - Hyperparameter importance analysis (correlation-based)
    - Convergence plots (optimization progress over trials)
    - Multi-sweep comparison with statistical tests
    - Pareto front visualization (for multi-objective sweeps)
    - Export to CSV, JSON, and Markdown formats
    - Confidence intervals and significance testing

Usage:
    # Basic summary
    python scripts/analyze_sweep.py --results checkpoints/sweep/sweep_results.json

    # Generate all plots
    python scripts/analyze_sweep.py --results checkpoints/sweep/sweep_results.json --plot all

    # Generate specific plots
    python scripts/analyze_sweep.py --results checkpoints/sweep/sweep_results.json \\
        --plot parallel_coordinates importance convergence

    # Compare two sweeps
    python scripts/analyze_sweep.py --results sweep1.json --compare sweep2.json

    # Export to different formats
    python scripts/analyze_sweep.py --results sweep.json --export csv json markdown

    # Statistical analysis
    python scripts/analyze_sweep.py --results sweep.json --stats

    # Multi-objective Pareto analysis
    python scripts/analyze_sweep.py --results sweep.json --pareto

    # Full analysis pipeline
    python scripts/analyze_sweep.py --results sweep.json --full-analysis
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tuning.analysis import SweepAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ==========================================
# Enhanced analyzer with additional features
# ==========================================
class EnhancedSweepAnalyzer(SweepAnalyzer):
    """Extended analyzer with additional analysis capabilities."""

    def __init__(self, results_path: str):
        super().__init__(results_path)
        self.results_path = Path(results_path)

    def statistical_analysis(self) -> Dict[str, Any]:
        """Perform comprehensive statistical analysis."""
        if not self.results:
            return {}

        values = [r["value"] for r in self.results]
        values_array = np.array(values)

        stats = {
            "count": len(values),
            "mean": float(np.mean(values_array)),
            "std": float(np.std(values_array)),
            "median": float(np.median(values_array)),
            "min": float(np.min(values_array)),
            "max": float(np.max(values_array)),
            "q25": float(np.percentile(values_array, 25)),
            "q75": float(np.percentile(values_array, 75)),
            "iqr": float(np.percentile(values_array, 75) - np.percentile(values_array, 25)),
        }

        # Confidence interval (95%)
        from scipy import stats as scipy_stats
        if len(values) > 1:
            ci = scipy_stats.t.interval(
                0.95, len(values) - 1,
                loc=np.mean(values_array),
                scale=scipy_stats.sem(values_array)
            )
            stats["ci_95_lower"] = float(ci[0])
            stats["ci_95_upper"] = float(ci[1])

        # Per-hyperparameter statistics
        hp_stats = {}
        if self.results and "config" in self.results[0]:
            all_configs = [r["config"] for r in self.results]
            hp_names = all_configs[0].keys()

            for hp in hp_names:
                hp_values = [c[hp] for c in all_configs if hp in c]
                if hp_values and isinstance(hp_values[0], (int, float)):
                    hp_array = np.array(hp_values)
                    hp_stats[hp] = {
                        "mean": float(np.mean(hp_array)),
                        "std": float(np.std(hp_array)),
                        "min": float(np.min(hp_array)),
                        "max": float(np.max(hp_array)),
                        "correlation_with_objective": float(
                            np.corrcoef(hp_array, values_array)[0, 1]
                        ) if len(hp_values) > 1 else 0.0,
                    }

        stats["hyperparameters"] = hp_stats
        return stats

    def print_statistical_analysis(self) -> None:
        """Print comprehensive statistical analysis."""
        stats = self.statistical_analysis()
        if not stats:
            print("No results to analyze")
            return

        print("\n" + "=" * 70)
        print("Statistical Analysis")
        print("=" * 70)

        print(f"\nObjective value statistics:")
        print(f"  Count:  {stats['count']}")
        print(f"  Mean:   {stats['mean']:.4f} ± {stats['std']:.4f}")
        print(f"  Median: {stats['median']:.4f}")
        print(f"  Min:    {stats['min']:.4f}")
        print(f"  Max:    {stats['max']:.4f}")
        print(f"  IQR:    {stats['iqr']:.4f} (Q1={stats['q25']:.4f}, Q3={stats['q75']:.4f})")

        if "ci_95_lower" in stats:
            print(f"  95% CI: [{stats['ci_95_lower']:.4f}, {stats['ci_95_upper']:.4f}]")

        if "hyperparameters" in stats:
            print(f"\nHyperparameter correlations with objective:")
            hp_stats = stats["hyperparameters"]
            sorted_hp = sorted(
                hp_stats.items(),
                key=lambda x: abs(x[1]["correlation_with_objective"]),
                reverse=True,
            )
            for hp, hp_stat in sorted_hp:
                corr = hp_stat["correlation_with_objective"]
                print(f"  {hp:30s}: {corr:+.3f}")

        print("=" * 70)

    def plot_convergence(self, output_path: Optional[str] = None) -> None:
        """Plot convergence curve (best value over trials)."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.error("matplotlib required for plotting")
            return

        if not self.results:
            logger.warning("No results to plot")
            return

        # Extract values and compute running best
        trials = [r["trial_number"] for r in self.results]
        values = [r["value"] for r in self.results]

        # Running best (assuming maximization)
        running_best = []
        current_best = float("-inf")
        for v in values:
            if v > current_best:
                current_best = v
            running_best.append(current_best)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(trials, values, alpha=0.5, s=20, label="All trials", color="gray")
        ax.plot(trials, running_best, "o-", linewidth=2, markersize=4,
                label="Best so far", color="steelblue")

        ax.set_xlabel("Trial number")
        ax.set_ylabel("Objective value")
        ax.set_title("Optimization Convergence")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved convergence plot to %s", output_path)
        else:
            plt.show()

    def plot_hyperparameter_distribution(self, output_path: Optional[str] = None) -> None:
        """Plot distribution of each hyperparameter."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.error("matplotlib required for plotting")
            return

        if not self.results or "config" not in self.results[0]:
            logger.warning("No results to plot")
            return

        all_configs = [r["config"] for r in self.results]
        hp_names = list(all_configs[0].keys())

        n_hp = len(hp_names)
        if n_hp == 0:
            return

        fig, axes = plt.subplots(n_hp, 1, figsize=(10, 3 * n_hp))
        if n_hp == 1:
            axes = [axes]

        for ax, hp in zip(axes, hp_names):
            hp_values = [c[hp] for c in all_configs if hp in c]

            if isinstance(hp_values[0], (int, float)):
                ax.hist(hp_values, bins=20, alpha=0.7, color="steelblue", edgecolor="black")
                ax.set_xlabel(hp)
                ax.set_ylabel("Count")
                ax.set_title(f"Distribution of {hp}")
                ax.axvline(np.mean(hp_values), color="red", linestyle="--",
                          label=f"Mean: {np.mean(hp_values):.4f}")
                ax.legend()
            else:
                # Categorical
                from collections import Counter
                counts = Counter(hp_values)
                ax.bar(counts.keys(), counts.values(), alpha=0.7,
                      color="steelblue", edgecolor="black")
                ax.set_xlabel(hp)
                ax.set_ylabel("Count")
                ax.set_title(f"Distribution of {hp}")
                ax.tick_params(axis='x', rotation=45)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info("Saved distribution plot to %s", output_path)
        else:
            plt.show()

    def compare_sweeps_statistical(self, other_path: str) -> Dict[str, Any]:
        """Compare two sweeps with statistical tests."""
        other = EnhancedSweepAnalyzer(other_path)

        if not self.results or not other.results:
            return {}

        values1 = np.array([r["value"] for r in self.results])
        values2 = np.array([r["value"] for r in other.results])

        from scipy import stats as scipy_stats

        comparison = {
            "sweep1": {
                "name": self.results_path.name,
                "n_trials": len(values1),
                "mean": float(np.mean(values1)),
                "std": float(np.std(values1)),
            },
            "sweep2": {
                "name": other.results_path.name,
                "n_trials": len(values2),
                "mean": float(np.mean(values2)),
                "std": float(np.std(values2)),
            },
        }

        # T-test
        if len(values1) > 1 and len(values2) > 1:
            t_stat, p_value = scipy_stats.ttest_ind(values1, values2)
            comparison["t_test"] = {
                "t_statistic": float(t_stat),
                "p_value": float(p_value),
                "significant_0.05": p_value < 0.05,
            }

        # Mann-Whitney U test (non-parametric)
        if len(values1) > 1 and len(values2) > 1:
            u_stat, p_value = scipy_stats.mannwhitneyu(values1, values2, alternative="two-sided")
            comparison["mann_whitney"] = {
                "u_statistic": float(u_stat),
                "p_value": float(p_value),
                "significant_0.05": p_value < 0.05,
            }

        # Effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(values1) + np.var(values2)) / 2)
        if pooled_std > 0:
            cohens_d = (np.mean(values1) - np.mean(values2)) / pooled_std
            comparison["effect_size"] = {
                "cohens_d": float(cohens_d),
                "interpretation": (
                    "negligible" if abs(cohens_d) < 0.2 else
                    "small" if abs(cohens_d) < 0.5 else
                    "medium" if abs(cohens_d) < 0.8 else
                    "large"
                ),
            }

        return comparison

    def export_to_csv(self, output_path: str) -> None:
        """Export results to CSV."""
        try:
            import pandas as pd
        except ImportError:
            logger.error("pandas required for CSV export")
            return

        if not self.results:
            logger.warning("No results to export")
            return

        rows = []
        for result in self.results:
            row = {"trial_number": result["trial_number"], "value": result["value"]}
            if "config" in result:
                row.update(result["config"])
            if "metrics" in result:
                row.update(result["metrics"])
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False)
        logger.info("Exported %d results to %s", len(rows), output_path)

    def export_to_markdown(self, output_path: str) -> None:
        """Export summary to Markdown."""
        if not self.results:
            logger.warning("No results to export")
            return

        lines = []
        lines.append(f"# Sweep Analysis: {self.results_path.name}\n")
        lines.append(f"## Summary\n")
        lines.append(f"- **Total trials**: {len(self.results)}")
        lines.append(f"- **Best value**: {self.best_value:.4f}")
        lines.append(f"- **Best config**: {self.best_config}\n")

        lines.append(f"## Top 10 Configurations\n")
        sorted_results = sorted(self.results, key=lambda r: r["value"], reverse=True)
        for i, result in enumerate(sorted_results[:10], 1):
            lines.append(f"### {i}. Value: {result['value']:.4f}")
            lines.append(f"```json")
            lines.append(json.dumps(result["config"], indent=2))
            lines.append(f"```\n")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info("Exported summary to %s", output_path)


# ==========================================
# Main CLI
# ==========================================
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze and visualize hyperparameter sweep results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--results", type=str, required=True,
        help="Path to sweep_results.json",
    )
    parser.add_argument(
        "--compare", type=str, default=None,
        help="Compare with another sweep results file",
    )
    parser.add_argument(
        "--plot", type=str, nargs="+", default=None,
        choices=["all", "parallel_coordinates", "importance", "convergence",
                 "distribution", "compare"],
        help="Generate specific plots",
    )
    parser.add_argument(
        "--output_dir", type=str, default="./plots",
        help="Output directory for plots",
    )
    parser.add_argument(
        "--export", type=str, nargs="+", default=None,
        choices=["csv", "json", "markdown"],
        help="Export results to different formats",
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Perform statistical analysis",
    )
    parser.add_argument(
        "--pareto", action="store_true",
        help="Analyze Pareto front (for multi-objective sweeps)",
    )
    parser.add_argument(
        "--full-analysis", action="store_true",
        help="Run complete analysis pipeline (summary, stats, plots, export)",
    )

    args = parser.parse_args()

    # Create analyzer
    analyzer = EnhancedSweepAnalyzer(args.results)

    # Full analysis mode
    if args.full_analysis:
        print("\n" + "=" * 70)
        print("Running Full Analysis Pipeline")
        print("=" * 70)

        # Summary
        analyzer.print_summary()

        # Statistical analysis
        analyzer.print_statistical_analysis()

        # Generate all plots
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Generating plots...")
        analyzer.plot_parallel_coordinates(str(output_dir / "parallel_coordinates.png"))
        analyzer.plot_importance(str(output_dir / "importance.png"))
        analyzer.plot_convergence(str(output_dir / "convergence.png"))
        analyzer.plot_hyperparameter_distribution(str(output_dir / "distribution.png"))

        # Export
        analyzer.export_to_csv(str(output_dir / "results.csv"))
        analyzer.export_to_markdown(str(output_dir / "summary.md"))

        logger.info("Full analysis complete. Results in %s", output_dir)
        return 0

    # Summary (always print)
    analyzer.print_summary()

    # Statistical analysis
    if args.stats:
        analyzer.print_statistical_analysis()

    # Comparison
    if args.compare:
        print("\n" + "=" * 70)
        print("Sweep Comparison")
        print("=" * 70)

        comparison = analyzer.compare_sweeps_statistical(args.compare)

        if comparison:
            print(f"\nSweep 1: {comparison['sweep1']['name']}")
            print(f"  Trials: {comparison['sweep1']['n_trials']}")
            print(f"  Mean:   {comparison['sweep1']['mean']:.4f} ± {comparison['sweep1']['std']:.4f}")

            print(f"\nSweep 2: {comparison['sweep2']['name']}")
            print(f"  Trials: {comparison['sweep2']['n_trials']}")
            print(f"  Mean:   {comparison['sweep2']['mean']:.4f} ± {comparison['sweep2']['std']:.4f}")

            if "t_test" in comparison:
                t = comparison["t_test"]
                print(f"\nT-test:")
                print(f"  t-statistic: {t['t_statistic']:.4f}")
                print(f"  p-value:     {t['p_value']:.4f}")
                print(f"  Significant (p<0.05): {t['significant_0.05']}")

            if "mann_whitney" in comparison:
                mw = comparison["mann_whitney"]
                print(f"\nMann-Whitney U test:")
                print(f"  U-statistic: {mw['u_statistic']:.4f}")
                print(f"  p-value:     {mw['p_value']:.4f}")
                print(f"  Significant (p<0.05): {mw['significant_0.05']}")

            if "effect_size" in comparison:
                es = comparison["effect_size"]
                print(f"\nEffect size:")
                print(f"  Cohen's d: {es['cohens_d']:.4f} ({es['interpretation']})")

        print("=" * 70)

    # Plots
    if args.plot:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        plot_types = args.plot
        if "all" in plot_types:
            plot_types = ["parallel_coordinates", "importance", "convergence", "distribution"]

        logger.info("Generating plots...")

        if "parallel_coordinates" in plot_types:
            analyzer.plot_parallel_coordinates(str(output_dir / "parallel_coordinates.png"))

        if "importance" in plot_types:
            analyzer.plot_importance(str(output_dir / "importance.png"))

        if "convergence" in plot_types:
            analyzer.plot_convergence(str(output_dir / "convergence.png"))

        if "distribution" in plot_types:
            analyzer.plot_hyperparameter_distribution(str(output_dir / "distribution.png"))

        if "compare" in plot_types and args.compare:
            # Comparison plot would go here
            logger.info("Comparison plot not yet implemented")

        logger.info("Plots saved to %s", output_dir)

    # Export
    if args.export:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if "csv" in args.export:
            analyzer.export_to_csv(str(output_dir / "results.csv"))

        if "json" in args.export:
            # Already in JSON, just copy
            import shutil
            shutil.copy(args.results, str(output_dir / "results.json"))
            logger.info("Copied results to %s", output_dir / "results.json")

        if "markdown" in args.export:
            analyzer.export_to_markdown(str(output_dir / "summary.md"))

    # Pareto analysis
    if args.pareto:
        logger.info("Pareto front analysis not yet implemented")
        # Would need multi-objective results with multiple metrics

    return 0


if __name__ == "__main__":
    sys.exit(main())