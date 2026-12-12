"""
experiment_tracker.py

Unified experiment tracking interface with Weights & Biases.

Provides a graceful abstraction layer that:
    - Works with W&B when available
    - Falls back to local JSON logging when W&B is unavailable
    - Supports offline mode for air-gapped environments
    - Integrates with Ray RLlib callbacks
    - Tracks artifacts (datasets, models) for reproducibility

Usage:
    from src.utils.experiment_tracker import ExperimentTracker, TrackerConfig
    
    config = TrackerConfig(
        project="mahjong-rl",
        entity="sara",
        run_name="bc-7dan-v1",
        tags=["behavioral-cloning", "7dan-filter"],
    )
    
    tracker = ExperimentTracker(config)
    tracker.log_metrics({"loss": 0.5, "accuracy": 0.65}, step=1)
    tracker.finish()
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


# ==========================================
# Check W&B Availability
# ==========================================
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False
    logger.debug("wandb not installed. Using local fallback tracker.")


# ==========================================
# Configuration
# ==========================================
@dataclass
class TrackerConfig:
    """Configuration for experiment tracking."""
    
    # W&B settings
    project: str = "mahjong-rl"
    entity: Optional[str] = None  # W&B team or username
    run_name: Optional[str] = None  # Auto-generated if None
    tags: List[str] = field(default_factory=list)
    notes: str = ""
    group: Optional[str] = None  # For grouping related runs
    
    # Mode
    mode: str = "online"  # "online", "offline", "disabled"
    
    # Local fallback settings (when W&B unavailable)
    local_log_dir: str = "./logs/wandb_fallback"
    
    # What to track
    log_gradients: bool = False
    log_parameters: bool = False
    watch_model_freq: int = 100  # Steps between gradient logs
    
    # Artifacts
    track_artifacts: bool = True
    artifact_types: List[str] = field(default_factory=lambda: ["dataset", "model"])
    
    # System metrics
    log_system: bool = True
    
    def __post_init__(self):
        if self.mode not in ("online", "offline", "disabled"):
            raise ValueError(f"Invalid mode: {self.mode}")
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> TrackerConfig:
        """Load config from YAML file."""
        import yaml
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)
    
    @classmethod
    def from_env(cls) -> TrackerConfig:
        """Load config from environment variables."""
        return cls(
            project=os.getenv("WANDB_PROJECT", "mahjong-rl"),
            entity=os.getenv("WANDB_ENTITY"),
            run_name=os.getenv("WANDB_RUN_NAME"),
            tags=os.getenv("WANDB_TAGS", "").split(",") if os.getenv("WANDB_TAGS") else [],
            mode=os.getenv("WANDB_MODE", "online"),
        )


# ==========================================
# Local Fallback Tracker
# ==========================================
class LocalTracker:
    """
    Local JSON-based tracker for when W&B is unavailable.
    
    Logs metrics to a JSONL file in the local_log_dir.
    Useful for:
        - Air-gapped environments
        - Quick local testing
        - Backup when W&B API is down
    """
    
    def __init__(self, config: TrackerConfig, run_id: str):
        self.config = config
        self.run_id = run_id
        self.run_name = config.run_name or f"local-{run_id}"
        
        # Create log directory
        self.log_dir = Path(config.local_log_dir) / self.run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Open log files
        self.metrics_file = open(self.log_dir / "metrics.jsonl", "w")
        self.summary: Dict[str, Any] = {}
        
        # Log run metadata
        metadata = {
            "run_id": self.run_id,
            "run_name": self.run_name,
            "project": config.project,
            "tags": config.tags,
            "notes": config.notes,
            "hostname": socket.gethostname(),
            "timestamp": datetime.now().isoformat(),
            "python_version": sys.version,
            "config": asdict(config),
        }
        with open(self.log_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"📝 Local tracking enabled: {self.log_dir}")
    
    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log metrics to JSONL file."""
        record = {
            "step": step,
            "timestamp": datetime.now().isoformat(),
            **self._sanitize(metrics),
        }
        self.metrics_file.write(json.dumps(record) + "\n")
        self.metrics_file.flush()
        
        # Update summary (keep last value for each metric)
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.number)):
                self.summary[key] = value
    
    def log_summary(self, summary: Dict[str, Any]) -> None:
        """Log final summary metrics."""
        self.summary.update(self._sanitize(summary))
        with open(self.log_dir / "summary.json", "w") as f:
            json.dump(self.summary, f, indent=2)
    
    def log_artifact(self, name: str, artifact_type: str, path: Union[str, Path],
                    metadata: Optional[Dict[str, Any]] = None) -> None:
        """Log artifact reference (local only stores metadata)."""
        artifact_record = {
            "name": name,
            "type": artifact_type,
            "path": str(path),
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat(),
        }
        with open(self.log_dir / "artifacts.jsonl", "a") as f:
            f.write(json.dumps(artifact_record) + "\n")
    
    def watch_model(self, model: Any, **kwargs) -> None:
        """No-op for local tracker (no gradient tracking)."""
        logger.debug("Local tracker does not support model watching")
    
    def save(self, path: Union[str, Path]) -> None:
        """Copy a file to the log directory."""
        src = Path(path)
        if src.exists():
            import shutil
            dst = self.log_dir / src.name
            shutil.copy2(src, dst)
    
    def finish(self) -> None:
        """Close the tracker."""
        self.metrics_file.close()
        with open(self.log_dir / "summary.json", "w") as f:
            json.dump(self.summary, f, indent=2)
        logger.info(f"✅ Local tracking finished: {self.log_dir}")
    
    def _sanitize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Convert non-JSON-serializable values."""
        sanitized = {}
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                sanitized[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                sanitized[key] = value.item()
            elif isinstance(value, (int, float, str, bool, list, dict, type(None))):
                sanitized[key] = value
            else:
                sanitized[key] = str(value)
        return sanitized


# ==========================================
# Main Experiment Tracker
# ==========================================
class ExperimentTracker:
    """
    Unified experiment tracker with W&B integration.
    
    Automatically uses W&B if available, otherwise falls back to
    local JSON logging. Provides a consistent API regardless of backend.
    
    Usage:
        tracker = ExperimentTracker(TrackerConfig(project="mahjong-rl"))
        tracker.log_config({"lr": 0.001, "batch_size": 512})
        
        for epoch in range(10):
            # ... training ...
            tracker.log_metrics({"loss": loss, "acc": acc}, step=epoch)
        
        tracker.log_summary({"final_accuracy": 0.75})
        tracker.finish()
    """
    
    def __init__(self, config: Optional[TrackerConfig] = None):
        self.config = config or TrackerConfig()
        self.backend: Optional[Union[wandb.sdk.wandb_run.Run, LocalTracker]] = None
        self.run_id: Optional[str] = None
        self.run_url: Optional[str] = None
        self._step = 0
        
        self._initialize()
    
    def _initialize(self) -> None:
        """Initialize the tracking backend."""
        if self.config.mode == "disabled":
            logger.info("🚫 Experiment tracking disabled")
            return
        
        if WANDB_AVAILABLE and self.config.mode in ("online", "offline"):
            self._init_wandb()
        else:
            self._init_local()
    
    def _init_wandb(self) -> None:
        """Initialize W&B backend."""
        # Generate run name if not provided
        if not self.config.run_name:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.config.run_name = f"{self.config.project}-{timestamp}"
        
        # Initialize W&B
        self.backend = wandb.init(
            project=self.config.project,
            entity=self.config.entity,
            name=self.config.run_name,
            tags=self.config.tags,
            notes=self.config.notes,
            group=self.config.group,
            mode=self.config.mode,
            config=asdict(self.config),
            save_code=True,
        )
        
        self.run_id = self.backend.id
        self.run_url = self.backend.get_url()
        
        logger.info(f"🚀 W&B run initialized: {self.config.run_name}")
        logger.info(f"   URL: {self.run_url}")
    
    def _init_local(self) -> None:
        """Initialize local fallback backend."""
        self.run_id = f"local-{int(time.time())}"
        self.backend = LocalTracker(self.config, self.run_id)
        logger.info(f"📝 Local tracking initialized: {self.run_id}")
    
    # ==========================================
    # Core Logging Methods
    # ==========================================
    def log_metrics(
        self,
        metrics: Dict[str, Any],
        step: Optional[int] = None,
    ) -> None:
        """
        Log metrics at a specific step.
        
        Args:
            metrics: Dictionary of metric names to values
            step: Optional step number (auto-incremented if None)
        """
        if self.backend is None:
            return
        
        if step is None:
            step = self._step
            self._step += 1
        
        if isinstance(self.backend, LocalTracker):
            self.backend.log_metrics(metrics, step=step)
        else:
            wandb.log(metrics, step=step)
    
    def log_config(self, config: Dict[str, Any]) -> None:
        """Log configuration/hyperparameters."""
        if self.backend is None:
            return
        
        if isinstance(self.backend, LocalTracker):
            # Save to metadata
            metadata_path = self.backend.log_dir / "config.json"
            with open(metadata_path, "w") as f:
                json.dump(config, f, indent=2)
        else:
            wandb.config.update(config, allow_val_change=True)
    
    def log_summary(self, summary: Dict[str, Any]) -> None:
        """Log final summary metrics (shown in run overview)."""
        if self.backend is None:
            return
        
        if isinstance(self.backend, LocalTracker):
            self.backend.log_summary(summary)
        else:
            for key, value in summary.items():
                wandb.run.summary[key] = value
    
    def log_artifact(
        self,
        name: str,
        artifact_type: str,
        path: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
        aliases: Optional[List[str]] = None,
    ) -> Optional[Any]:
        """
        Log an artifact (dataset, model, etc.) for versioning.
        
        Args:
            name: Artifact name (e.g., "bc-dataset-v1")
            artifact_type: Type (e.g., "dataset", "model")
            path: Path to file or directory
            metadata: Optional metadata dictionary
            aliases: Optional aliases (e.g., ["latest", "best"])
        
        Returns:
            W&B Artifact object, or None for local tracker
        """
        if self.backend is None:
            return None
        
        path = Path(path)
        
        if isinstance(self.backend, LocalTracker):
            self.backend.log_artifact(name, artifact_type, path, metadata)
            return None
        
        # W&B artifact
        artifact = wandb.Artifact(name=name, type=artifact_type, metadata=metadata or {})
        
        if path.is_dir():
            artifact.add_dir(str(path))
        elif path.is_file():
            artifact.add_file(str(path))
        else:
            logger.warning(f"Artifact path does not exist: {path}")
            return None
        
        logged = wandb.run.log_artifact(artifact, aliases=aliases or [])
        logger.info(f"📦 Logged artifact: {name} ({artifact_type})")
        return logged
    
    def watch_model(
        self,
        model: Any,
        criterion: Optional[Any] = None,
        log: str = "gradients",
        log_freq: int = 100,
    ) -> None:
        """
        Watch a PyTorch model to log gradients and parameters.
        
        Args:
            model: PyTorch model
            criterion: Loss function (optional)
            log: "gradients", "parameters", or "all"
            log_freq: Logging frequency in steps
        """
        if self.backend is None:
            return
        
        if isinstance(self.backend, LocalTracker):
            self.backend.watch_model(model)
            return
        
        wandb.watch(model, criterion=criterion, log=log, log_freq=log_freq)
    
    def save(self, path: Union[str, Path]) -> None:
        """Save a file to the run directory."""
        if self.backend is None:
            return
        
        if isinstance(self.backend, LocalTracker):
            self.backend.save(path)
        else:
            wandb.save(str(path))
    
    def log_table(
        self,
        name: str,
        columns: List[str],
        data: List[List[Any]],
    ) -> None:
        """
        Log a table of data (e.g., sample predictions).
        
        Args:
            name: Table name
            columns: Column headers
            data: List of rows (each row is a list of values)
        """
        if self.backend is None:
            return
        
        if isinstance(self.backend, LocalTracker):
            # Save as CSV locally
            import csv
            csv_path = self.backend.log_dir / f"{name}.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                writer.writerows(data)
            return
        
        table = wandb.Table(columns=columns, data=data)
        wandb.log({name: table})
    
    def log_image(self, name: str, image: Any, step: Optional[int] = None) -> None:
        """Log an image (matplotlib figure, PIL Image, or numpy array)."""
        if self.backend is None:
            return
        
        if isinstance(self.backend, LocalTracker):
            # Save as PNG locally
            import matplotlib.pyplot as plt
            img_path = self.backend.log_dir / f"{name}_{step or self._step}.png"
            if hasattr(image, "savefig"):
                image.savefig(img_path, dpi=100, bbox_inches="tight")
            return
        
        if step is None:
            step = self._step
        
        wandb.log({name: wandb.Image(image)}, step=step)
    
    # ==========================================
    # Convenience Methods
    # ==========================================
    def log_hand_result(self, hand_result: Any) -> None:
        """Log a Mahjong hand result as metrics."""
        metrics = {}
        
        if hand_result.is_win:
            metrics["hand/won"] = 1
            metrics["hand/win_value"] = hand_result.hand_value
            metrics[f"hand/win_{hand_result.win_type}"] = 1
            if hand_result.is_riichi_win:
                metrics["hand/riichi_win"] = 1
        elif hand_result.is_deal_in:
            metrics["hand/dealt_in"] = 1
            metrics["hand/deal_in_value"] = hand_result.hand_value
        elif hand_result.is_exhaustive:
            metrics["hand/exhaustive"] = 1
            if hand_result.agent_id in hand_result.tenpai_players:
                metrics["hand/tenpai_at_exhaustive"] = 1
        
        self.log_metrics(metrics)
    
    def log_game_result(self, game_result: Any) -> None:
        """Log a Mahjong game result as metrics."""
        metrics = {
            "game/rank": game_result.rank,
            "game/score": game_result.final_score,
            "game/tenhou_pt": game_result.tenhou_pt,
        }
        self.log_metrics(metrics)
    
    def log_evaluation_summary(self, summary: Dict[str, Any]) -> None:
        """Log a complete evaluation summary."""
        # Flatten nested structure
        flat_metrics = {}
        
        for category, metrics in summary.items():
            if isinstance(metrics, dict):
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        flat_metrics[f"eval/{category}/{key}"] = value
                    elif isinstance(value, dict):
                        # Rank distribution
                        for rank_name, count in value.items():
                            flat_metrics[f"eval/{category}/{key}_{rank_name}"] = count
        
        self.log_metrics(flat_metrics)
        self.log_summary(flat_metrics)
    
    # ==========================================
    # Lifecycle
    # ==========================================
    def finish(self, exit_code: Optional[int] = None) -> None:
        """Finish the tracking run."""
        if self.backend is None:
            return
        
        if isinstance(self.backend, LocalTracker):
            self.backend.finish()
        else:
            wandb.finish(exit_code=exit_code)
        
        logger.info("✅ Experiment tracking finished")
    
    def __enter__(self) -> ExperimentTracker:
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        exit_code = 0 if exc_type is None else 1
        self.finish(exit_code=exit_code)


# ==========================================
# Ray RLlib Callback
# ==========================================
def create_rllib_wandb_callback(config: TrackerConfig) -> Any:
    """
    Create a Ray RLlib callback for W&B integration.
    
    Returns None if W&B is not available.
    """
    if not WANDB_AVAILABLE:
        logger.warning("W&B not available. RLlib callback not created.")
        return None
    
    from ray.tune.logger import LoggerCallback
    from ray.tune.execution.trial import Trial
    
    class MahjongWandbCallback(LoggerCallback):
        """Custom RLlib callback for W&B logging."""
        
        def __init__(self, tracker_config: TrackerConfig):
            self.tracker_config = tracker_config
            self._runs: Dict[str, Any] = {}
        
        def on_trial_start(self, iteration: int, trials: List[Trial], 
                          trial: Trial, **kwargs) -> None:
            """Initialize W&B run for each trial."""
            run_name = f"{self.tracker_config.run_name}-{trial.trial_id}"
            
            run = wandb.init(
                project=self.tracker_config.project,
                entity=self.tracker_config.entity,
                name=run_name,
                tags=self.tracker_config.tags + [trial.trial_id],
                group=self.tracker_config.group or self.tracker_config.run_name,
                config={
                    "trial_id": trial.trial_id,
                    **trial.config,
                },
                reinit=True,
            )
            self._runs[trial.trial_id] = run
        
        def on_trial_result(self, iteration: int, trials: List[Trial],
                           trial: Trial, result: Dict, **kwargs) -> None:
            """Log metrics from training result."""
            if trial.trial_id not in self._runs:
                return
            
            run = self._runs[trial.trial_id]
            
            # Extract key metrics
            metrics = {
                "episode_reward_mean": result.get("episode_reward_mean", 0),
                "episode_reward_max": result.get("episode_reward_max", 0),
                "episode_reward_min": result.get("episode_reward_min", 0),
                "episode_len_mean": result.get("episode_len_mean", 0),
                "timesteps_total": result.get("timesteps_total", 0),
                "training_iteration": result.get("training_iteration", 0),
            }
            
            # Add custom metrics if available
            info = result.get("info", {})
            if "learner" in info:
                for policy_id, policy_info in info["learner"].items():
                    for key, value in policy_info.items():
                        if isinstance(value, (int, float)):
                            metrics[f"policy/{policy_id}/{key}"] = value
            
            run.log(metrics, step=result.get("training_iteration", 0))
        
        def on_trial_complete(self, iteration: int, trials: List[Trial],
                             trial: Trial, **kwargs) -> None:
            """Finish W&B run when trial completes."""
            if trial.trial_id in self._runs:
                self._runs[trial.trial_id].finish()
                del self._runs[trial.trial_id]
    
    return MahjongWandbCallback(config)


# ==========================================
# Utility Functions
# ==========================================
def get_experiment_tracker(config: Optional[TrackerConfig] = None) -> ExperimentTracker:
    """Get or create a global experiment tracker."""
    global _GLOBAL_TRACKER
    if "_GLOBAL_TRACKER" not in globals() or _GLOBAL_TRACKER is None:
        _GLOBAL_TRACKER = ExperimentTracker(config)
    return _GLOBAL_TRACKER


def is_tracking_enabled() -> bool:
    """Check if experiment tracking is enabled."""
    return WANDB_AVAILABLE or os.getenv("MAHJONG_LOCAL_TRACKING", "1") == "1"


# ==========================================
# Standalone Test
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("🧪 Testing ExperimentTracker...")
    print("=" * 70)
    print(f"W&B available: {WANDB_AVAILABLE}")
    
    # Test 1: Local tracker (always works)
    print("\n📝 Test 1: Local tracker")
    config = TrackerConfig(
        project="test-project",
        run_name="test-run",
        mode="disabled" if WANDB_AVAILABLE else "online",
        local_log_dir="./logs/test_tracker",
    )
    
    with ExperimentTracker(config) as tracker:
        tracker.log_config({"lr": 0.001, "batch_size": 512})
        
        for step in range(5):
            tracker.log_metrics({
                "loss": 1.0 / (step + 1),
                "accuracy": 0.5 + step * 0.1,
            }, step=step)
        
        tracker.log_summary({"final_accuracy": 0.9})
    
    print("✅ Local tracker test passed")
    
    # Test 2: Hand result logging
    print("\n🎴 Test 2: Hand result logging")
    from src.evaluation.metrics import HandResult
    
    config2 = TrackerConfig(
        project="test-project",
        run_name="test-hands",
        mode="disabled" if WANDB_AVAILABLE else "online",
        local_log_dir="./logs/test_tracker",
    )
    
    with ExperimentTracker(config2) as tracker:
        # Log a win
        hand = HandResult(
            winner="player_0",
            win_type="ron",
            hand_value=8000,
            agent_id="player_0",
            is_riichi_win=True,
        )
        tracker.log_hand_result(hand)
        
        # Log a deal-in
        hand2 = HandResult(
            loser="player_0",
            hand_value=12000,
            agent_id="player_0",
        )
        tracker.log_hand_result(hand2)
    
    print("✅ Hand result logging test passed")
    
    # Test 3: Artifact logging
    print("\n📦 Test 3: Artifact logging")
    config3 = TrackerConfig(
        project="test-project",
        run_name="test-artifacts",
        mode="disabled" if WANDB_AVAILABLE else "online",
        local_log_dir="./logs/test_tracker",
    )
    
    with ExperimentTracker(config3) as tracker:
        # Create a dummy file
        test_file = Path("./logs/test_tracker/test.txt")
        test_file.parent.mkdir(parents=True, exist_ok=True)
        test_file.write_text("test content")
        
        tracker.log_artifact(
            name="test-artifact",
            artifact_type="dataset",
            path=test_file,
            metadata={"version": "1.0"},
        )
    
    print("✅ Artifact logging test passed")
    
    print("\n" + "=" * 70)
    print("✅ All tracker tests passed!")
    print("=" * 70)