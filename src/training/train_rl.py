"""
train_rl.py

Population-Based Training (PBT) for the Riichi Mahjong agent using Ray RLlib PPO.

Supports:
    - TWO architectures: CNN (Conv2D) or Transformer
    - Curriculum learning: progressive difficulty stages
    - League training: AlphaStar-style multi-agent league (optional)
    - Opponent modeling: behavioral features for diverse opponents (optional)
    - Belief state tracking: defensive reasoning features
    - W&B experiment tracking
    - Rank-based data filtering
    - LLM Strategic Director: periodic progress analysis during training (optional)
    - Distributed training: single-node, multi-node, SLURM, cloud

IMPORTANT — API stack:
    Our custom model subclasses TorchModelV2 (old API stack). This script
    explicitly disables the new RLlib stack. If you later migrate to RLModule,
    remove the .api_stack(...) call and rewrite the model.

IMPORTANT — engine:
    The default engine is MockEngineBridge, which does NOT play real Mahjong.
    Training against it is a *plumbing smoke test only*. Reward curves from the
    mock engine say nothing about Mahjong strength. Pass --engine mjx once the
    mjx bridge is fully integrated.

IMPORTANT — weight transfer:
    BC checkpoints trained with CNN cannot be loaded into a Transformer model
    (and vice versa). If you switch model_type, retrain Behavioral Cloning
    from scratch.

IMPORTANT — league training:
    League training is only beneficial with a REAL game engine. With the mock
    engine, it's just expensive plumbing. Enable only after:
        1. mjx bridge is fully working
        2. Baseline self-play performance is established
        3. You observe overfitting to narrow strategies

IMPORTANT — LLM progress analysis:
    The LLM analyzes aggregate training metrics (not individual games). It
    provides commentary for human review, NOT strategic guidance for the agent.
    The RL agent learns on its own; the LLM just helps us understand what it's
    learning. With the mock engine, the analysis is meaningless.

IMPORTANT — distributed training:
    Ray handles distributed training automatically. Use --ray_address to connect
    to an existing cluster, or --auto_resources to auto-detect local resources.
    See docs/distributed_training.md for full setup guide.

Usage:
    # Local training (CNN, default)
    python src/training/train_rl.py --config_file configs/pbt_config.yaml

    # Local training (Transformer)
    python src/training/train_rl.py --model_type transformer

    # With curriculum
    python src/training/train_rl.py --curriculum_config configs/curriculum.yaml

    # With league training
    python src/training/train_rl.py --league_config configs/league.yaml

    # With LLM progress analysis
    python src/training/train_rl.py \\
        --llm_config configs/llm_director.yaml \\
        --llm_progress_analysis \\
        --llm_analysis_frequency 10

    # Connect to existing Ray cluster
    python src/training/train_rl.py --ray_address HEAD_IP:6379

    # Auto-detect local resources
    python src/training/train_rl.py --auto_resources

    # All features enabled
    python src/training/train_rl.py \\
        --model_type transformer \\
        --enable_opponent_modeling \\
        --curriculum_config configs/curriculum.yaml \\
        --league_config configs/league.yaml \\
        --llm_config configs/llm_director.yaml \\
        --llm_progress_analysis \\
        --auto_resources
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.tune.registry import register_env
from ray.tune.schedulers import PopulationBasedTraining

try:
    from ray.train import CheckpointConfig, RunConfig
    from ray.tune.callback import Callback
except ImportError:  # Ray < 2.7
    from ray.air import CheckpointConfig, RunConfig  # type: ignore
    from ray.tune.logger import LoggerCallback as Callback  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.env.mahjong_env import MahjongMultiAgentEnv
from src.models.rllib_model import MahjongRLlibModel
from src.training.curriculum import (
    CurriculumConfig,
    CurriculumManager,
    create_curriculum_callback,
)
from src.training.league import (
    LeagueConfig,
    LeagueManager,
    build_league_policies,
)
from src.utils.experiment_tracker import (
    ExperimentTracker,
    TrackerConfig,
    create_rllib_wandb_callback,
)

# LLM director imports (optional — graceful fallback if not installed)
try:
    from src.llm_director import StrategicDirector
    LLM_AVAILABLE = True
except ImportError:
    StrategicDirector = None  # type: ignore
    LLM_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_STATE_SHAPE = (34, 4, 32)
MAIN_POLICY_ID = "main_agent"
LEGACY_POLICY_ID = "shared_policy"  # For backward compatibility
PBT_METRIC = "episode_reward_mean"


# ======================================================================
# CLI
# ======================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PBT swarm training for Mahjong AI")

    p.add_argument("--config_file", type=str, default="./configs/pbt_config.yaml")
    p.add_argument("--pretrained_weights", type=str,
                   default="./checkpoints/bc_pretrained.pth")
    p.add_argument("--output_dir", type=str, default="./checkpoints/rllib_pbt")

    # Engine
    engine_group = p.add_argument_group("Engine")
    engine_group.add_argument("--engine", type=str, default="mock",
                              choices=["mock", "mjx", "pymahjong"],
                              help="Game engine. 'mock' is a smoke test, NOT real Mahjong.")
    engine_group.add_argument("--allow_mock", action="store_true",
                              help="Acknowledge that mock-engine results are meaningless.")

    # Architecture
    arch_group = p.add_argument_group("Architecture")
    arch_group.add_argument("--model_type", type=str, default=None,
                            choices=["cnn", "transformer"])
    arch_group.add_argument("--transformer_d_model", type=int, default=None)
    arch_group.add_argument("--transformer_nhead", type=int, default=None)
    arch_group.add_argument("--transformer_num_layers", type=int, default=None)
    arch_group.add_argument("--transformer_dim_feedforward", type=int, default=None)
    arch_group.add_argument("--transformer_dropout", type=float, default=None)

    # Curriculum
    curr_group = p.add_argument_group("Curriculum")
    curr_group.add_argument("--curriculum_config", type=str,
                            default="./configs/curriculum.yaml")
    curr_group.add_argument("--no_curriculum", action="store_true")

    # League training
    league_group = p.add_argument_group("League Training")
    league_group.add_argument("--league_config", type=str,
                              default="./configs/league.yaml")
    league_group.add_argument("--no_league", action="store_true",
                              help="Disable league training")

    # Opponent modeling
    opp_group = p.add_argument_group("Opponent Modeling")
    opp_group.add_argument("--enable_opponent_modeling", action="store_true",
                           help="Enable opponent context in observations")
    opp_group.add_argument("--opponent_embed_dim", type=int, default=32)
    opp_group.add_argument("--opponent_fusion_strategy", type=str, default="concat",
                           choices=["concat", "mean_pool", "max_pool"])

    # Swarm
    swarm_group = p.add_argument_group("Swarm")
    swarm_group.add_argument("--num_samples", type=int, default=8)
    swarm_group.add_argument("--max_concurrent_trials", type=int, default=2)
    swarm_group.add_argument("--max_iterations", type=int, default=100)
    swarm_group.add_argument("--checkpoint_freq", type=int, default=5)

    # Resources
    res_group = p.add_argument_group("Resources")
    res_group.add_argument("--num_gpus", type=float, default=0.0)
    res_group.add_argument("--num_env_runners", type=int, default=2)
    res_group.add_argument("--num_cpus_per_env_runner", type=int, default=1)

    # Model
    p.add_argument("--state_shape", type=int, nargs=3, default=list(DEFAULT_STATE_SHAPE))
    p.add_argument("--num_actions", type=int, default=46)

    # Distributed training (NEW)
    dist_group = p.add_argument_group("Distributed Training")
    dist_group.add_argument("--ray_address", type=str, default=None,
                            help="Ray cluster address (e.g., '192.168.1.1:6379'). "
                                 "If None, starts a local cluster.")
    dist_group.add_argument("--ray_cluster_config", type=str, default=None,
                            help="Path to Ray cluster config YAML. "
                                 "Used to auto-configure resource allocation.")
    dist_group.add_argument("--auto_resources", action="store_true",
                            help="Auto-detect and use all available local resources "
                                 "(CPUs, GPUs, memory).")

    # Tracking
    track_group = p.add_argument_group("Tracking")
    track_group.add_argument("--wandb_config", type=str,
                             default="./configs/wandb_config.yaml")
    track_group.add_argument("--wandb_tags", type=str, nargs="+", default=["rl", "pbt"])
    track_group.add_argument("--wandb_run_name", type=str, default=None)
    track_group.add_argument("--no_wandb", action="store_true")

    # LLM Director
    llm_group = p.add_argument_group("LLM Director")
    llm_group.add_argument("--llm_config", type=str, default=None,
                           help="Path to LLM director config YAML")
    llm_group.add_argument("--llm_progress_analysis", action="store_true",
                           help="Enable LLM-based progress analysis during training")
    llm_group.add_argument("--llm_analysis_frequency", type=int, default=10,
                           help="Run LLM analysis every N iterations")

    return p.parse_args()


def load_yaml(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        logger.warning("Config not found: %s — using defaults.", path)
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ======================================================================
# Resource auto-detection
# ======================================================================
def detect_local_resources() -> Dict[str, Any]:
    """Auto-detect available local resources."""
    resources = {
        "cpus": os.cpu_count() or 1,
    }

    # Detect GPUs
    try:
        import torch
        resources["gpus"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if resources["gpus"] > 0:
            resources["gpu_names"] = [
                torch.cuda.get_device_name(i) for i in range(resources["gpus"])
            ]
    except ImportError:
        resources["gpus"] = 0

    # Detect memory
    try:
        import psutil
        resources["memory_gb"] = psutil.virtual_memory().total / (1024 ** 3)
    except ImportError:
        resources["memory_gb"] = 0

    return resources


def apply_cluster_config(args: argparse.Namespace, cluster_cfg: Dict[str, Any]) -> None:
    """Apply cluster config to override training resource settings."""
    training_cfg = cluster_cfg.get("training", {})

    if "total_gpus" in training_cfg and args.num_gpus == 0.0:
        args.num_gpus = training_cfg["total_gpus"] / max(1, args.num_samples)
        logger.info("Auto-set num_gpus=%.2f from cluster config", args.num_gpus)

    if "env_runners_per_trial" in training_cfg and args.num_env_runners == 2:
        args.num_env_runners = training_cfg["env_runners_per_trial"]
        logger.info("Auto-set num_env_runners=%d from cluster config", args.num_env_runners)

    if "cpus_per_env_runner" in training_cfg and args.num_cpus_per_env_runner == 1:
        args.num_cpus_per_env_runner = training_cfg["cpus_per_env_runner"]
        logger.info("Auto-set num_cpus_per_env_runner=%d from cluster config",
                    args.num_cpus_per_env_runner)


def apply_auto_resources(args: argparse.Namespace) -> None:
    """Auto-configure resources based on local hardware."""
    resources = detect_local_resources()

    logger.info("Auto-detected resources:")
    logger.info("  CPUs: %d", resources["cpus"])
    logger.info("  GPUs: %d", resources["gpus"])
    if resources.get("gpu_names"):
        for name in resources["gpu_names"]:
            logger.info("    - %s", name)
    if resources["memory_gb"] > 0:
        logger.info("  Memory: %.1f GB", resources["memory_gb"])

    # Adjust GPU allocation
    if resources["gpus"] > 0 and args.num_gpus == 0.0:
        # Use all GPUs, split across trials
        args.num_gpus = min(1.0, resources["gpus"] / max(1, args.num_samples))
        logger.info("Auto-set num_gpus=%.2f", args.num_gpus)

    # Adjust env runners based on CPUs
    available_cpus = resources["cpus"] - 2  # Reserve 2 for driver
    if available_cpus > 0 and args.num_env_runners == 2:
        args.num_env_runners = min(8, max(2, available_cpus // 2))
        logger.info("Auto-set num_env_runners=%d", args.num_env_runners)


# ======================================================================
# Tune search-space conversion
# ======================================================================
def _to_tune_space(spec: Any) -> Any:
    """Convert a YAML mutation spec into a real Tune search space."""
    if not isinstance(spec, dict):
        return tune.choice(spec) if isinstance(spec, list) else spec

    kind = str(spec.get("type", "")).lower()
    if kind == "loguniform":
        return tune.loguniform(float(spec["min"]), float(spec["max"]))
    if kind == "uniform":
        return tune.uniform(float(spec["min"]), float(spec["max"]))
    if kind == "quniform":
        return tune.quniform(float(spec["min"]), float(spec["max"]),
                             float(spec.get("q", 1)))
    if kind == "choice":
        return tune.choice(list(spec["values"]))
    if kind == "randint":
        return tune.randint(int(spec["min"]), int(spec["max"]))
    raise ValueError(f"Unsupported mutation spec: {spec}")


def build_mutations(cfg: Dict[str, Any], model_type: str) -> Dict[str, Any]:
    """Build PBT hyperparameter mutations."""
    raw = cfg.get("hyperparam_mutations", {}) or {
        "lr": {"type": "loguniform", "min": 1e-5, "max": 1e-3},
        "entropy_coeff": {"type": "uniform", "min": 0.0, "max": 0.05},
        "clip_param": {"type": "uniform", "min": 0.1, "max": 0.3},
        "sgd_minibatch_size": {"type": "choice", "values": [128, 256, 512]},
    }

    mutations = {k: _to_tune_space(v) for k, v in raw.items()}

    if model_type == "transformer":
        tf_mutations = cfg.get("transformer_mutations", {})
        for key, spec in tf_mutations.items():
            mutations[f"transformer_{key}"] = _to_tune_space(spec)

    if "train_batch_size" in mutations:
        logger.warning(
            "Mutating train_batch_size under PBT forces buffer re-allocation on "
            "every exploit. Consider removing it from hyperparam_mutations."
        )
    return mutations


# ======================================================================
# Weight compatibility check
# ======================================================================
def check_weight_compatibility(pretrained_weights: Optional[str],
                               model_type: str) -> Optional[str]:
    """Warn if pretrained weights are incompatible with the selected architecture."""
    if not pretrained_weights or not Path(pretrained_weights).exists():
        return None

    return (
        f"BC weights at {pretrained_weights} will only load if they were trained "
        f"with model_type='{model_type}'. If you switched architectures, retrain "
        f"Behavioral Cloning from scratch."
    )


# ======================================================================
# RLlib configuration
# ======================================================================
def register_components(args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
    state_shape = tuple(args.state_shape)
    reward_cfg = cfg.get("reward_weights", {})
    engine_kwargs = cfg.get("engine_kwargs", {})

    def env_creator(env_config: Dict[str, Any]) -> MahjongMultiAgentEnv:
        merged = {
            "engine_type": env_config.get("engine_type", args.engine),
            "engine_kwargs": env_config.get("engine_kwargs", engine_kwargs),
            "reward_config": env_config.get("reward_config", reward_cfg),
            "enable_opponent_modeling": args.enable_opponent_modeling,
        }
        return MahjongMultiAgentEnv(merged)

    register_env("mahjong_env", env_creator)
    ModelCatalog.register_custom_model("mahjong_cnn", MahjongRLlibModel)
    logger.info("Registered env 'mahjong_env' and model 'mahjong_cnn' (state=%s).",
                state_shape)


def policy_mapping_fn(agent_id, episode=None, worker=None, **kwargs) -> str:
    return LEGACY_POLICY_ID


def build_custom_model_config(args: argparse.Namespace,
                              cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build the custom_model_config dict passed to MahjongRLlibModel."""
    custom_config: Dict[str, Any] = {
        "state_shape": tuple(args.state_shape),
        "pretrained_weights": args.pretrained_weights,
        "model_type": args.model_type,
        "enable_opponent_modeling": args.enable_opponent_modeling,
        "opponent_embed_dim": args.opponent_embed_dim,
        "opponent_fusion_strategy": args.opponent_fusion_strategy,
    }

    if args.model_type == "transformer":
        tf_cfg = cfg.get("transformer", {}) or {}
        custom_config["transformer_d_model"] = (
            args.transformer_d_model or tf_cfg.get("d_model", 256)
        )
        custom_config["transformer_nhead"] = (
            args.transformer_nhead or tf_cfg.get("nhead", 8)
        )
        custom_config["transformer_num_layers"] = (
            args.transformer_num_layers or tf_cfg.get("num_layers", 4)
        )
        custom_config["transformer_dim_feedforward"] = (
            args.transformer_dim_feedforward or tf_cfg.get("dim_feedforward", 1024)
        )
        custom_config["transformer_dropout"] = (
            args.transformer_dropout
            if args.transformer_dropout is not None
            else tf_cfg.get("dropout", 0.1)
        )

    return custom_config


def build_ppo_config(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
    league_manager: Optional[LeagueManager],
) -> PPOConfig:
    weights = args.pretrained_weights
    if weights and not Path(weights).exists():
        logger.warning("BC weights not found at %s — starting from scratch.", weights)
        weights = None
        args.pretrained_weights = None

    custom_model_config = build_custom_model_config(args, cfg)

    # Build policy configuration based on league status
    if league_manager is not None and league_manager.config.enabled:
        league_policies = build_league_policies(league_manager.config)
        policies = {
            MAIN_POLICY_ID: (None, None, None, {"lr_multiplier": 1.0}),
        }
        policies.update(league_policies)
        policies_to_train = list(policies.keys())

        def league_policy_mapping_fn(agent_id, episode=None, worker=None, **kwargs):
            if agent_id == "player_0":
                return MAIN_POLICY_ID
            opponents = league_manager.sample_opponents(
                num_opponents=1, for_policy=MAIN_POLICY_ID,
            )
            return opponents[0]

        policy_fn = league_policy_mapping_fn
        logger.info(
            "League mode: %d policies (%d trainable)",
            len(policies), len(policies_to_train),
        )
    else:
        policies = {LEGACY_POLICY_ID: (None, None, None, {})}
        policies_to_train = [LEGACY_POLICY_ID]
        policy_fn = policy_mapping_fn

    config = (
        PPOConfig()
        .environment(
            "mahjong_env",
            env_config={"engine_type": args.engine},
        )
        .framework("torch")
        .multi_agent(
            policies=policies,
            policy_mapping_fn=policy_fn,
            policies_to_train=policies_to_train,
        )
        .training(
            model={
                "custom_model": "mahjong_cnn",
                "custom_model_config": custom_model_config,
                "fcnet_hiddens": [],
                "no_final_linear": True,
                "vf_share_layers": False,
            },
            lr=cfg.get("lr", 5e-4),
            train_batch_size=cfg.get("train_batch_size", 4000),
            sgd_minibatch_size=cfg.get("sgd_minibatch_size", 256),
            num_sgd_iter=cfg.get("num_sgd_iter", 10),
            gamma=cfg.get("gamma", 0.99),
            lambda_=cfg.get("lambda_", 0.95),
            clip_param=cfg.get("clip_param", 0.2),
            vf_loss_coeff=cfg.get("vf_loss_coeff", 0.5),
            entropy_coeff=cfg.get("entropy_coeff", 0.01),
        )
        .resources(num_gpus=args.num_gpus)
        .debugging(log_level="WARN")
    )

    # Pin the OLD API stack (required by TorchModelV2)
    try:
        config = config.api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        logger.info("Old API stack pinned (ModelV2 compatible).")
    except AttributeError:
        logger.info("Ray version has no .api_stack(); old stack is the default.")

    # Env runners: new name, old fallback
    try:
        config = config.env_runners(
            num_env_runners=args.num_env_runners,
            num_cpus_per_env_runner=args.num_cpus_per_env_runner,
        )
    except AttributeError:
        config = config.rollouts(
            num_rollout_workers=args.num_env_runners,
            num_cpus_per_worker=args.num_cpus_per_env_runner,
        )

    return config


def build_scheduler(cfg: Dict[str, Any], model_type: str) -> PopulationBasedTraining:
    return PopulationBasedTraining(
        time_attr="training_iteration",
        metric=PBT_METRIC,
        mode="max",
        perturbation_interval=cfg.get("perturbation_interval", 5),
        quantile_fraction=cfg.get("quantile_fraction", 0.25),
        resample_probability=cfg.get("resample_probability", 0.25),
        hyperparam_mutations=build_mutations(cfg, model_type),
        log_config=True,
    )


# ======================================================================
# League callback
# ======================================================================
class LeagueCallback(Callback):
    """RLlib callback that drives league training."""

    def __init__(self, league: LeagueManager, tracker: Optional[ExperimentTracker]):
        self.league = league
        self.tracker = tracker

    def on_trial_result(self, iteration, trials, trial, result, **kwargs):
        self.league.step(iteration)

        reward = result.get(PBT_METRIC, 0.0)
        self.league.update_policy_metrics(
            MAIN_POLICY_ID,
            win_rate=max(0.0, min(1.0, (reward + 1.0) / 2.0)),
            games_played=int(result.get("episodes_total", 0)),
        )

        result["league/num_historical"] = len(self.league.historical_opponents)
        result["league/main_win_rate"] = (
            self.league.main_agent.win_rate if self.league.main_agent else 0.0
        )
        result["league/main_games_played"] = (
            self.league.main_agent.games_played if self.league.main_agent else 0
        )

        if iteration % self.league.config.checkpoint_frequency == 0:
            checkpoint_path = result.get("checkpoint")
            if isinstance(checkpoint_path, str) and Path(checkpoint_path).exists():
                self.league.checkpoint_policy(
                    MAIN_POLICY_ID, checkpoint_path,
                    metrics={PBT_METRIC: reward, "iteration": iteration},
                )
            elif hasattr(checkpoint_path, "path"):
                ckpt_path = checkpoint_path.path
                if ckpt_path and Path(ckpt_path).exists():
                    self.league.checkpoint_policy(
                        MAIN_POLICY_ID, ckpt_path,
                        metrics={PBT_METRIC: reward, "iteration": iteration},
                    )

        if self.tracker is not None:
            self.tracker.log_metrics({
                "league/num_historical": len(self.league.historical_opponents),
                "league/main_win_rate": (
                    self.league.main_agent.win_rate if self.league.main_agent else 0.0
                ),
            }, step=iteration)


# ======================================================================
# LLM Progress Analysis callback
# ======================================================================
class LLMProgressCallback(Callback):
    """
    Callback that uses the LLM director to analyze training progress.

    Runs periodically (every N iterations) to:
        - Analyze recent episode statistics
        - Generate strategic commentary on agent behavior
        - Log insights to W&B for human review

    This is Mode 1 (post-hoc analysis) applied to training progress,
    NOT real-time guidance during training.
    """

    def __init__(
        self,
        director: Any,
        analysis_frequency: int = 10,
        tracker: Optional[ExperimentTracker] = None,
    ):
        self.director = director
        self.analysis_frequency = analysis_frequency
        self.tracker = tracker
        self._last_analysis_iteration = -1
        self._analysis_history: List[Dict[str, Any]] = []

    def on_trial_result(self, iteration, trials, trial, result, **kwargs):
        if iteration - self._last_analysis_iteration < self.analysis_frequency:
            return

        if trials and trial.trial_id != trials[0].trial_id:
            return

        self._last_analysis_iteration = iteration

        avg_reward = float(result.get("episode_reward_mean", 0.0))
        max_reward = float(result.get("episode_reward_max", 0.0))
        min_reward = float(result.get("episode_reward_min", 0.0))
        episodes_total = int(result.get("episodes_total", 0))

        if avg_reward > 10:
            estimated_rank = 1
        elif avg_reward > 0:
            estimated_rank = 2
        elif avg_reward > -10:
            estimated_rank = 3
        else:
            estimated_rank = 4

        game_result = {
            "agent_id": "training_agent",
            "rank": estimated_rank,
            "final_score": 25000.0 + avg_reward * 1000,
        }

        metrics = {
            "total_hands": episodes_total,
            "wins": 0,
            "deal_ins": 0,
            "riichi_declarations": 0,
            "win_rate": 0.0,
            "deal_in_rate": 0.0,
        }

        try:
            analysis = self.director.analyze_game(
                game_result=game_result,
                metrics=metrics,
                key_hands=[],
            )

            if analysis:
                analysis_entry = {
                    "iteration": iteration,
                    "avg_reward": avg_reward,
                    "max_reward": max_reward,
                    "min_reward": min_reward,
                    "episodes_total": episodes_total,
                    "analysis": analysis,
                }
                self._analysis_history.append(analysis_entry)

                result["llm/progress_analysis"] = analysis
                result["llm/analysis_iteration"] = iteration

                print(f"\n{'='*70}")
                print(f"🤖 LLM Progress Analysis (iteration {iteration})")
                print(f"{'='*70}")
                print(analysis[:500])
                if len(analysis) > 500:
                    print(f"... ({len(analysis) - 500} more chars)")
                print(f"{'='*70}\n")

                if self.tracker is not None:
                    self.tracker.log_metrics({
                        "llm/analysis_performed": 1,
                        "llm/analysis_iteration": iteration,
                    }, step=iteration)

        except Exception as e:
            logger.warning("LLM progress analysis failed at iteration %d: %s",
                          iteration, e)

    def get_analysis_history(self) -> List[Dict[str, Any]]:
        return list(self._analysis_history)


# ======================================================================
# Ray initialization
# ======================================================================
def initialize_ray(args: argparse.Namespace) -> None:
    """Initialize Ray based on CLI arguments."""
    if args.ray_address:
        # Connect to existing cluster
        logger.info("Connecting to existing Ray cluster at %s", args.ray_address)
        ray.init(
            address=args.ray_address,
            ignore_reinit_error=True,
            log_to_driver=True,
        )
    elif args.auto_resources:
        # Auto-detect local resources
        resources = detect_local_resources()
        logger.info("Starting Ray with auto-detected resources")
        ray.init(
            num_cpus=resources["cpus"],
            num_gpus=resources["gpus"],
            ignore_reinit_error=True,
            log_to_driver=True,
        )
    else:
        # Default local cluster
        ray.init(ignore_reinit_error=True, log_to_driver=True)

    # Print cluster info
    try:
        cluster_resources = ray.cluster_resources()
        logger.info("Ray cluster resources:")
        logger.info("  CPUs: %.1f", cluster_resources.get("CPU", 0))
        logger.info("  GPUs: %.1f", cluster_resources.get("GPU", 0))
        if cluster_resources.get("memory"):
            logger.info("  Memory: %.1f GB", cluster_resources["memory"] / (1024 ** 3))
    except Exception as e:
        logger.warning("Could not query cluster resources: %s", e)


# ======================================================================
# Main
# ======================================================================
def main() -> int:
    args = parse_args()
    cfg = load_yaml(args.config_file)

    # Resolve model_type: CLI > config file > default
    if args.model_type is None:
        args.model_type = cfg.get("model_type", "cnn")

    # Apply cluster config if provided
    if args.ray_cluster_config:
        cluster_cfg = load_yaml(args.ray_cluster_config)
        if cluster_cfg:
            apply_cluster_config(args, cluster_cfg)

    # Apply auto-resources if requested
    if args.auto_resources:
        apply_auto_resources(args)

    # Print banner
    print("=" * 70)
    print("🀄 Mahjong PBT Swarm Training")
    print("=" * 70)
    print(f"Started:        {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"Engine:         {args.engine}")
    print(f"Architecture:   {args.model_type.upper()}")
    if args.model_type == "transformer":
        tf_cfg = cfg.get("transformer", {}) or {}
        print(f"  d_model:      {args.transformer_d_model or tf_cfg.get('d_model', 256)}")
        print(f"  nhead:        {args.transformer_nhead or tf_cfg.get('nhead', 8)}")
        print(f"  num_layers:   {args.transformer_num_layers or tf_cfg.get('num_layers', 4)}")
    print(f"State shape:    {tuple(args.state_shape)}")
    print(f"Opponent model: {args.enable_opponent_modeling}")
    print(f"Swarm size:     {args.num_samples} trials "
          f"({args.max_concurrent_trials} concurrent)")
    print(f"Iterations:     {args.max_iterations}")
    print(f"GPUs / runners: {args.num_gpus} / {args.num_env_runners}")
    print(f"Ray address:    {args.ray_address or 'local'}")
    print(f"LLM analysis:   {'enabled' if args.llm_progress_analysis else 'disabled'}")
    print("=" * 70)

    # Mock engine guard
    if args.engine == "mock":
        msg = (
            "\n" + "!" * 70 + "\n"
            "MOCK ENGINE SELECTED.\n"
            "MockEngineBridge does not implement Riichi Mahjong rules. Any reward\n"
            "curve, rank, or Tenhou PT produced by this run is a property of the\n"
            "mock, NOT of Mahjong skill. Use this only to verify that the training\n"
            "plumbing runs end to end.\n"
            + "!" * 70
        )
        print(msg)
        if not args.allow_mock:
            print("\nRefusing to start. Re-run with --allow_mock to acknowledge, "
                  "or select a real engine with --engine mjx|pymahjong.")
            return 2

    # Weight compatibility warning
    compat_warning = check_weight_compatibility(args.pretrained_weights, args.model_type)
    if compat_warning:
        print(f"\n⚠️  {compat_warning}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ==========================================
    # Initialize curriculum
    # ==========================================
    curriculum_manager: Optional[CurriculumManager] = None
    if not args.no_curriculum:
        try:
            curriculum_config = CurriculumConfig.from_yaml(args.curriculum_config)
            if curriculum_config.enabled:
                curriculum_manager = CurriculumManager(curriculum_config)
                print(f"\n📚 Curriculum enabled: {len(curriculum_config.stages)} stages")
        except Exception as exc:
            logger.warning("Curriculum init failed (%s); continuing without it.", exc)
    else:
        print("\n📚 Curriculum disabled")

    # ==========================================
    # Initialize league
    # ==========================================
    league_manager: Optional[LeagueManager] = None
    if not args.no_league:
        try:
            league_config = LeagueConfig.from_yaml(args.league_config)
            if league_config.enabled:
                league_manager = LeagueManager(league_config)
                print(f"\n🏆 League training enabled:")
                print(f"   League exploiters: {league_config.num_league_exploiters}")
                print(f"   Main exploiters:   {league_config.num_main_exploiters}")
                print(f"   Max historical:    {league_config.max_historical}")
                print(f"   Checkpoint freq:   {league_config.checkpoint_frequency}")

                if args.engine == "mock":
                    print("\n   ⚠️  WARNING: League training with mock engine is meaningless.")
                    print("      The mock doesn't play real Mahjong, so league dynamics")
                    print("      won't reflect actual strategic diversity.")
        except Exception as exc:
            logger.warning("League init failed (%s); continuing without it.", exc)
    else:
        print("\n🏆 League training disabled")

    # ==========================================
    # Initialize LLM Director
    # ==========================================
    llm_director = None
    if args.llm_progress_analysis and args.llm_config:
        if not LLM_AVAILABLE:
            logger.warning(
                "LLM director requested but src.llm_director is not importable. "
                "Continuing without LLM analysis."
            )
        else:
            try:
                llm_director = StrategicDirector.from_config(args.llm_config)
                print(f"\n🤖 LLM Director enabled:")
                print(f"   Config: {args.llm_config}")
                print(f"   Analysis frequency: every {args.llm_analysis_frequency} iterations")
                if args.engine == "mock":
                    print("\n   ⚠️  WARNING: LLM analysis with mock engine is commentary,")
                    print("      not strategic insight. The metrics are properties of the mock.")
            except Exception as exc:
                logger.warning("LLM director init failed (%s); continuing without it.", exc)
                llm_director = None
    elif args.llm_progress_analysis and not args.llm_config:
        logger.warning("--llm_progress_analysis requires --llm_config; ignoring.")

    # ==========================================
    # Initialize W&B
    # ==========================================
    tracker: Optional[ExperimentTracker] = None
    wandb_callback_cls = None

    if not args.no_wandb:
        try:
            tcfg = TrackerConfig.from_yaml(args.wandb_config)
            tags = list(args.wandb_tags) + [
                f"engine:{args.engine}",
                f"arch:{args.model_type}",
            ]
            if curriculum_manager is not None:
                tags.append("curriculum")
            if league_manager is not None:
                tags.append("league")
            if args.enable_opponent_modeling:
                tags.append("opponent_modeling")
            if llm_director is not None:
                tags.append("llm_analysis")
            if args.ray_address:
                tags.append("distributed")

            tcfg.tags = tags
            tcfg.run_name = args.wandb_run_name or (
                f"rl-pbt-{args.model_type}-{datetime.now():%Y%m%d-%H%M%S}"
            )
            tcfg.group = tcfg.group or f"rl-pbt-{args.model_type}"
            tracker = ExperimentTracker(tcfg)

            tracker.log_config({
                "engine": args.engine,
                "model_type": args.model_type,
                "state_shape": list(args.state_shape),
                "enable_opponent_modeling": args.enable_opponent_modeling,
                "num_samples": args.num_samples,
                "max_iterations": args.max_iterations,
                "pretrained_weights": args.pretrained_weights,
                "ray_address": args.ray_address,
                "auto_resources": args.auto_resources,
                "pbt": {k: v for k, v in cfg.items()
                        if k not in ("transformer", "transformer_mutations")},
                "transformer": (cfg.get("transformer", {})
                                if args.model_type == "transformer" else None),
                "curriculum": (
                    {
                        "enabled": True,
                        "num_stages": len(curriculum_manager.config.stages),
                        "stage_names": [s.name for s in curriculum_manager.config.stages],
                    }
                    if curriculum_manager is not None else None
                ),
                "league": (
                    {
                        "enabled": True,
                        "num_league_exploiters": league_manager.config.num_league_exploiters,
                        "num_main_exploiters": league_manager.config.num_main_exploiters,
                        "max_historical": league_manager.config.max_historical,
                    }
                    if league_manager is not None else None
                ),
                "llm": (
                    {
                        "enabled": True,
                        "config_path": args.llm_config,
                        "analysis_frequency": args.llm_analysis_frequency,
                    }
                    if llm_director is not None else None
                ),
            })
            wandb_callback_cls = create_rllib_wandb_callback(tcfg)
        except Exception as exc:
            logger.warning("W&B init failed (%s); continuing without tracking.", exc)
            tracker = None

    # ==========================================
    # Initialize Ray
    # ==========================================
    initialize_ray(args)

    exit_code = 0
    llm_callback: Optional[LLMProgressCallback] = None

    try:
        register_components(args, cfg)
        ppo_config = build_ppo_config(args, cfg, league_manager)
        scheduler = build_scheduler(cfg, args.model_type)

        # Build callbacks
        callbacks: List[Any] = []
        if wandb_callback_cls is not None:
            callbacks.append(wandb_callback_cls())
        if curriculum_manager is not None:
            cb_cls = create_curriculum_callback(curriculum_manager)
            if cb_cls is not None:
                callbacks.append(cb_cls())
        if league_manager is not None:
            callbacks.append(LeagueCallback(league_manager, tracker))
        if llm_director is not None:
            llm_callback = LLMProgressCallback(
                director=llm_director,
                analysis_frequency=args.llm_analysis_frequency,
                tracker=tracker,
            )
            callbacks.append(llm_callback)

        tuner = tune.Tuner(
            "PPO",
            param_space=ppo_config.to_dict(),
            tune_config=tune.TuneConfig(
                scheduler=scheduler,
                num_samples=args.num_samples,
                max_concurrent_trials=args.max_concurrent_trials,
            ),
            run_config=RunConfig(
                name=f"mahjong_pbt_{args.model_type}",
                storage_path=str(Path(args.output_dir).resolve()),
                stop={"training_iteration": args.max_iterations},
                callbacks=callbacks,
                checkpoint_config=CheckpointConfig(
                    checkpoint_frequency=args.checkpoint_freq,
                    num_to_keep=5,
                    checkpoint_score_attribute=PBT_METRIC,
                    checkpoint_score_order="max",
                ),
                verbose=1,
            ),
        )

        logger.info("Launching swarm...")
        results = tuner.fit()

        errored = [r for r in results if r.error is not None]
        if errored:
            logger.error("%d/%d trials errored.", len(errored), len(results))
            for r in errored[:3]:
                logger.error("  %s: %s", r.path, r.error)
            exit_code = 1

        valid = [r for r in results if r.error is None and r.metrics]
        if not valid:
            logger.error("No successful trials. Nothing to report.")
            return 1

        best = results.get_best_result(metric=PBT_METRIC, mode="max")
        print("\n" + "=" * 70)
        print(f"🏆 Best trial ({args.model_type.upper()})")
        print("=" * 70)
        print(f"  {PBT_METRIC}: {best.metrics.get(PBT_METRIC)}")
        print(f"  iterations:   {best.metrics.get('training_iteration')}")
        ckpt_path = best.checkpoint.path if best.checkpoint else None
        print(f"  checkpoint:   {ckpt_path}")

        for key in ("lr", "entropy_coeff", "clip_param", "sgd_minibatch_size"):
            if key in (best.config or {}):
                print(f"  {key}: {best.config[key]}")

        if args.model_type == "transformer":
            for key in ("transformer_d_model", "transformer_num_layers"):
                if key in (best.config or {}):
                    print(f"  {key}: {best.config[key]}")

        if curriculum_manager is not None:
            print(f"\n📚 Curriculum history:")
            for entry in curriculum_manager.history():
                print(f"   iter {entry['total_iterations']:>4}: "
                      f"{entry['event']:>8} → stage {entry['stage_idx']} "
                      f"({entry['stage_name']})")

        if league_manager is not None:
            stats = league_manager.get_stats()
            print(f"\n🏆 League statistics:")
            print(f"   Historical opponents: {stats['num_historical']}")
            print(f"   Main agent win rate:  {stats['main_win_rate']:.2%}")

        if llm_callback is not None:
            history = llm_callback.get_analysis_history()
            print(f"\n🤖 LLM analysis statistics:")
            print(f"   Analyses performed: {len(history)}")
            if history:
                print(f"   Last analysis at iteration: {history[-1]['iteration']}")

        print("=" * 70)

        if args.engine == "mock":
            print("\nREMINDER: the numbers above come from the mock engine. "
                  "They are not a measure of Mahjong strength.")

        # ==========================================
        # Log final summary and artifacts
        # ==========================================
        if tracker:
            summary_data = {
                "best_episode_reward_mean": best.metrics.get(PBT_METRIC),
                "best_training_iteration": best.metrics.get("training_iteration"),
                "trials_total": len(results),
                "trials_errored": len(errored),
                "engine": args.engine,
                "model_type": args.model_type,
                "ray_address": args.ray_address,
            }
            if curriculum_manager is not None:
                summary_data["curriculum_final_stage"] = (
                    curriculum_manager.current_stage().name
                )
            if league_manager is not None:
                summary_data["league_num_historical"] = len(
                    league_manager.historical_opponents
                )
                summary_data["league_main_win_rate"] = (
                    league_manager.main_agent.win_rate
                    if league_manager.main_agent else 0.0
                )
            if llm_callback is not None:
                summary_data["llm_analyses_performed"] = len(
                    llm_callback.get_analysis_history()
                )

            tracker.log_summary(summary_data)

            if ckpt_path and Path(ckpt_path).exists():
                tracker.log_artifact(
                    name=f"rl-model-best-{args.model_type}",
                    artifact_type="model",
                    path=ckpt_path,
                    metadata={
                        "engine": args.engine,
                        "model_type": args.model_type,
                        "metric": best.metrics.get(PBT_METRIC),
                        "curriculum": curriculum_manager is not None,
                        "league": league_manager is not None,
                        "llm_analysis": llm_callback is not None,
                        "distributed": args.ray_address is not None,
                    },
                    aliases=["latest", "best"],
                )

            if league_manager is not None:
                league_state_path = Path(args.output_dir) / "league_state.json"
                league_manager.save_state(str(league_state_path))
                tracker.log_artifact(
                    name="league-state",
                    artifact_type="league_state",
                    path=league_state_path,
                )

            if llm_callback is not None:
                history = llm_callback.get_analysis_history()
                if history:
                    history_path = Path(args.output_dir) / "llm_progress_analysis.json"
                    with open(history_path, "w", encoding="utf-8") as f:
                        json.dump(history, f, indent=2, ensure_ascii=False)
                    tracker.log_artifact(
                        name="llm-progress-analysis",
                        artifact_type="llm_analysis",
                        path=history_path,
                        metadata={"num_analyses": len(history)},
                    )
                    logger.info("LLM progress analysis saved to %s", history_path)

    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        exit_code = 130
    except Exception as exc:
        logger.exception("Training failed: %s", exc)
        exit_code = 1
    finally:
        if tracker:
            tracker.finish(exit_code=exit_code)
        ray.shutdown()
        logger.info("Ray shut down.")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())