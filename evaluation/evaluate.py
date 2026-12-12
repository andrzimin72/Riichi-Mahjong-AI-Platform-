"""
evaluate.py

Evaluate a trained Mahjong agent and report comprehensive metrics.

Now includes optional LLM Strategic Director integration:
    - Mode 1 (post-game analysis): Generate analysis reports after each game
    - Mode 2 (real-time advice): Log LLM advice during games for analysis

HONESTY CONTRACT
----------------
This script reports ONLY outcomes produced by the game engine. It never
synthesises ranks, wins, or Tenhou PT.

  * With --engine mock, the engine does not play Mahjong. Placement numbers are
    properties of the mock. The report is labelled MOCK — NOT A STRENGTH MEASURE.
  * Hand-level metrics (win rate, deal-in rate, riichi success) require the
    engine to emit per-hand results. If it does not, those sections are reported
    as UNAVAILABLE rather than filled with plausible-looking numbers.

Usage:
    # Basic evaluation
    python evaluation/evaluate.py --checkpoint_path checkpoints/best/ --num_games 20

    # With LLM post-game analysis
    python evaluation/evaluate.py --checkpoint_path checkpoints/best/ \\
        --num_games 20 --llm_analyze --llm_config configs/llm_director.yaml

    # With LLM real-time advice logging
    python evaluation/evaluate.py --checkpoint_path checkpoints/best/ \\
        --num_games 20 --llm_advise --llm_config configs/llm_director.yaml

    # Compare two checkpoints
    python evaluation/evaluate.py --checkpoint_path ckptA/ --compare ckptB/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.env.mahjong_env import MahjongMultiAgentEnv
from src.evaluation.metrics import (
    EvaluationMetrics,
    GameResult,
    HandResult,
    calculate_tenhou_pt,
)
from src.models.actor_critic import MahjongActorCritic

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import ray
    from ray.rllib.algorithms.algorithm import Algorithm
    RLLIB_AVAILABLE = True
except ImportError:
    RLLIB_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_STATE_SHAPE = (34, 4, 32)
POLICY_ID = "shared_policy"
ACT_PASS = 34
MAIN_AGENT_ID = "player_0"


# ======================================================================
# Agents
# ======================================================================
class BaseAgent:
    def __init__(self, agent_id: str):
        self.agent_id = agent_id

    def get_action(self, obs: Dict[str, Any]) -> int:
        raise NotImplementedError

    def cleanup(self) -> None:
        pass


class RandomAgent(BaseAgent):
    def __init__(self, agent_id: str, seed: Optional[int] = None):
        super().__init__(agent_id)
        self.rng = np.random.default_rng(seed)

    def get_action(self, obs: Dict[str, Any]) -> int:
        legal = np.flatnonzero(np.asarray(obs["action_mask"]) == 1)
        if legal.size == 0:
            return ACT_PASS
        return int(self.rng.choice(legal))


class BCAgent(BaseAgent):
    def __init__(self, agent_id: str, weights_path: str,
                 state_shape: Tuple[int, int, int] = DEFAULT_STATE_SHAPE,
                 device: str = "cpu", deterministic: bool = True):
        super().__init__(agent_id)
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"BC weights not found: {path}")

        self.device = device
        self.deterministic = deterministic
        self.model = MahjongActorCritic(num_actions=46, state_shape=state_shape)
        self.model.load_state_dict(
            torch.load(path, map_location=device, weights_only=True)
        )
        self.model.to(device).eval()

    def get_action(self, obs: Dict[str, Any]) -> int:
        state = torch.as_tensor(obs["state"], dtype=torch.float32,
                                device=self.device).unsqueeze(0)
        mask = torch.as_tensor(obs["action_mask"], dtype=torch.int8,
                               device=self.device).unsqueeze(0)
        with torch.no_grad():
            _, _, probs = self.model({"state": state, "action_mask": mask})
            if self.deterministic:
                return int(torch.argmax(probs, dim=-1).item())
            return int(torch.multinomial(probs, num_samples=1).item())


class RLlibAgent(BaseAgent):
    def __init__(self, agent_id: str, checkpoint_path: str,
                 explore: bool = False):
        super().__init__(agent_id)
        if not RLLIB_AVAILABLE:
            raise RuntimeError("Ray RLlib not installed: pip install 'ray[rllib]'")

        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, log_to_driver=False)

        logger.info("Loading RLlib checkpoint: %s", path)
        self.algorithm = Algorithm.from_checkpoint(str(path))
        self.explore = explore

        policies = getattr(self.algorithm.config, "policies", {}) or {}
        if POLICY_ID not in policies:
            raise KeyError(
                f"Checkpoint has no policy '{POLICY_ID}'. Found: {list(policies)}"
            )

    def get_action(self, obs: Dict[str, Any]) -> int:
        action = self.algorithm.compute_single_action(
            obs, policy_id=POLICY_ID, explore=self.explore,
        )
        if isinstance(action, (tuple, list)):
            action = action[0]
        return int(action)

    def cleanup(self) -> None:
        try:
            self.algorithm.stop()
        except Exception:
            pass


class SharedPolicyProxy(BaseAgent):
    """Reuses another agent's policy for self-play."""

    def __init__(self, agent_id: str, delegate: BaseAgent):
        super().__init__(agent_id)
        self.delegate = delegate

    def get_action(self, obs: Dict[str, Any]) -> int:
        return self.delegate.get_action(obs)


# ======================================================================
# Runner
# ======================================================================
class EvaluationRunner:
    def __init__(self, args: argparse.Namespace,
                 checkpoint_override: Optional[str] = None,
                 llm_director: Optional[Any] = None):
        self.args = args
        self.checkpoint_path = checkpoint_override or args.checkpoint_path
        self.state_shape = tuple(args.state_shape)
        self.metrics = EvaluationMetrics(agent_id=MAIN_AGENT_ID)
        self.env: Optional[MahjongMultiAgentEnv] = None
        self.main_agent: Optional[BaseAgent] = None
        self.opponents: Dict[str, BaseAgent] = {}
        self.game_summaries: List[Dict[str, Any]] = []
        self.hand_data_available = False
        self.start_time: Optional[float] = None

        # LLM integration
        self.llm_director = llm_director
        self.llm_reports: List[Dict[str, Any]] = []
        self.llm_advice_log: List[Dict[str, Any]] = []

    # ---------------- setup ----------------
    def setup(self) -> None:
        env_config = {
            "engine_type": self.args.engine,
            "engine_kwargs": self.args.engine_kwargs_dict(),
        }

        # Pass LLM config to env if advising is enabled
        if self.args.llm_advise and self.args.llm_config:
            try:
                import yaml
                with open(self.args.llm_config, "r", encoding="utf-8") as f:
                    llm_config = yaml.safe_load(f) or {}
                env_config["llm_director_config"] = llm_config
                env_config["llm_log_all_decisions"] = self.args.llm_log_all_decisions
            except Exception as e:
                logger.warning("Failed to load LLM config for env: %s", e)

        self.env = MahjongMultiAgentEnv(env_config)

        if self.args.agent == "rllib":
            if not self.checkpoint_path:
                raise ValueError("--agent rllib requires --checkpoint_path")
            self.main_agent = RLlibAgent(MAIN_AGENT_ID, self.checkpoint_path)
        elif self.args.agent == "bc":
            if not self.args.bc_weights:
                raise ValueError("--agent bc requires --bc_weights")
            self.main_agent = BCAgent(
                MAIN_AGENT_ID, self.args.bc_weights, self.state_shape,
                self.args.device,
            )
        else:
            self.main_agent = RandomAgent(MAIN_AGENT_ID, seed=self.args.seed)

        for seat in range(1, 4):
            aid = f"player_{seat}"
            if self.args.opponent_type == "self":
                self.opponents[aid] = SharedPolicyProxy(aid, self.main_agent)
            elif self.args.opponent_type == "random":
                self.opponents[aid] = RandomAgent(aid, seed=self.args.seed + seat)
            elif self.args.opponent_type == "bc":
                if not self.args.bc_weights:
                    raise ValueError("--opponent_type bc requires --bc_weights")
                self.opponents[aid] = BCAgent(
                    aid, self.args.bc_weights, self.state_shape, self.args.device,
                )
            else:
                raise ValueError(f"Unknown opponent type: {self.args.opponent_type}")

        logger.info("Main agent: %s | opponents: %s | engine: %s",
                    type(self.main_agent).__name__,
                    self.args.opponent_type, self.args.engine)

        if self.llm_director is not None:
            logger.info("LLM director enabled for evaluation")

    # ---------------- one game ----------------
    def _play_game(self, game_idx: int) -> Optional[GameResult]:
        obs, info = self.env.reset(seed=self.args.seed + game_idx)
        hands: List[HandResult] = []
        game_llm_advice: List[Dict[str, Any]] = []
        steps = 0
        final_rank: Optional[int] = None
        final_score: Optional[float] = None

        while steps < self.args.max_steps:
            if not obs:
                break

            actions: Dict[str, int] = {}
            for aid, ob in obs.items():
                agent = self.main_agent if aid == MAIN_AGENT_ID else self.opponents[aid]
                actions[aid] = agent.get_action(ob)

            obs, rewards, terminated, truncated, info = self.env.step(actions)
            steps += 1

            # Collect LLM advice from info
            if MAIN_AGENT_ID in info and "llm_advice" in info[MAIN_AGENT_ID]:
                advice = info[MAIN_AGENT_ID]["llm_advice"]
                game_llm_advice.append({
                    "step": steps,
                    "advice": advice,
                })

            # Hand-level results, if the engine emits them.
            payload = (info or {}).get(MAIN_AGENT_ID, {}).get("hand_result")
            if payload is not None:
                self.hand_data_available = True
                hands.append(self._to_hand_result(payload))

            main_info = (info or {}).get(MAIN_AGENT_ID, {})
            if "final_rank" in main_info and main_info["final_rank"] is not None:
                final_rank = int(main_info["final_rank"])
            if "final_score" in main_info and main_info["final_score"] is not None:
                final_score = float(main_info["final_score"])

            if all(terminated.values()) or all(truncated.values()):
                break

        # Fall back to the engine's authoritative accessors.
        engine = getattr(self.env, "engine", None)
        if final_rank is None and engine is not None:
            try:
                final_rank = int(engine.get_final_ranks()[MAIN_AGENT_ID])
            except Exception:
                pass
        if final_score is None and engine is not None:
            try:
                final_score = float(engine.get_final_scores()[MAIN_AGENT_ID])
            except Exception:
                pass

        if final_rank is None or final_score is None:
            logger.warning("Game %d: engine returned no final rank/score; skipping.",
                           game_idx)
            return None

        # Store LLM advice for this game
        if game_llm_advice:
            self.llm_advice_log.append({
                "game_idx": game_idx,
                "rank": final_rank,
                "advice_count": len(game_llm_advice),
                "advice": game_llm_advice,
            })

        return GameResult(
            agent_id=MAIN_AGENT_ID,
            rank=final_rank,
            final_score=final_score,
            hands=hands,
        )

    def _to_hand_result(self, payload: Any) -> HandResult:
        if isinstance(payload, HandResult):
            return payload
        d = dict(payload)
        d.pop("was_in_riichi", None)
        allowed = {
            "winner", "loser", "win_type", "hand_value", "is_exhaustive",
            "tenpai_players", "is_riichi_win", "riichi_declared_by",
            "dora_count", "agent_id", "round_wind", "honba",
        }
        d = {k: v for k, v in d.items() if k in allowed}
        d.setdefault("agent_id", MAIN_AGENT_ID)
        return HandResult(**d)

    # ---------------- loop ----------------
    def run(self) -> EvaluationMetrics:
        self.setup()
        self.start_time = time.time()

        iterator = range(self.args.num_games)
        if tqdm:
            iterator = tqdm(iterator, desc="Evaluating", unit="game")

        for game_idx in iterator:
            game = self._play_game(game_idx)
            if game is None:
                continue

            self.metrics.record_game(game)
            for hand in game.hands:
                self.metrics.record_hand(hand)

            # Post-game LLM analysis
            llm_report = None
            if self.llm_director is not None and self.args.llm_analyze:
                try:
                    summary = self.metrics.get_summary()
                    offensive = summary.get("offensive", {})
                    llm_report = self.llm_director.analyze_game(
                        game_result={
                            "agent_id": MAIN_AGENT_ID,
                            "rank": game.rank,
                            "final_score": game.final_score,
                        },
                        metrics={
                            "total_hands": offensive.get("total_hands", 0),
                            "wins": offensive.get("wins", 0),
                            "deal_ins": summary.get("defensive", {}).get("deal_ins", 0),
                            "riichi_declarations": offensive.get("riichi_declarations", 0),
                            "win_rate": offensive.get("win_rate", 0.0),
                            "deal_in_rate": summary.get("defensive", {}).get("deal_in_rate", 0.0),
                        },
                    )
                    if llm_report:
                        self.llm_reports.append({
                            "game_idx": game_idx,
                            "rank": game.rank,
                            "report": llm_report,
                        })
                except Exception as e:
                    logger.warning("LLM analysis failed for game %d: %s", game_idx, e)

            self.game_summaries.append({
                "game_idx": game_idx,
                "rank": game.rank,
                "score": game.final_score,
                "tenhou_pt": game.tenhou_pt,
                "hands_recorded": len(game.hands),
                "llm_report": llm_report is not None,
            })

            if tqdm and isinstance(iterator, tqdm):
                s = self.metrics.get_summary()["placement"]
                iterator.set_postfix(rank=f"{s['avg_rank']:.2f}",
                                     pt=f"{s['avg_tenhou_pt']:.1f}")

        logger.info("Evaluation finished in %.1fs", time.time() - self.start_time)
        return self.metrics

    # ---------------- reporting ----------------
    def print_report(self) -> None:
        if self.args.engine == "mock":
            print("\n" + "!" * 70)
            print("MOCK ENGINE — NOT A STRENGTH MEASUREMENT")
            print("MockEngineBridge does not implement Riichi Mahjong. The placement")
            print("numbers below describe the mock's behaviour, not Mahjong skill.")
            print("!" * 70)

        self.metrics.print_summary()

        if not self.hand_data_available:
            print("\n⚠️  HAND-LEVEL METRICS UNAVAILABLE")
            print("   The engine emitted no per-hand results, so win rate, deal-in")
            print("   rate, riichi success and tenpai rate could not be computed.")

        summary = self.metrics.get_summary()
        n = summary["placement"].get("games_played", 0)
        if n < self.args.min_games_for_rank_estimate:
            print(f"\n⚠️  Only {n} games recorded "
                  f"(< {self.args.min_games_for_rank_estimate}). Rank estimates from "
                  f"this sample are statistically meaningless.")

        # Print LLM statistics
        if self.llm_director is not None:
            print("\n🤖 LLM DIRECTOR STATISTICS")
            print("-" * 70)
            if self.args.llm_analyze:
                print(f"   Post-game analyses generated: {len(self.llm_reports)}")
            if self.args.llm_advise:
                env_stats = getattr(self.env, "get_llm_stats", lambda: {})()
                print(f"   Real-time advice queries: {env_stats.get('llm_queries', 0)}")
                print(f"   Advice given: {env_stats.get('llm_advice_count', 0)}")
                if "director_stats" in env_stats:
                    ds = env_stats["director_stats"]
                    if "advisor" in ds:
                        print(f"   Advisor cache hit rate: {ds['advisor'].get('cache_hit_rate', 0):.1%}")

    def save(self, tag: str = "") -> Path:
        out = Path(self.args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        suffix = f"_{tag}" if tag else ""

        summary = self.metrics.get_summary()
        record = {
            "timestamp": datetime.now().isoformat(),
            "engine": self.args.engine,
            "is_mock_engine": self.args.engine == "mock",
            "hand_level_metrics_available": self.hand_data_available,
            "checkpoint_path": self.checkpoint_path,
            "agent": self.args.agent,
            "opponent_type": self.args.opponent_type,
            "state_shape": list(self.state_shape),
            "games_requested": self.args.num_games,
            "summary": summary,
            "estimated_rank": self.metrics.estimate_tenhou_rank(),
            "games": self.game_summaries,
            "caveats": self._caveats(summary),
            "llm": {
                "enabled": self.llm_director is not None,
                "analyze_mode": self.args.llm_analyze,
                "advise_mode": self.args.llm_advise,
                "reports_count": len(self.llm_reports),
                "advice_log_count": len(self.llm_advice_log),
            },
        }

        path = out / f"evaluation_results{suffix}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        logger.info("Results written to %s", path)

        # Save LLM reports separately
        if self.llm_reports:
            reports_path = out / f"llm_reports{suffix}.json"
            with open(reports_path, "w", encoding="utf-8") as f:
                json.dump(self.llm_reports, f, indent=2, ensure_ascii=False)
            logger.info("LLM reports written to %s", reports_path)

        # Save LLM advice log separately
        if self.llm_advice_log:
            advice_path = out / f"llm_advice_log{suffix}.json"
            with open(advice_path, "w", encoding="utf-8") as f:
                json.dump(self.llm_advice_log, f, indent=2, ensure_ascii=False)
            logger.info("LLM advice log written to %s", advice_path)

        return path

    def _caveats(self, summary: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        if self.args.engine == "mock":
            out.append("Mock engine: results are not a measure of Mahjong strength.")
        if not self.hand_data_available:
            out.append("No hand-level data: offensive/defensive/efficiency metrics "
                       "are missing, not zero.")
        n = summary["placement"].get("games_played", 0)
        if n < self.args.min_games_for_rank_estimate:
            out.append(f"Only {n} games: rank estimate is not statistically meaningful.")
        return out

    def cleanup(self) -> None:
        if self.main_agent:
            self.main_agent.cleanup()
        for agent in self.opponents.values():
            if not isinstance(agent, SharedPolicyProxy):
                agent.cleanup()


# ======================================================================
# Comparison (works on summary dicts, not objects)
# ======================================================================
COMPARE_SPECS = [
    ("placement", "avg_rank", False),
    ("placement", "avg_tenhou_pt", True),
    ("placement", "fourth_place_rate", False),
    ("offensive", "win_rate", True),
    ("offensive", "riichi_success_rate", True),
    ("defensive", "deal_in_rate", False),
    ("defensive", "win_deal_in_ratio", True),
    ("advanced", "performance_index", True),
]


def compare_summaries(a: Dict[str, Any], b: Dict[str, Any],
                      name_a: str, name_b: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for category, metric, higher_better in COMPARE_SPECS:
        va = a.get(category, {}).get(metric)
        vb = b.get(category, {}).get(metric)
        if va is None or vb is None:
            continue
        if not np.isfinite(va) or not np.isfinite(vb):
            continue
        diff = vb - va
        winner = name_b if (diff > 0) == higher_better else name_a
        if abs(diff) < 1e-12:
            winner = "tie"
        out[f"{category}/{metric}"] = {
            name_a: va, name_b: vb, "diff": diff,
            "higher_is_better": higher_better, "winner": winner,
        }
    return out


def print_comparison_table(comp: Dict[str, Any], na: str, nb: str) -> None:
    print("\n" + "=" * 78)
    print(f"📊 Comparison: {na} vs {nb}")
    print("=" * 78)
    print(f"{'Metric':<34}{na:>12}{nb:>12}{'Δ (B-A)':>12}{'Winner':>8}")
    print("-" * 78)
    for key, d in comp.items():
        va, vb, diff = d[na], d[nb], d["diff"]
        if "rate" in key:
            sa, sb, sd = f"{va:.1%}", f"{vb:.1%}", f"{diff:+.1%}"
        else:
            sa, sb, sd = f"{va:.3f}", f"{vb:.3f}", f"{diff:+.3f}"
        print(f"{key:<34}{sa:>12}{sb:>12}{sd:>12}{d['winner']:>8}")
    print("=" * 78)


# ======================================================================
# CLI
# ======================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a Mahjong agent")

    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--compare", type=str, default=None,
                   help="Second checkpoint; enables comparison mode")
    p.add_argument("--agent", type=str, default="rllib",
                   choices=["rllib", "bc", "random"])
    p.add_argument("--bc_weights", type=str, default=None)

    p.add_argument("--engine", type=str, default="mock",
                   choices=["mock", "mjx", "pymahjong"])
    p.add_argument("--engine_kwargs", type=str, default="{}",
                   help="JSON dict of engine kwargs")
    p.add_argument("--allow_mock", action="store_true")

    p.add_argument("--num_games", type=int, default=100)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--opponent_type", type=str, default="self",
                   choices=["self", "random", "bc"])
    p.add_argument("--min_games_for_rank_estimate", type=int, default=200)

    p.add_argument("--state_shape", type=int, nargs=3,
                   default=list(DEFAULT_STATE_SHAPE))
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--output_dir", type=str, default="./evaluation_results")
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--wandb_config", type=str, default="./configs/wandb_config.yaml")
    p.add_argument("--verbose", action="store_true")

    # LLM Director arguments (NEW)
    llm_group = p.add_argument_group("LLM Strategic Director")
    llm_group.add_argument("--llm_config", type=str, default=None,
                           help="Path to LLM director config YAML")
    llm_group.add_argument("--llm_analyze", action="store_true",
                           help="Enable post-game LLM analysis (Mode 1)")
    llm_group.add_argument("--llm_advise", action="store_true",
                           help="Enable real-time LLM advice during games (Mode 2)")
    llm_group.add_argument("--llm_log_all_decisions", action="store_true",
                           help="Log LLM advice for ALL agents, not just main agent")

    args = p.parse_args()
    try:
        args.engine_kwargs_dict = lambda: json.loads(args.engine_kwargs)
    except json.JSONDecodeError as exc:
        p.error(f"--engine_kwargs is not valid JSON: {exc}")

    # Validate LLM args
    if (args.llm_analyze or args.llm_advise) and not args.llm_config:
        p.error("--llm_analyze or --llm_advise requires --llm_config")

    return args


def create_llm_director(args: argparse.Namespace) -> Optional[Any]:
    """Create an LLM director if configured."""
    if not (args.llm_analyze or args.llm_advise):
        return None
    if not args.llm_config:
        return None

    try:
        from src.llm_director import StrategicDirector
        director = StrategicDirector.from_config(args.llm_config)
        logger.info("LLM director created: analyze=%s, advise=%s",
                    args.llm_analyze, args.llm_advise)
        return director
    except Exception as e:
        logger.warning("Failed to create LLM director: %s", e)
        return None


def main() -> int:
    args = parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    print("=" * 70)
    print("🀄 Mahjong AI Evaluation")
    print("=" * 70)
    print(f"Engine:       {args.engine}")
    print(f"Agent:        {args.agent}")
    print(f"Opponents:    {args.opponent_type}")
    print(f"Games:        {args.num_games}")
    print(f"State shape:  {tuple(args.state_shape)}")
    print(f"LLM analyze:  {args.llm_analyze}")
    print(f"LLM advise:   {args.llm_advise}")
    print("=" * 70)

    if args.engine == "mock" and not args.allow_mock:
        print("\nMock engine selected. Results would not measure Mahjong strength.")
        print("Re-run with --allow_mock to acknowledge, or use --engine mjx|pymahjong.")
        return 2

    # Create LLM director
    llm_director = create_llm_director(args)

    tracker = None
    if not args.no_wandb:
        try:
            from src.utils.experiment_tracker import ExperimentTracker, TrackerConfig
            tcfg = TrackerConfig.from_yaml(args.wandb_config)
            tags = ["eval", args.agent, args.opponent_type, f"engine:{args.engine}"]
            if args.llm_analyze:
                tags.append("llm_analyze")
            if args.llm_advise:
                tags.append("llm_advise")
            tcfg.tags = tags
            tcfg.run_name = f"eval-{datetime.now():%Y%m%d-%H%M%S}"
            tcfg.group = "evaluation"
            tracker = ExperimentTracker(tcfg)
            tracker.log_config({
                "engine": args.engine,
                "agent": args.agent,
                "opponent_type": args.opponent_type,
                "num_games": args.num_games,
                "checkpoint_path": args.checkpoint_path,
                "state_shape": list(args.state_shape),
                "llm_analyze": args.llm_analyze,
                "llm_advise": args.llm_advise,
            })
        except Exception as exc:
            logger.warning("W&B disabled (%s).", exc)
            tracker = None

    exit_code = 0
    runners: List[EvaluationRunner] = []
    try:
        runner_a = EvaluationRunner(args, llm_director=llm_director)
        runners.append(runner_a)
        metrics_a = runner_a.run()
        runner_a.print_report()
        path_a = runner_a.save("A" if args.compare else "")
        summary_a = metrics_a.get_summary()

        if tracker:
            tracker.log_evaluation_summary(summary_a)
            tracker.log_summary({
                "engine": args.engine,
                "hand_metrics_available": runner_a.hand_data_available,
                "games_played": summary_a["placement"].get("games_played", 0),
                "avg_tenhou_pt": summary_a["placement"].get("avg_tenhou_pt"),
                "avg_rank": summary_a["placement"].get("avg_rank"),
                "llm_reports_count": len(runner_a.llm_reports),
                "llm_advice_count": len(runner_a.llm_advice_log),
            })
            tracker.log_artifact("eval-results", "results", path_a)

            # Log LLM reports as artifact
            if runner_a.llm_reports:
                reports_path = Path(args.output_dir) / "llm_reports.json"
                if reports_path.exists():
                    tracker.log_artifact("llm-reports", "llm_analysis", reports_path)

        if args.compare:
            runner_b = EvaluationRunner(
                args, checkpoint_override=args.compare, llm_director=llm_director,
            )
            runners.append(runner_b)
            metrics_b = runner_b.run()
            runner_b.print_report()
            runner_b.save("B")
            summary_b = metrics_b.get_summary()

            comp = compare_summaries(summary_a, summary_b, "A", "B")
            print_comparison_table(comp, "A", "B")

            if not runner_a.hand_data_available or not runner_b.hand_data_available:
                print("\n⚠️  Hand-level metrics missing for at least one run; "
                      "offensive/defensive rows are omitted or meaningless.")

            comp_path = Path(args.output_dir) / "comparison_results.json"
            with open(comp_path, "w", encoding="utf-8") as f:
                json.dump({
                    "checkpoint_a": args.checkpoint_path,
                    "checkpoint_b": args.compare,
                    "engine": args.engine,
                    "comparison": comp,
                }, f, indent=2)
            logger.info("Comparison written to %s", comp_path)

    except KeyboardInterrupt:
        logger.warning("Interrupted.")
        exit_code = 130
    except Exception as exc:
        logger.exception("Evaluation failed: %s", exc)
        exit_code = 1
    finally:
        for r in runners:
            r.cleanup()
        if tracker:
            tracker.finish(exit_code=exit_code)
        if RLLIB_AVAILABLE and ray.is_initialized():
            ray.shutdown()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())