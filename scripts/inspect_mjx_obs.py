"""
inspect_mjx_obs.py (v2 - Comprehensive API Discovery)

Thorough diagnostic script to discover the mjx API.

This script will:
    1. Check if mjx is installed and importable
    2. Discover the mjx version and available classes
    3. Find the Environment class and its constructor signature
    4. Create an environment and inspect observations
    5. Discover the action space and legal action format
    6. Run a few steps to see how state evolves
    7. Generate a template for filling in mjx_bridge.py TODOs

Run this BEFORE filling in the TODO(MJX) markers in mjx_bridge.py.
Save the output — you'll need it to verify the reference implementation.

Usage:
    python scripts/inspect_mjx_obs.py
    python scripts/inspect_mjx_obs.py --output inspection_report.txt
"""

from __future__ import annotations

import argparse
import inspect
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class InspectionReport:
    """Accumulates inspection results for output."""

    def __init__(self):
        self.lines: List[str] = []
        self.sections: Dict[str, List[str]] = {}
        self._current_section: Optional[str] = None

    def section(self, name: str) -> None:
        self._current_section = name
        self.sections[name] = []
        self.lines.append(f"\n{'=' * 70}")
        self.lines.append(f"  {name}")
        self.lines.append('=' * 70)

    def info(self, msg: str) -> None:
        self.lines.append(f"  {msg}")
        if self._current_section:
            self.sections[self._current_section].append(msg)

    def success(self, msg: str) -> None:
        self.lines.append(f"  ✅ {msg}")
        if self._current_section:
            self.sections[self._current_section].append(f"✅ {msg}")

    def warning(self, msg: str) -> None:
        self.lines.append(f"  ⚠️  {msg}")
        if self._current_section:
            self.sections[self._current_section].append(f"⚠️  {msg}")

    def error(self, msg: str) -> None:
        self.lines.append(f"  ❌ {msg}")
        if self._current_section:
            self.sections[self._current_section].append(f"❌ {msg}")

    def data(self, key: str, value: Any) -> None:
        self.info(f"{key}: {value}")

    def save(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines))

    def print_all(self) -> None:
        print("\n".join(self.lines))


def inspect_installation(report: InspectionReport) -> Optional[Any]:
    """Step 1: Check mjx installation."""
    report.section("1. Installation Check")

    try:
        import mjx
        report.success(f"mjx is installed")
        report.data("Location", mjx.__file__)
    except ImportError as exc:
        report.error(f"mjx is NOT installed")
        report.info(f"Error: {exc}")
        report.info("")
        report.info("Install with:")
        report.info("  pip install 'git+https://github.com/sotetsuk/mjx.git'")
        report.info("  (requires jax / jaxlib — see repo README)")
        return None

    # Check JAX
    try:
        import jax
        report.success(f"jax is installed")
        report.data("JAX version", jax.__version__)
    except ImportError:
        report.warning("jax is not installed (mjx requires it)")

    return mjx


def inspect_version_and_attrs(mjx: Any, report: InspectionReport) -> None:
    """Step 2: Discover mjx version and public attributes."""
    report.section("2. Version and Public Attributes")

    version = getattr(mjx, "__version__", "unknown")
    report.data("mjx version", version)

    # List all public attributes
    public_attrs = sorted([a for a in dir(mjx) if not a.startswith("_")])
    report.data("Public attributes count", len(public_attrs))

    report.info("")
    report.info("Public attributes (first 40):")
    for attr in public_attrs[:40]:
        obj = getattr(mjx, attr)
        obj_type = type(obj).__name__
        report.info(f"  - {attr} ({obj_type})")

    if len(public_attrs) > 40:
        report.info(f"  ... and {len(public_attrs) - 40} more")

    # Look for environment-like classes
    env_candidates = [a for a in public_attrs if any(
        kw in a.lower() for kw in ["env", "environment", "game", "mahjong"]
    )]
    report.info("")
    report.info("Environment-like classes:")
    for c in env_candidates:
        report.info(f"  - {c}")


def find_env_class(mjx: Any, report: InspectionReport) -> Optional[Any]:
    """Step 3: Find the environment class."""
    report.section("3. Environment Class Discovery")

    # Try common names in priority order
    candidates = ["Env", "Environment", "MahjongEnv", "Mahjong", "Game"]
    env_class = None

    for name in candidates:
        if hasattr(mjx, name):
            env_class = getattr(mjx, name)
            report.success(f"Found environment class: mjx.{name}")
            report.data("Class", env_class)

            # Inspect constructor signature
            try:
                sig = inspect.signature(env_class.__init__)
                report.data("Constructor signature", str(sig))
                report.info("Parameters:")
                for param_name, param in sig.parameters.items():
                    if param_name == "self":
                        continue
                    report.info(f"    {param_name}: {param}")
            except (ValueError, TypeError) as e:
                report.warning(f"Could not inspect constructor: {e}")
            break

    if env_class is None:
        report.error("Could not find environment class")
        report.info("Tried: " + ", ".join(candidates))
        report.info("")
        report.info("You'll need to manually find the environment class.")
        report.info("Look for classes that might represent a Mahjong game.")

    return env_class


def create_env(env_class: Any, report: InspectionReport) -> Optional[Any]:
    """Step 4: Create an environment instance."""
    report.section("4. Environment Creation")

    if env_class is None:
        report.error("Cannot create environment — no env class found")
        return None

    # Try different constructor patterns
    attempts = [
        (lambda: env_class(), "no args"),
        (lambda: env_class(seed=42), "seed=42"),
        (lambda: env_class(num_players=4), "num_players=4"),
        (lambda: env_class(seed=42, num_players=4), "seed=42, num_players=4"),
    ]

    for attempt_fn, desc in attempts:
        try:
            env = attempt_fn()
            report.success(f"Created environment with: {desc}")
            report.data("Environment type", type(env).__name__)
            return env
        except Exception as e:
            report.warning(f"Failed with {desc}: {type(e).__name__}: {e}")

    report.error("Could not create environment with any attempt")
    return None


def inspect_observation(env: Any, report: InspectionReport) -> Optional[Any]:
    """Step 5: Get and inspect an observation."""
    report.section("5. Observation Inspection")

    # Try different reset patterns
    obs = None
    for reset_attempt in [
        lambda: env.reset(),
        lambda: env.reset(seed=42),
        lambda: env.reset(42),
    ]:
        try:
            obs = reset_attempt()
            report.success(f"Got observation from reset")
            break
        except Exception as e:
            report.warning(f"Reset attempt failed: {e}")

    if obs is None:
        report.error("Could not get observation")
        return None

    report.data("Observation type", type(obs).__name__)

    # Inspect based on type
    if hasattr(obs, "shape"):
        report.data("Shape", obs.shape)
        report.data("Dtype", obs.dtype)
        try:
            report.data("Min", float(obs.min()))
            report.data("Max", float(obs.max()))
            report.data("Mean", float(obs.mean()))
        except Exception:
            pass

        # Try to convert to numpy for inspection
        try:
            import numpy as np
            arr = np.asarray(obs)
            report.data("As numpy shape", arr.shape)
            report.data("As numpy dtype", arr.dtype)

            # Show a small sample
            if arr.size < 1000:
                report.info("Full content:")
                report.info(f"  {arr}")
            else:
                report.info("Sample (first 10x10):")
                report.info(f"  {arr.flat[:100]}")
        except Exception as e:
            report.warning(f"Could not convert to numpy: {e}")

    elif isinstance(obs, dict):
        report.data("Keys", list(obs.keys()))
        for key, val in list(obs.items())[:10]:
            report.info(f"  {key}:")
            report.info(f"    type: {type(val).__name__}")
            if hasattr(val, "shape"):
                report.info(f"    shape: {val.shape}")
                report.info(f"    dtype: {val.dtype}")
            else:
                report.info(f"    value: {val}")

    elif isinstance(obs, (list, tuple)):
        report.data("Length", len(obs))
        for i, item in enumerate(obs[:5]):
            report.info(f"  [{i}]: type={type(item).__name__}")
            if hasattr(item, "shape"):
                report.info(f"       shape={item.shape}")

    else:
        report.info(f"Value: {obs}")

    return obs


def inspect_legal_actions(env: Any, obs: Any, report: InspectionReport) -> None:
    """Step 6: Discover legal action format."""
    report.section("6. Legal Actions Discovery")

    # Try various methods to get legal actions
    attempts = [
        ("env.legal_actions()", lambda: env.legal_actions()),
        ("env.legal_actions(obs)", lambda: env.legal_actions(obs)),
        ("env.get_legal_actions()", lambda: env.get_legal_actions()),
        ("env.get_legal_actions(obs)", lambda: env.get_legal_actions(obs)),
        ("env.action_mask", lambda: env.action_mask),
        ("obs.legal_actions", lambda: obs.legal_actions),
        ("obs.action_mask", lambda: obs.action_mask),
    ]

    for desc, attempt in attempts:
        try:
            legal = attempt()
            report.success(f"Got legal actions via {desc}")
            report.data("Type", type(legal).__name__)

            if hasattr(legal, "shape"):
                report.data("Shape", legal.shape)
                report.data("Dtype", legal.dtype)
                try:
                    import numpy as np
                    arr = np.asarray(legal)
                    if arr.size < 100:
                        report.info(f"Content: {arr}")
                    else:
                        nonzero = np.nonzero(arr)
                        report.info(f"Non-zero count: {len(nonzero[0]) if nonzero else 0}")
                        if len(nonzero) > 0 and len(nonzero[0]) > 0:
                            report.info(f"First 20 non-zero indices: {nonzero[0][:20]}")
                except Exception:
                    pass
            elif isinstance(legal, (list, tuple)):
                report.data("Length", len(legal))
                report.info(f"First 20: {list(legal)[:20]}")
            else:
                report.info(f"Value: {legal}")
            return
        except Exception as e:
            report.warning(f"{desc} failed: {e}")

    report.error("Could not find legal actions method")
    report.info("You'll need to manually discover the legal action format.")


def inspect_step(env: Any, obs: Any, report: InspectionReport) -> None:
    """Step 7: Try stepping the environment."""
    report.section("7. Step Inspection")

    # Try to find a valid action first
    legal_action = None
    for attempt in [
        lambda: env.legal_actions() if hasattr(env, "legal_actions") else None,
        lambda: env.legal_actions(obs) if hasattr(env, "legal_actions") else None,
        lambda: obs.legal_actions if hasattr(obs, "legal_actions") else None,
    ]:
        try:
            result = attempt()
            if result is not None:
                import numpy as np
                arr = np.asarray(result)
                if arr.size > 0:
                    legal_action = int(arr.flat[0])
                    break
        except Exception:
            continue

    if legal_action is None:
        legal_action = 0  # Fallback
        report.warning("Using fallback action=0 for step test")
    else:
        report.data("Using action", legal_action)

    # Try different step patterns
    step_attempts = [
        (lambda: env.step(legal_action), "env.step(action)"),
        (lambda: env.step(legal_action, player=0), "env.step(action, player=0)"),
        (lambda: env.step({0: legal_action}), "env.step({0: action})"),
    ]

    for attempt_fn, desc in step_attempts:
        try:
            result = attempt_fn()
            report.success(f"Step succeeded via {desc}")
            report.data("Result type", type(result).__name__)

            if isinstance(result, tuple):
                report.data("Tuple length", len(result))
                for i, item in enumerate(result):
                    report.info(f"  [{i}]: type={type(item).__name__}")
                    if hasattr(item, "shape"):
                        report.info(f"       shape={item.shape}")
            return
        except Exception as e:
            report.warning(f"{desc} failed: {type(e).__name__}: {e}")

    report.error("Could not step environment")


def generate_template(report: InspectionReport) -> None:
    """Step 8: Generate a template for filling in TODOs."""
    report.section("8. Template for mjx_bridge.py")

    report.info("")
    report.info("Based on the inspection above, here's what you need to fill in:")
    report.info("")
    report.info("1. _ACTION_TO_MJX table:")
    report.info("   - Find how mjx encodes actions (discards, riichi, pon, etc.)")
    report.info("   - Map our 46-action IDs to mjx's encoding")
    report.info("")
    report.info("2. ObservationConverter.convert():")
    report.info("   - Extract hand, discards, melds, dora, riichi from mjx obs")
    report.info("   - Use the channel writers already implemented")
    report.info("")
    report.info("3. LegalActionExtractor.extract():")
    report.info("   - Find how mjx exposes legal actions")
    report.info("   - Map them to our 46-action space")
    report.info("")
    report.info("4. MjxEngineBridge.reset():")
    report.info("   - Use the constructor pattern that worked above")
    report.info("")
    report.info("5. MjxEngineBridge.step():")
    report.info("   - Use the step pattern that worked above")
    report.info("   - Handle the return format (tuple, dict, etc.)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect mjx API")
    parser.add_argument("--output", type=str, default=None,
                        help="Save report to file")
    args = parser.parse_args()

    report = InspectionReport()
    report.section("mjx API Inspection Report")
    report.info(f"Python: {sys.version}")
    report.info(f"Date: {__import__('datetime').datetime.now().isoformat()}")

    # Run all inspection steps
    mjx = inspect_installation(report)
    if mjx is None:
        report.print_all()
        if args.output:
            report.save(Path(args.output))
        return 1

    inspect_version_and_attrs(mjx, report)
    env_class = find_env_class(mjx, report)
    env = create_env(env_class, report)

    obs = None
    if env is not None:
        obs = inspect_observation(env, report)
        inspect_legal_actions(env, obs, report)
        inspect_step(env, obs, report)

    generate_template(report)

    report.section("Summary")
    report.info("")
    report.info("Use the information above to fill in the TODO(MJX) markers in:")
    report.info("  src/env/mjx_bridge.py")
    report.info("")
    report.info("Then run:")
    report.info("  python scripts/test_mjx_bridge.py")
    report.info("")
    report.info("To verify the bridge works end-to-end.")

    report.print_all()

    if args.output:
        report.save(Path(args.output))
        print(f"\n💾 Report saved to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())