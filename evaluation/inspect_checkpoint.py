"""
inspect_checkpoint.py

Utility to inspect PyTorch checkpoint files (.pth).

Use this to:
    - Verify a checkpoint was saved correctly
    - See what layers/weights it contains
    - Check parameter counts and shapes
    - Compare two checkpoints (e.g., BC vs RL-trained)
    - Validate compatibility with MahjongActorCritic / MahjongRLlibModel

Usage:
    python evaluation/inspect_checkpoint.py --input checkpoints/bc_pretrained.pth
    python evaluation/inspect_checkpoint.py --input checkpoints/bc_pretrained.pth --compare checkpoints/other.pth
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

logger = logging.getLogger(__name__)


# Expected layer names for our Mahjong model architecture
EXPECTED_LAYERS = [
    "conv1.weight", "conv1.bias",
    "bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var",
    "conv2.weight", "conv2.bias",
    "bn2.weight", "bn2.bias", "bn2.running_mean", "bn2.running_var",
    "conv3.weight", "conv3.bias",
    "bn3.weight", "bn3.bias", "bn3.running_mean", "bn3.running_var",
    "fc_shared.0.weight", "fc_shared.0.bias",
    "policy_head.weight", "policy_head.bias",
    "value_head.weight", "value_head.bias",
]


def load_checkpoint(path: Path, map_location: str = "cpu") -> Dict[str, Any]:
    """Load a PyTorch checkpoint, handling both state_dict and full checkpoints."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            # Full training checkpoint (from train_bc.py)
            return {
                "type": "training_checkpoint",
                "state_dict": checkpoint["model_state_dict"],
                "metadata": {
                    k: v for k, v in checkpoint.items() if k != "model_state_dict"
                },
            }
        elif any(k.endswith((".weight", ".bias")) for k in checkpoint.keys()):
            # Raw state_dict
            return {"type": "state_dict", "state_dict": checkpoint, "metadata": {}}
        else:
            return {"type": "unknown_dict", "state_dict": {}, "metadata": checkpoint}
    else:
        raise ValueError(f"Unexpected checkpoint format: {type(checkpoint).__name__}")


def analyze_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Analyze a state dict and return statistics."""
    analysis = {
        "num_layers": len(state_dict),
        "total_parameters": 0,
        "layers": [],
        "by_module": defaultdict(lambda: {"params": 0, "layers": 0}),
        "dtypes": defaultdict(int),
        "has_nan": False,
        "has_inf": False,
    }
    
    for name, tensor in state_dict.items():
        num_params = tensor.numel()
        analysis["total_parameters"] += num_params
        analysis["dtypes"][str(tensor.dtype)] += 1
        
        # Check for numerical issues
        if torch.isnan(tensor).any():
            analysis["has_nan"] = True
        if torch.isinf(tensor).any():
            analysis["has_inf"] = True
        
        # Extract module name (e.g., "conv1" from "conv1.weight")
        module = name.split(".")[0]
        analysis["by_module"][module]["params"] += num_params
        analysis["by_module"][module]["layers"] += 1
        
        # Layer stats
        layer_info = {
            "name": name,
            "shape": tuple(tensor.shape),
            "numel": num_params,
            "dtype": str(tensor.dtype),
            "mean": float(tensor.mean()) if tensor.is_floating_point() else None,
            "std": float(tensor.std()) if tensor.is_floating_point() else None,
            "min": float(tensor.min()) if tensor.is_floating_point() else None,
            "max": float(tensor.max()) if tensor.is_floating_point() else None,
        }
        analysis["layers"].append(layer_info)
    
    return analysis


def check_architecture_compatibility(analysis: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Check if the checkpoint matches our expected architecture."""
    issues = []
    state_dict_keys = {layer["name"] for layer in analysis["layers"]}
    
    # Check for expected layers
    missing = [l for l in EXPECTED_LAYERS if l not in state_dict_keys]
    extra = [l for l in state_dict_keys if l not in EXPECTED_LAYERS]
    
    if missing:
        issues.append(f"Missing expected layers: {missing}")
    if extra:
        issues.append(f"Unexpected extra layers: {extra}")
    
    # Check for numerical issues
    if analysis["has_nan"]:
        issues.append("⚠️  Checkpoint contains NaN values!")
    if analysis["has_inf"]:
        issues.append("⚠️  Checkpoint contains Inf values!")
    
    compatible = len(issues) == 0
    return compatible, issues


def print_report(path: Path, checkpoint: Dict[str, Any], analysis: Dict[str, Any]) -> None:
    """Print a human-readable report."""
    print("\n" + "=" * 70)
    print(f"📦 Checkpoint Inspector Report")
    print("=" * 70)
    print(f"File: {path}")
    print(f"Type: {checkpoint['type']}")
    print(f"Size: {path.stat().st_size / (1024*1024):.2f} MB")
    
    print(f"\n📊 Overview:")
    print(f"   Total layers: {analysis['num_layers']}")
    print(f"   Total parameters: {analysis['total_parameters']:,}")
    print(f"   Data types: {dict(analysis['dtypes'])}")
    
    if checkpoint["metadata"]:
        print(f"\n📝 Metadata:")
        for key, value in checkpoint["metadata"].items():
            print(f"   {key}: {value}")
    
    print(f"\n🧩 Parameters by Module:")
    for module, info in sorted(analysis["by_module"].items()):
        print(f"   {module:20s}: {info['params']:>10,} params ({info['layers']} tensors)")
    
    print(f"\n🔬 Layer Details:")
    print(f"   {'Name':<30s} {'Shape':<20s} {'Params':>10s} {'Mean':>10s} {'Std':>10s}")
    print(f"   {'-'*30} {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for layer in analysis["layers"]:
        shape_str = str(layer["shape"])
        mean_str = f"{layer['mean']:+.4f}" if layer["mean"] is not None else "N/A"
        std_str = f"{layer['std']:.4f}" if layer["std"] is not None else "N/A"
        print(f"   {layer['name']:<30s} {shape_str:<20s} {layer['numel']:>10,d} {mean_str:>10s} {std_str:>10s}")
    
    # Compatibility check
    compatible, issues = check_architecture_compatibility(analysis)
    print(f"\n🔍 Architecture Compatibility:")
    if compatible:
        print(f"   ✅ Checkpoint is compatible with MahjongActorCritic / MahjongRLlibModel")
    else:
        print(f"   ❌ Compatibility issues found:")
        for issue in issues:
            print(f"      • {issue}")
    
    print("=" * 70)


def compare_checkpoints(path1: Path, path2: Path) -> None:
    """Compare two checkpoints."""
    print(f"\n🔀 Comparing checkpoints:")
    print(f"   A: {path1}")
    print(f"   B: {path2}")
    
    cp1 = load_checkpoint(path1)
    cp2 = load_checkpoint(path2)
    a1 = analyze_state_dict(cp1["state_dict"])
    a2 = analyze_state_dict(cp2["state_dict"])
    
    keys1 = {l["name"] for l in a1["layers"]}
    keys2 = {l["name"] for l in a2["layers"]}
    
    only_in_a = keys1 - keys2
    only_in_b = keys2 - keys1
    common = keys1 & keys2
    
    print(f"\n   Layers only in A: {len(only_in_a)}")
    print(f"   Layers only in B: {len(only_in_b)}")
    print(f"   Common layers:    {len(common)}")
    
    print(f"\n   Parameter counts:")
    print(f"      A: {a1['total_parameters']:,}")
    print(f"      B: {a2['total_parameters']:,}")
    print(f"      Diff: {a2['total_parameters'] - a1['total_parameters']:+,}")
    
    # Compare weight statistics for common layers
    print(f"\n   Weight distribution comparison (common layers):")
    print(f"   {'Layer':<30s} {'A mean':>10s} {'B mean':>10s} {'Δ':>10s}")
    print(f"   {'-'*30} {'-'*10} {'-'*10} {'-'*10}")
    
    s1 = {l["name"]: l for l in a1["layers"]}
    s2 = {l["name"]: l for l in a2["layers"]}
    
    for name in sorted(common)[:15]:  # Show first 15
        mean_a = s1[name]["mean"]
        mean_b = s2[name]["mean"]
        if mean_a is not None and mean_b is not None:
            delta = mean_b - mean_a
            print(f"   {name:<30s} {mean_a:+10.4f} {mean_b:+10.4f} {delta:+10.4f}")
    
    if len(common) > 15:
        print(f"   ... ({len(common) - 15} more layers)")


def main():
    parser = argparse.ArgumentParser(description="Inspect PyTorch checkpoint files")
    parser.add_argument("--input", type=str, required=True, help="Path to .pth checkpoint")
    parser.add_argument("--compare", type=str, default=None, help="Optional second checkpoint to compare")
    parser.add_argument("--export-layers", type=str, default=None,
                        help="Export layer names to a text file")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    
    input_path = Path(args.input)
    checkpoint = load_checkpoint(input_path)
    analysis = analyze_state_dict(checkpoint["state_dict"])
    
    print_report(input_path, checkpoint, analysis)
    
    if args.compare:
        compare_checkpoints(input_path, Path(args.compare))
    
    if args.export_layers:
        export_path = Path(args.export_layers)
        with open(export_path, "w") as f:
            for layer in analysis["layers"]:
                f.write(f"{layer['name']}\t{layer['shape']}\t{layer['numel']}\n")
        print(f"\n💾 Layer list exported to {export_path}")


if __name__ == "__main__":
    main()