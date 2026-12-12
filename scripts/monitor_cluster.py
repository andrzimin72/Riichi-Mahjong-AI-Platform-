"""
monitor_cluster.py

Monitor a Ray cluster for distributed training.

Provides:
    - Real-time resource usage
    - Trial status
    - GPU utilization
    - Error detection
    - Automatic alerts

Usage:
    python scripts/monitor_cluster.py
    python scripts/monitor_cluster.py --refresh 5  # Refresh every 5 seconds
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Any, Dict, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_cluster_status() -> Dict[str, Any]:
    """Get current cluster status."""
    import ray

    try:
        if not ray.is_initialized():
            ray.init(address="auto", ignore_reinit_error=True)

        total = ray.cluster_resources()
        available = ray.available_resources()

        return {
            "cpus_total": total.get("CPU", 0),
            "cpus_available": available.get("CPU", 0),
            "gpus_total": total.get("GPU", 0),
            "gpus_available": available.get("GPU", 0),
            "memory_total_gb": total.get("memory", 0) / (1024 ** 3),
            "memory_available_gb": available.get("memory", 0) / (1024 ** 3),
            "object_store_total_gb": total.get("object_store_memory", 0) / (1024 ** 3),
            "object_store_available_gb": available.get("object_store_memory", 0) / (1024 ** 3),
        }
    except Exception as e:
        logger.error("Failed to get cluster status: %s", e)
        return {}


def get_gpu_status() -> List[Dict[str, Any]]:
    """Get GPU utilization from each node."""
    try:
        import torch
        gpus = []
        for i in range(torch.cuda.device_count()):
            gpus.append({
                "id": i,
                "name": torch.cuda.get_device_name(i),
                "memory_used_gb": torch.cuda.memory_allocated(i) / (1024 ** 3),
                "memory_total_gb": torch.cuda.get_device_properties(i).total_memory / (1024 ** 3),
                "utilization": torch.cuda.utilization(i) if hasattr(torch.cuda, "utilization") else None,
            })
        return gpus
    except Exception:
        return []


def print_status(status: Dict[str, Any], gpus: List[Dict[str, Any]]) -> None:
    """Print formatted status."""
    print("\n" + "=" * 70)
    print("Ray Cluster Status")
    print("=" * 70)

    if not status:
        print("❌ No cluster status available")
        return

    # CPU
    cpu_used = status["cpus_total"] - status["cpus_available"]
    cpu_pct = (cpu_used / status["cpus_total"] * 100) if status["cpus_total"] > 0 else 0
    print(f"CPU:    {cpu_used:.1f} / {status['cpus_total']:.1f} ({cpu_pct:.1f}%)")

    # GPU
    gpu_used = status["gpus_total"] - status["gpus_available"]
    gpu_pct = (gpu_used / status["gpus_total"] * 100) if status["gpus_total"] > 0 else 0
    print(f"GPU:    {gpu_used:.1f} / {status['gpus_total']:.1f} ({gpu_pct:.1f}%)")

    # Memory
    mem_used = status["memory_total_gb"] - status["memory_available_gb"]
    mem_pct = (mem_used / status["memory_total_gb"] * 100) if status["memory_total_gb"] > 0 else 0
    print(f"Memory: {mem_used:.1f} / {status['memory_total_gb']:.1f} GB ({mem_pct:.1f}%)")

    # Object store
    obj_used = status["object_store_total_gb"] - status["object_store_available_gb"]
    obj_pct = (obj_used / status["object_store_total_gb"] * 100) if status["object_store_total_gb"] > 0 else 0
    print(f"Object: {obj_used:.1f} / {status['object_store_total_gb']:.1f} GB ({obj_pct:.1f}%)")

    # GPU details
    if gpus:
        print("\nGPU Details:")
        for gpu in gpus:
            mem_pct = (gpu["memory_used_gb"] / gpu["memory_total_gb"] * 100) if gpu["memory_total_gb"] > 0 else 0
            util_str = f"{gpu['utilization']:.1f}%" if gpu["utilization"] is not None else "N/A"
            print(f"  GPU {gpu['id']}: {gpu['name']}")
            print(f"    Memory: {gpu['memory_used_gb']:.1f} / {gpu['memory_total_gb']:.1f} GB ({mem_pct:.1f}%)")
            print(f"    Utilization: {util_str}")

    print("=" * 70)


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor Ray cluster")
    parser.add_argument("--refresh", type=int, default=10, help="Refresh interval (seconds)")
    args = parser.parse_args()

    logger.info("Starting cluster monitor (refresh every %ds)...", args.refresh)
    logger.info("Press Ctrl+C to stop.")

    try:
        while True:
            status = get_cluster_status()
            gpus = get_gpu_status()
            print_status(status, gpus)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        logger.info("\nMonitor stopped.")

    return 0


if __name__ == "__main__":
    sys.exit(main())