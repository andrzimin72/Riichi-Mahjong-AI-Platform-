"""
start_ray_cluster.py

Start a Ray cluster for distributed training.

Supports:
    - Single-node (local) cluster
    - Multi-node cluster (head + workers)
    - Automatic resource detection
    - Dashboard access
    - Prometheus metrics export

Usage:
    # Start head node
    python scripts/start_ray_cluster.py --mode head --config configs/ray_cluster.yaml

    # Start worker node (run on each worker machine)
    python scripts/start_ray_cluster.py --mode worker --head-address HEAD_IP:6379

    # Start single-node cluster (convenience)
    python scripts/start_ray_cluster.py --mode single --config configs/ray_cluster.yaml

    # Stop cluster
    python scripts/start_ray_cluster.py --mode stop
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def detect_resources() -> Dict[str, Any]:
    """Auto-detect available resources on this machine."""
    import ray

    resources = {
        "cpus": os.cpu_count() or 1,
        "hostname": socket.gethostname(),
        "ip": socket.gethostbyname(socket.gethostname()),
    }

    # Detect GPUs
    try:
        import torch
        resources["gpus"] = torch.cuda.device_count()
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


def start_head(config: Dict[str, Any]) -> None:
    """Start a Ray head node."""
    import ray

    cluster_cfg = config.get("cluster", {})
    head_cfg = cluster_cfg.get("head_node", {})

    num_cpus = head_cfg.get("num_cpus", os.cpu_count())
    num_gpus = head_cfg.get("num_gpus", 0)
    port = cluster_cfg.get("port", 6379)
    dashboard_port = cluster_cfg.get("dashboard_port", 8265)
    dashboard_host = cluster_cfg.get("dashboard_host", "0.0.0.0")

    logger.info("Starting Ray head node...")
    logger.info(f"  CPUs: {num_cpus}")
    logger.info(f"  GPUs: {num_gpus}")
    logger.info(f"  Port: {port}")
    logger.info(f"  Dashboard: http://{dashboard_host}:{dashboard_port}")

    ray.init(
        num_cpus=num_cpus,
        num_gpus=num_gpus,
        port=port,
        dashboard_host=dashboard_host,
        dashboard_port=dashboard_port,
        include_dashboard=cluster_cfg.get("monitoring", {}).get("dashboard_enabled", True),
        _metrics_export_port=(
            cluster_cfg.get("monitoring", {}).get("prometheus_port")
            if cluster_cfg.get("monitoring", {}).get("prometheus_enabled")
            else None
        ),
        configure_logging=True,
        logging_level="INFO",
    )

    logger.info("✅ Ray head node started")
    logger.info(f"   Address: {ray.get_runtime_context().gcs_address}")
    logger.info(f"   Dashboard: http://{socket.gethostbyname(socket.gethostname())}:{dashboard_port}")
    logger.info("")
    logger.info("To start training:")
    logger.info(f"  python src/training/train_rl.py --ray_address {ray.get_runtime_context().gcs_address}")
    logger.info("")
    logger.info("To join workers:")
    logger.info(f"  ray start --address={ray.get_runtime_context().gcs_address}")
    logger.info("")
    logger.info("Press Ctrl+C to stop the cluster.")

    # Keep running
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("\nShutting down Ray cluster...")
        ray.shutdown()


def start_worker(head_address: str) -> None:
    """Start a Ray worker node that joins an existing cluster."""
    import ray

    logger.info(f"Starting Ray worker node, joining {head_address}...")

    resources = detect_resources()
    logger.info(f"  Hostname: {resources['hostname']}")
    logger.info(f"  CPUs: {resources['cpus']}")
    logger.info(f"  GPUs: {resources['gpus']}")

    ray.init(
        address=head_address,
        num_cpus=resources["cpus"],
        num_gpus=resources["gpus"],
    )

    logger.info("✅ Ray worker node joined cluster")
    logger.info("Press Ctrl+C to disconnect.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("\nDisconnecting worker...")
        ray.shutdown()


def start_single(config: Dict[str, Any]) -> None:
    """Start a single-node cluster (convenience wrapper)."""
    # Force worker count to 0
    config.setdefault("cluster", {}).setdefault("worker_nodes", {})["count"] = 0
    start_head(config)


def stop_cluster() -> None:
    """Stop the local Ray cluster."""
    try:
        subprocess.run(["ray", "stop", "--force"], check=True)
        logger.info("✅ Ray cluster stopped")
    except subprocess.CalledProcessError as e:
        logger.warning("Failed to stop Ray cluster: %s", e)


def status() -> None:
    """Show cluster status."""
    import ray

    try:
        ray.init(address="auto", ignore_reinit_error=True)
        resources = ray.cluster_resources()
        available = ray.available_resources()

        print("\n" + "=" * 70)
        print("Ray Cluster Status")
        print("=" * 70)
        print(f"Total CPUs:   {resources.get('CPU', 0):.1f}")
        print(f"Available:    {available.get('CPU', 0):.1f}")
        print(f"Total GPUs:   {resources.get('GPU', 0):.1f}")
        print(f"Available:    {available.get('GPU', 0):.1f}")
        print(f"Memory:       {resources.get('memory', 0) / (1024**3):.1f} GB")
        print(f"Object Store: {resources.get('object_store_memory', 0) / (1024**3):.1f} GB")
        print("=" * 70)

        ray.shutdown()
    except Exception as e:
        logger.error("Failed to get cluster status: %s", e)
        logger.info("Is a Ray cluster running? Start one with --mode head or --mode single.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Start a Ray cluster for distributed training")
    parser.add_argument(
        "--mode", type=str, required=True,
        choices=["head", "worker", "single", "stop", "status"],
        help="Cluster operation mode",
    )
    parser.add_argument("--config", type=str, default="configs/ray_cluster.yaml")
    parser.add_argument("--head-address", type=str, help="Head node address (for worker mode)")

    args = parser.parse_args()

    if args.mode == "stop":
        stop_cluster()
        return 0

    if args.mode == "status":
        status()
        return 0

    if args.mode == "worker":
        if not args.head_address:
            logger.error("--head-address is required for worker mode")
            return 1
        start_worker(args.head_address)
        return 0

    # Load config for head/single modes
    config = load_config(args.config) if Path(args.config).exists() else {}

    if args.mode == "head":
        start_head(config)
    elif args.mode == "single":
        start_single(config)

    return 0


if __name__ == "__main__":
    sys.exit(main())