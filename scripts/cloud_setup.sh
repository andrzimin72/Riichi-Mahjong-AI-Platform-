#!/bin/bash
# =============================================================================
# cloud_setup.sh
#
# Setup script for distributed training on cloud VMs (AWS/GCP/Azure).
#
# This script:
#   1. Installs dependencies
#   2. Sets up shared storage (NFS or cloud storage)
#   3. Configures Ray cluster
#   4. Provides instructions for launching training
#
# Usage:
#   ./scripts/cloud_setup.sh --role head   # On head node
#   ./scripts/cloud_setup.sh --role worker # On each worker node
# =============================================================================

set -e

ROLE=${1:-head}
RAY_PORT=6379
RAY_DASHBOARD_PORT=8265

echo "=========================================="
echo "Cloud Setup for Mahjong RL"
echo "Role: $ROLE"
echo "=========================================="

# =============================================================================
# Install dependencies
# =============================================================================

echo "Installing dependencies..."

# System packages (Ubuntu/Debian)
if command -v apt-get &> /dev/null; then
    sudo apt-get update
    sudo apt-get install -y \
        python3-pip \
        python3-venv \
        nfs-common \
        nfs-kernel-server \
        htop \
        tmux \
        git
fi

# Create virtual environment
VENV_DIR="$HOME/mahjong_rl_venv"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

# Install Python dependencies
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# =============================================================================
# Setup shared storage
# =============================================================================

echo "Setting up shared storage..."

# For multi-node, we need shared storage for checkpoints
# Options:
#   1. NFS (on-prem or cloud with filestore)
#   2. S3/GCS (cloud object storage)
#   3. Each node has local storage (not recommended for multi-node)

STORAGE_DIR="$HOME/shared_storage"
mkdir -p "$STORAGE_DIR"

if [ "$ROLE" = "head" ]; then
    echo "Head node: configuring NFS server..."

    # Export the storage directory
    echo "$STORAGE_DIR *(rw,sync,no_subtree_check)" | sudo tee -a /etc/exports
    sudo exportfs -a
    sudo systemctl restart nfs-kernel-server

    echo "✅ NFS server configured"
    echo "   Workers should mount: $(hostname -I | awk '{print $1}'):$STORAGE_DIR"
else
    echo "Worker node: mounting NFS..."
    read -p "Enter head node IP: " HEAD_IP
    sudo mount -t nfs "$HEAD_IP:$STORAGE_DIR" "$STORAGE_DIR"
    echo "✅ NFS mounted"
fi

# =============================================================================
# Setup Ray cluster
# =============================================================================

echo "Setting up Ray cluster..."

if [ "$ROLE" = "head" ]; then
    echo "Starting Ray head node..."
    ray start --head \
        --port=$RAY_PORT \
        --dashboard-port=$RAY_DASHBOARD_PORT \
        --dashboard-host=0.0.0.0 \
        --num-cpus=$(nproc) \
        --num-gpus=$(python -c "import torch; print(torch.cuda.device_count())")

    HEAD_IP=$(hostname -I | awk '{print $1}')
    echo ""
    echo "=========================================="
    echo "✅ Ray head node started"
    echo "=========================================="
    echo "Head IP: $HEAD_IP"
    echo "Dashboard: http://$HEAD_IP:$RAY_DASHBOARD_PORT"
    echo ""
    echo "To start workers, run on each worker node:"
    echo "  ray start --address=$HEAD_IP:$RAY_PORT"
    echo ""
    echo "To start training:"
    echo "  python src/training/train_rl.py --ray_address $HEAD_IP:$RAY_PORT"
    echo ""
    echo "To open dashboard remotely (SSH tunnel):"
    echo "  ssh -L $RAY_DASHBOARD_PORT:localhost:$RAY_DASHBOARD_PORT user@$HEAD_IP"

else
    echo "Starting Ray worker node..."
    read -p "Enter head node IP: " HEAD_IP
    ray start --address="$HEAD_IP:$RAY_PORT" \
        --num-cpus=$(nproc) \
        --num-gpus=$(python -c "import torch; print(torch.cuda.device_count())")

    echo "✅ Ray worker node joined cluster"
fi

echo ""
echo "=========================================="
echo "Setup complete!"
echo "=========================================="