#!/bin/bash
# =============================================================================
# slurm_submit.sh
#
# SLURM job script for distributed Mahjong RL training on HPC clusters.
#
# Usage:
#   sbatch scripts/slurm_submit.sh
#
# Customize the #SBATCH directives below for your cluster.
# =============================================================================

#SBATCH --job-name=mahjong-rl
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodes=2                    # Number of nodes
#SBATCH --ntasks-per-node=1          # One Ray process per node
#SBATCH --cpus-per-task=16           # CPUs per node
#SBATCH --gres=gpu:2                 # GPUs per node
#SBATCH --mem=64G                    # Memory per node
#SBATCH --time=24:00:00              # Max runtime
#SBATCH --partition=gpu              # Partition (adjust for your cluster)
#SBATCH --account=your_account       # Account (adjust for your cluster)

# =============================================================================
# Configuration
# =============================================================================

# Project paths
PROJECT_DIR="$HOME/mahjong_rl_project"
CONDA_ENV="mahjong_rl"  # Or use: source /path/to/venv/bin/activate

# Training config
TRAIN_SCRIPT="src/training/train_rl.py"
PBT_CONFIG="configs/pbt_config.yaml"
OUTPUT_DIR="checkpoints/distributed/slurm_$SLURM_JOB_ID"

# Ray config
RAY_PORT=6379
RAY_dashboard_PORT=8265

# =============================================================================
# Setup
# =============================================================================

set -e  # Exit on error

# Create log directory
mkdir -p logs

echo "=========================================="
echo "SLURM Job: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Started: $(date)"
echo "=========================================="

# Activate environment
if [ -n "$CONDA_ENV" ]; then
    echo "Activating conda env: $CONDA_ENV"
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
fi

cd "$PROJECT_DIR"

# =============================================================================
# Get node list
# =============================================================================

# Extract head node (first in the list)
HEAD_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
echo "Head node: $HEAD_NODE"

# Get head node IP
HEAD_IP=$(srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" hostname -I | awk '{print $1}')
echo "Head IP: $HEAD_IP"

# =============================================================================
# Start Ray head node
# =============================================================================

echo "Starting Ray head node on $HEAD_NODE..."
srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" \
    ray start --head \
    --port=$RAY_PORT \
    --dashboard-port=$RAY_DASHBOARD_PORT \
    --dashboard-host=0.0.0.0 \
    --num-cpus=$SLURM_CPUS_PER_TASK \
    --num-gpus=$SLURM_GPUS_PER_NODE \
    --block &

HEAD_PID=$!

# Wait for head node to be ready
echo "Waiting for Ray head node..."
for i in {1..30}; do
    if ray status &> /dev/null; then
        echo "✅ Ray head node ready"
        break
    fi
    sleep 2
done

# =============================================================================
# Start Ray worker nodes
# =============================================================================

WORKER_NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tail -n +2)
for NODE in $WORKER_NODES; do
    echo "Starting Ray worker on $NODE..."
    srun --nodes=1 --ntasks=1 -w "$NODE" \
        ray start --address="$HEAD_IP:$RAY_PORT" \
        --num-cpus=$SLURM_CPUS_PER_TASK \
        --num-gpus=$SLURM_GPUS_PER_NODE \
        --block &
done

# Wait for all workers to join
sleep 10
echo "Cluster status:"
ray status

# =============================================================================
# Run training
# =============================================================================

echo ""
echo "=========================================="
echo "Starting training..."
echo "=========================================="

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run the training script on the head node
srun --nodes=1 --ntasks=1 -w "$HEAD_NODE" \
    python "$TRAIN_SCRIPT" \
    --config_file "$PBT_CONFIG" \
    --output_dir "$OUTPUT_DIR" \
    --engine mjx \
    --num_samples 8 \
    --max_concurrent_trials 4 \
    --max_iterations 100 \
    --num_gpus 0.5 \
    --num_env_runners 4 \
    --ray_address "$HEAD_IP:$RAY_PORT" \
    2>&1 | tee "$OUTPUT_DIR/training.log"

TRAINING_EXIT=$?

# =============================================================================
# Cleanup
# =============================================================================

echo ""
echo "=========================================="
echo "Training finished with exit code: $TRAINING_EXIT"
echo "=========================================="

# Stop Ray cluster
echo "Stopping Ray cluster..."
ray stop --force

# Kill head node process
kill $HEAD_PID 2>/dev/null || true

echo ""
echo "Results saved to: $OUTPUT_DIR"
echo "Finished: $(date)"

exit $TRAINING_EXIT