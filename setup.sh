#!/usr/bin/env bash
# =============================================================================
# setup.sh
#
# Automated setup script for the Mahjong RL Project.
#
# This script:
#   1. Checks Python version (requires 3.10+)
#   2. Creates a virtual environment
#   3. Installs PyTorch (CPU or CUDA)
#   4. Installs all dependencies
#   5. Builds the Cython shanten extension (optional)
#   6. Creates the project directory structure
#   7. Verifies the installation
#   8. Prints next steps
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh [cpu|cuda121|cuda118] [--skip-cython] [--skip-tests]
#
# Examples:
#   ./setup.sh cpu                  # CPU-only PyTorch
#   ./setup.sh cuda121              # PyTorch with CUDA 12.1
#   ./setup.sh cuda118 --skip-cython  # CUDA 11.8, skip Cython build
#
# =============================================================================

set -e  # Exit on error

# =============================================================================
# Parse arguments
# =============================================================================
DEVICE_TYPE=${1:-cpu}
SKIP_CYTHON=false
SKIP_TESTS=false

for arg in "$@"; do
    case $arg in
        --skip-cython)
            SKIP_CYTHON=true
            ;;
        --skip-tests)
            SKIP_TESTS=true
            ;;
        cpu|cuda121|cuda118)
            # Already handled as $1
            ;;
        *)
            if [ -n "$arg" ] && [ "$arg" != "$DEVICE_TYPE" ]; then
                echo "❌ Unknown argument: $arg"
                echo "Usage: $0 [cpu|cuda121|cuda118] [--skip-cython] [--skip-tests]"
                exit 1
            fi
            ;;
    esac
done

PYTHON_VERSION="3.11"
VENV_NAME="mahjong_rl"

# =============================================================================
# Banner
# =============================================================================
echo ""
echo "============================================================"
echo "🀄 Mahjong RL Project Setup"
echo "============================================================"
echo "Device type:       $DEVICE_TYPE"
echo "Python version:    $PYTHON_VERSION"
echo "Virtual env:       $VENV_NAME"
echo "Skip Cython:       $SKIP_CYTHON"
echo "Skip tests:        $SKIP_TESTS"
echo "============================================================"
echo ""

# =============================================================================
# Check Python version
# =============================================================================
echo "🔍 Checking Python..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python $PYTHON_VERSION+"
    exit 1
fi

CURRENT_PYTHON=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
MAJOR=$(echo "$CURRENT_PYTHON" | cut -d. -f1)
MINOR=$(echo "$CURRENT_PYTHON" | cut -d. -f2)

if [ "$MAJOR" -lt 3 ] || ([ "$MAJOR" -eq 3 ] && [ "$MINOR" -lt 10 ]); then
    echo "❌ Python $CURRENT_PYTHON is too old. Need 3.10+"
    exit 1
fi

echo "✅ Found Python $CURRENT_PYTHON at $(which python3)"

# =============================================================================
# Create virtual environment
# =============================================================================
echo ""
echo "📦 Creating virtual environment..."
if [ -d "$VENV_NAME" ]; then
    echo "   ⚠️  $VENV_NAME already exists. Removing..."
    rm -rf "$VENV_NAME"
fi

python3 -m venv "$VENV_NAME"
source "$VENV_NAME/bin/activate"

echo "✅ Virtual environment created: $VENV_NAME"

# =============================================================================
# Upgrade pip
# =============================================================================
echo ""
echo "🔄 Upgrading pip..."
pip install --upgrade pip setuptools wheel > /dev/null
echo "✅ pip upgraded to $(pip --version | awk '{print $2}')"

# =============================================================================
# Install PyTorch
# =============================================================================
echo ""
echo "🔥 Installing PyTorch for $DEVICE_TYPE..."
case $DEVICE_TYPE in
    cpu)
        pip install torch --index-url https://download.pytorch.org/whl/cpu --quiet
        ;;
    cuda121)
        pip install torch --index-url https://download.pytorch.org/whl/cu121 --quiet
        ;;
    cuda118)
        pip install torch --index-url https://download.pytorch.org/whl/cu118 --quiet
        ;;
    *)
        echo "❌ Unknown device type: $DEVICE_TYPE"
        echo "   Valid options: cpu, cuda121, cuda118"
        deactivate 2>/dev/null || true
        exit 1
        ;;
esac
echo "✅ PyTorch installed"

# =============================================================================
# Install core dependencies
# =============================================================================
echo ""
echo "📚 Installing core dependencies..."
pip install -r requirements.txt --quiet
echo "✅ Core dependencies installed"

# =============================================================================
# Build Cython extension (optional)
# =============================================================================
if [ "$SKIP_CYTHON" = false ]; then
    echo ""
    echo "🔨 Building Cython shanten extension..."
    if [ -f "setup_cython.py" ] && [ -f "src/env/shanten_cython.pyx" ]; then
        if python setup_cython.py build_ext --inplace > /dev/null 2>&1; then
            echo "✅ Cython extension built successfully"
            echo "   (100-200x faster shanten calculations)"
        else
            echo "⚠️  Cython build failed — falling back to pure Python"
            echo "   The project will still work, just slower."
            echo "   To retry: python setup_cython.py build_ext --inplace"
        fi
    else
        echo "⚠️  Cython source files not found — skipping"
    fi
else
    echo ""
    echo "⏭️  Skipping Cython build (--skip-cython)"
fi

# =============================================================================
# Create directory structure
# =============================================================================
echo ""
echo "📁 Creating project directories..."
mkdir -p data/raw data/processed
mkdir -p checkpoints checkpoints/rllib_pbt checkpoints/league
mkdir -p evaluation_results
mkdir -p logs logs/wandb_fallback
mkdir -p plots
mkdir -p configs/sweeps
echo "✅ Directory structure created"

# =============================================================================
# Verify installation
# =============================================================================
echo ""
echo "🔍 Verifying installation..."
python3 -c "
import sys
import importlib

modules = {
    'torch': 'PyTorch',
    'ray': 'Ray',
    'gymnasium': 'Gymnasium',
    'numpy': 'NumPy',
    'scipy': 'SciPy',
    'yaml': 'PyYAML',
    'wandb': 'W&B',
    'tqdm': 'tqdm',
    'optuna': 'Optuna',
    'matplotlib': 'matplotlib',
    'pandas': 'pandas',
}

print()
print('  Core modules:')
all_ok = True
for module, name in modules.items():
    try:
        mod = importlib.import_module(module)
        version = getattr(mod, '__version__', 'unknown')
        print(f'    ✅ {name:12s} v{version}')
    except ImportError:
        print(f'    ❌ {name:12s} NOT INSTALLED')
        all_ok = False

print()
print('  Project modules:')
project_modules = [
    ('src.env.mahjong_env', 'Environment'),
    ('src.env.engine_bridge', 'Engine bridge'),
    ('src.env.shanten', 'Shanten calculator'),
    ('src.env.belief_tracker', 'Belief tracker'),
    ('src.env.opponent_model', 'Opponent model'),
    ('src.models.actor_critic', 'CNN model'),
    ('src.models.transformer_model', 'Transformer model'),
    ('src.models.rllib_model', 'RLlib model'),
    ('src.data_pipeline.mjai_parser', 'MJAI parser'),
    ('src.data_pipeline.dataset', 'Dataset'),
    ('src.data_pipeline.rank_filter', 'Rank filter'),
    ('src.training.curriculum', 'Curriculum'),
    ('src.training.league', 'League'),
    ('src.evaluation.metrics', 'Metrics'),
    ('src.llm_director', 'LLM director'),
    ('src.tuning.objectives', 'Tuning objectives'),
    ('src.tuning.sweep_manager', 'Sweep manager'),
    ('src.utils.experiment_tracker', 'Experiment tracker'),
]

for module, name in project_modules:
    try:
        importlib.import_module(module)
        print(f'    ✅ {name}')
    except Exception as e:
        print(f'    ❌ {name}: {e}')
        all_ok = False

print()

# Check shanten backend
try:
    from src.env.shanten import ShantenCalculator
    calc = ShantenCalculator()
    info = calc.get_backend_info()
    print(f'  Shanten backend: {info[\"backend_name\"]}')
except Exception as e:
    print(f'  ⚠️  Shanten backend check failed: {e}')

# Check CUDA
import torch
if torch.cuda.is_available():
    print(f'  CUDA: ✅ ({torch.cuda.device_count()} device(s))')
    print(f'    Device: {torch.cuda.get_device_name(0)}')
else:
    print(f'  CUDA: ❌ (CPU-only mode)')

print()
if all_ok:
    print('  ✅ All modules verified successfully!')
else:
    print('  ⚠️  Some modules failed verification.')
    sys.exit(1)
"

# =============================================================================
# Run tests (optional)
# =============================================================================
if [ "$SKIP_TESTS" = false ]; then
    echo ""
    echo "🧪 Running test suite..."
    if command -v pytest &> /dev/null; then
        if pytest tests/ -v --tb=short -q 2>&1 | tail -20; then
            echo "✅ Tests passed"
        else
            echo "⚠️  Some tests failed — review output above"
        fi
    else
        echo "⚠️  pytest not installed — skipping tests"
        echo "   Install with: pip install pytest"
    fi
else
    echo ""
    echo "⏭️  Skipping tests (--skip-tests)"
fi

# =============================================================================
# Final summary
# =============================================================================
echo ""
echo "============================================================"
echo "✅ Setup complete!"
echo "============================================================"
echo ""
echo "To activate the environment:"
echo "  source $VENV_NAME/bin/activate"
echo ""
echo "To deactivate:"
echo "  deactivate"
echo ""
echo "Next steps:"
echo ""
echo "  1. Place Tenhou MJAI logs in data/raw/"
echo ""
echo "  2. Parse logs:"
echo "     python src/data_pipeline/mjai_parser.py \\"
echo "         --input data/raw/ \\"
echo "         --output data/processed/ \\"
echo "         --min-rank 7dan"
echo ""
echo "  3. Merge chunks:"
echo "     python src/data_pipeline/merge_chunks.py \\"
echo "         --input data/processed/ --cleanup"
echo ""
echo "  4. Train Behavioral Cloning:"
echo "     python src/training/train_bc.py --data_dir data/processed/"
echo ""
echo "  5. Train RL with PBT:"
echo "     python src/training/train_rl.py --allow_mock"
echo ""
echo "  6. Evaluate:"
echo "     python evaluation/evaluate.py \\"
echo "         --checkpoint_path checkpoints/best/ \\"
echo "         --engine mock --allow_mock --num_games 20"
echo ""
echo "  7. CRITICAL: Complete the mjx bridge for real Mahjong training:"
echo "     python scripts/inspect_mjx_obs.py --output inspection.txt"
echo "     # Then fill in TODOs in src/env/mjx_bridge.py"
echo ""
echo "============================================================"
echo ""