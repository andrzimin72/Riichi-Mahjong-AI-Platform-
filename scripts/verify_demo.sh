#!/usr/bin/env bash
# =============================================================================
# verify_demo.sh
#
# Verifies that all demo artifacts exist and the environment is ready.
# Run this 30 minutes before your presentation.
#
# Usage:
#   ./scripts/verify_demo.sh [--strict]
#
# Options:
#   --strict   Fail if any optional artifact is missing
#   (default)  Warn on missing optional artifacts, fail on critical ones
# =============================================================================

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

STRICT=false
[ "$1" = "--strict" ] && STRICT=true

CRITICAL_MISSING=0
OPTIONAL_MISSING=0

check_file() {
    local file="$1"
    local critical="${2:-false}"

    if [ -f "$file" ]; then
        size=$(du -h "$file" | cut -f1)
        echo -e "  ${GREEN}✓${NC} $file ($size)"
    else
        if [ "$critical" = "true" ] || [ "$STRICT" = "true" ]; then
            echo -e "  ${RED}✗${NC} $file (MISSING - CRITICAL)"
            CRITICAL_MISSING=$((CRITICAL_MISSING + 1))
        else
            echo -e "  ${YELLOW}!${NC} $file (missing - optional)"
            OPTIONAL_MISSING=$((OPTIONAL_MISSING + 1))
        fi
    fi
}

check_command() {
    local cmd="$1"
    if command -v "$cmd" &> /dev/null; then
        echo -e "  ${GREEN}✓${NC} $cmd available"
    else
        echo -e "  ${YELLOW}!${NC} $cmd not found"
        OPTIONAL_MISSING=$((OPTIONAL_MISSING + 1))
    fi
}

echo ""
echo "======================================================================"
echo "🔍 Mahjong RL Demo Verification"
echo "======================================================================"
echo "Mode: $([ "$STRICT" = "true" ] && echo "strict" || echo "standard")"
echo ""

# -----------------------------------------------------------------------------
# 1. Environment checks
# -----------------------------------------------------------------------------
echo -e "${BLUE}[1/5]${NC} Environment..."

if [ -n "$VIRTUAL_ENV" ] || [ -d "mahjong_rl_venv" ]; then
    echo -e "  ${GREEN}✓${NC} Virtual environment active"
else
    echo -e "  ${RED}✗${NC} Virtual environment NOT active (CRITICAL)"
    CRITICAL_MISSING=$((CRITICAL_MISSING + 1))
fi

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo -e "  ${GREEN}✓${NC} Python $python_version"

# Check core imports
if python3 -c "import torch, ray, numpy, matplotlib" 2>/dev/null; then
    echo -e "  ${GREEN}✓${NC} Core dependencies (torch, ray, numpy, matplotlib)"
else
    echo -e "  ${RED}✗${NC} Core dependencies MISSING (CRITICAL)"
    CRITICAL_MISSING=$((CRITICAL_MISSING + 1))
fi

# Check optional dependencies
python3 -c "import wandb" 2>/dev/null && \
    echo -e "  ${GREEN}✓${NC} wandb available" || \
    echo -e "  ${YELLOW}!${NC} wandb not available (use --no_wandb)"

python3 -c "import vllm" 2>/dev/null && \
    echo -e "  ${GREEN}✓${NC} vllm available (local LLM)" || \
    echo -e "  ${YELLOW}!${NC} vllm not available (will use mock LLM)"

# -----------------------------------------------------------------------------
# 2. Demo artifacts
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}[2/5]${NC} Demo artifacts..."

check_file "demo_assets/board.png" true
check_file "demo_assets/policy.png" true
check_file "demo_assets/belief.png" true
check_file "demo_assets/llm_report.txt" true
check_file "demo_assets/eval_results.json" true
check_file "demo_data/raw/sample_game.jsonl" false
check_file "demo_checkpoints/bc_pretrained.pth" false

# -----------------------------------------------------------------------------
# 3. Backup screenshots
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}[3/5]${NC} Backup screenshots..."

check_file "demo_assets/screenshots/board.png" false
check_file "demo_assets/screenshots/policy.png" false
check_file "demo_assets/screenshots/belief.png" false

# -----------------------------------------------------------------------------
# 4. Documentation
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}[4/5]${NC} Documentation..."

check_file "docs/whitepaper.md" false
check_file "docs/runbook.md" false
check_file "docs/user_guide.md" false
check_file "docs/presentation.md" false
check_file "docs/demo_script.md" false

# Check architecture diagrams
if ls docs/architecture/**/*.puml 1> /dev/null 2>&1; then
    count=$(ls docs/architecture/**/*.puml 2>/dev/null | wc -l)
    echo -e "  ${GREEN}✓${NC} $count PlantUML architecture diagrams"
else
    echo -e "  ${YELLOW}!${NC} Architecture diagrams not found"
    OPTIONAL_MISSING=$((OPTIONAL_MISSING + 1))
fi

# -----------------------------------------------------------------------------
# 5. External tools
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}[5/5]${NC} External tools..."

check_command "plantuml"
check_command "jupyter"
check_command "ffmpeg"
check_command "nvidia-smi"

# GPU check
if command -v nvidia-smi &> /dev/null; then
    gpu_count=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [ "$gpu_count" -gt 0 ]; then
        echo -e "  ${GREEN}✓${NC} $gpu_count GPU(s) available"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | \
            while read -r line; do
                echo -e "      ${GREEN}→${NC} $line"
            done
    else
        echo -e "  ${YELLOW}!${NC} No GPUs detected (CPU mode only)"
    fi
fi

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo ""
echo "======================================================================"

if [ "$CRITICAL_MISSING" -gt 0 ]; then
    echo -e "${RED}❌ NOT READY: $CRITICAL_MISSING critical item(s) missing${NC}"
    echo ""
    echo "Run: ./scripts/prepare_demo.sh --full"
    echo "======================================================================"
    exit 1
elif [ "$OPTIONAL_MISSING" -gt 0 ]; then
    echo -e "${YELLOW}⚠️  READY WITH WARNINGS: $OPTIONAL_MISSING optional item(s) missing${NC}"
    echo ""
    echo "Demo will work, but some features may be limited."
    echo "Run: ./scripts/prepare_demo.sh --full  (to generate all artifacts)"
else
    echo -e "${GREEN}✅ FULLY READY: All checks passed${NC}"
    echo ""
    echo "You're ready to demo! Run:"
    echo "  ./scripts/run_demo.sh 5     # 5-minute elevator pitch"
    echo "  ./scripts/run_demo.sh 15    # 15-minute technical overview"
    echo "  ./scripts/run_demo.sh 30    # 30-minute deep dive"
    echo "  ./scripts/run_demo.sh 60    # 60-minute full presentation"
fi

echo "======================================================================"
echo ""

exit $CRITICAL_MISSING