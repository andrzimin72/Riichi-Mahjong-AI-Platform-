#!/usr/bin/env bash
# =============================================================================
# run_demo.sh
#
# Launches a live demo of the Mahjong RL platform.
#
# Usage:
#   ./scripts/run_demo.sh [5|15|30|60] [options]
#
# Arguments:
#   5     5-minute elevator pitch (executives, investors)
#   15    15-minute technical overview (technical stakeholders)
#   30    30-minute deep dive (AI researchers, engineers)
#   60    60-minute full presentation (academic talks, conferences)
#
# Options:
#   --check         Just verify readiness, don't run demo
#   --dry-run       Show what would be done without executing
#   --no-interactive  Skip interactive audience elements
#   --cpu           Force CPU mode (no GPU)
#   --mock-llm      Force mock LLM backend (no API calls)
# =============================================================================

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
MAGENTA='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m'

# -----------------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------------
TRACK=""
CHECK_ONLY=false
DRY_RUN=false
INTERACTIVE=true
FORCE_CPU=false
MOCK_LLM=false

for arg in "$@"; do
    case $arg in
        5|15|30|60) TRACK="$arg" ;;
        --check)    CHECK_ONLY=true ;;
        --dry-run)  DRY_RUN=true ;;
        --no-interactive) INTERACTIVE=false ;;
        --cpu)      FORCE_CPU=true ;;
        --mock-llm) MOCK_LLM=true ;;
        -h|--help)
            head -25 "$0" | tail -20
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown argument: $arg${NC}"
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
echo ""
echo -e "${CYAN}======================================================================${NC}"
echo -e "${CYAN}🎬 Mahjong RL Platform — Live Demo${NC}"
echo -e "${CYAN}======================================================================${NC}"
echo ""

# -----------------------------------------------------------------------------
# Check-only mode
# -----------------------------------------------------------------------------
if [ "$CHECK_ONLY" = "true" ]; then
    echo -e "${BLUE}Running verification...${NC}"
    ./scripts/verify_demo.sh
    exit $?
fi

# -----------------------------------------------------------------------------
# Validate track selection
# -----------------------------------------------------------------------------
if [ -z "$TRACK" ]; then
    echo -e "${YELLOW}No track specified. Available tracks:${NC}"
    echo ""
    echo "  ${GREEN}5${NC}   — 5-minute elevator pitch (executives, investors)"
    echo "  ${GREEN}15${NC}  — 15-minute technical overview (technical stakeholders)"
    echo "  ${GREEN}30${NC}  — 30-minute deep dive (AI researchers, engineers)"
    echo "  ${GREEN}60${NC}  — 60-minute full presentation (academic, conferences)"
    echo ""
    echo "Usage: $0 [5|15|30|60]"
    exit 1
fi

# -----------------------------------------------------------------------------
# Pre-flight verification
# -----------------------------------------------------------------------------
echo -e "${BLUE}[Pre-flight]${NC} Verifying demo readiness..."

if ! ./scripts/verify_demo.sh > /dev/null 2>&1; then
    echo -e "${RED}❌ Demo not ready. Run: ./scripts/prepare_demo.sh${NC}"
    exit 1
fi

echo -e "${GREEN}✓${NC} All checks passed"
echo ""

# -----------------------------------------------------------------------------
# Dry-run mode
# -----------------------------------------------------------------------------
if [ "$DRY_RUN" = "true" ]; then
    echo -e "${YELLOW}[DRY RUN]${NC} The following would be executed for Track $TRACK:"
    echo ""
    case $TRACK in
        5)  echo "  • Show board.png"
            echo "  • Show policy.png"
            echo "  • Show belief.png"
            echo "  • Display llm_report.txt"
            echo "  • Call to action"
            ;;
        15) echo "  • Show C4 architecture diagram"
            echo "  • Run data pipeline demo"
            echo "  • Run BC training demo"
            echo "  • Show evaluation metrics"
            echo "  • Show LLM analysis"
            ;;
        30) echo "  • All of Track 15, plus:"
            echo "  • Interactive Jupyter exploration"
            echo "  • State representation deep dive"
            echo "  • Advanced techniques walkthrough"
            echo "  • Honest assessment + roadmap"
            ;;
        60) echo "  • Full 26-slide presentation"
            echo "  • Live demos at key slides"
            echo "  • Interactive Q&A throughout"
            ;;
    esac
    echo ""
    exit 0
fi

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------
pause() {
    if [ "$DRY_RUN" = "false" ]; then
        echo ""
        read -p "Press Enter to continue..." _
        echo ""
    fi
}

show_image() {
    local img="$1"
    local desc="$2"

    echo -e "${MAGENTA}▶${NC} $desc"
    echo -e "  ${CYAN}File:${NC} $img"

    if [ -f "$img" ]; then
        # Try to open image (platform-specific)
        if command -v open &> /dev/null; then
            open "$img" 2>/dev/null &
        elif command -v xdg-open &> /dev/null; then
            xdg-open "$img" 2>/dev/null &
        elif command -v display &> /dev/null; then
            display "$img" 2>/dev/null &
        else
            echo -e "  ${YELLOW}(Open $img manually in an image viewer)${NC}"
        fi
    else
        echo -e "  ${RED}File not found: $img${NC}"
    fi
}

section() {
    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
}

# -----------------------------------------------------------------------------
# Track 5: Elevator Pitch
# -----------------------------------------------------------------------------
run_track_5() {
    section "🎯 Track 5: Elevator Pitch (5 minutes)"

    echo -e "${GREEN}[0:00 - 0:30]${NC} Introduction"
    echo "  Say: 'I'm going to show you a complete AI platform for Riichi Mahjong —"
    echo "        one of the most complex imperfect-information games in existence.'"
    pause

    echo -e "${GREEN}[0:30 - 1:30]${NC} Board Visualization"
    show_image "demo_assets/board.png" "What the AI sees"
    echo "  Say: 'This 32-channel tensor is the most comprehensive documented'"
    echo "        state representation for Mahjong AI.'"
    pause

    echo -e "${GREEN}[1:30 - 2:30]${NC} Policy Visualization"
    show_image "demo_assets/policy.png" "What the AI is thinking"
    echo "  Say: 'Each tile is color-coded by discard probability. The AI is'"
    echo "        considering declaring riichi — a powerful strategic move.'"
    pause

    echo -e "${GREEN}[2:30 - 3:30]${NC} Belief Visualization"
    show_image "demo_assets/belief.png" "The AI's defensive reasoning"
    echo "  Say: 'Green = 100% safe, blue = pattern-safe, red = dangerous.'"
    echo "        This is expert-level defensive reasoning encoded explicitly.'"
    pause

    echo -e "${GREEN}[3:30 - 4:30]${NC} LLM Analysis"
    echo -e "  ${MAGENTA}▶${NC} LLM-generated strategic report:"
    echo ""
    cat demo_assets/llm_report.txt | head -20
    echo ""
    echo "  Say: 'This isn't just a black-box AI — it's an AI that can explain itself.'"
    pause

    echo -e "${GREEN}[4:30 - 5:00]${NC} Call to Action"
    echo "  Say: 'This is a complete platform. We're finalizing the engine integration'"
    echo "        to validate on real Mahjong data. Let's discuss collaboration.'"
    echo ""
    section "✅ Track 5 Complete"
}

# -----------------------------------------------------------------------------
# Track 15: Technical Overview
# -----------------------------------------------------------------------------
run_track_15() {
    section "🎯 Track 15: Technical Overview (15 minutes)"

    echo -e "${GREEN}[0:00 - 2:00]${NC} Architecture Overview"
    if ls docs/architecture/**/*.png 1> /dev/null 2>&1; then
        show_image "$(ls docs/architecture/level1_context/*.png | head -1)" \
                   "C4 Level 1 System Context"
    else
        echo "  (Show architecture diagram from presentation slides)"
    fi
    pause

    echo -e "${GREEN}[2:00 - 5:00]${NC} Data Pipeline Demo"
    echo -e "  ${MAGENTA}▶${NC} Showing sample MJAI log:"
    head -3 demo_data/raw/sample_game.jsonl | python3 -m json.tool 2>/dev/null || \
        head -3 demo_data/raw/sample_game.jsonl
    echo ""
    echo "  Say: 'Each line is a game event. Our parser processes these through a state machine.'"
    pause

    echo -e "${GREEN}[5:00 - 8:00]${NC} Training Pipeline Demo"
    echo -e "  ${MAGENTA}▶${NC} Showing PBT configuration:"
    head -15 configs/pbt_config.yaml
    echo ""
    echo "  Say: 'We support CNN and Transformer architectures, both sharing the same interface.'"
    pause

    echo -e "${GREEN}[8:00 - 11:00]${NC} Evaluation Metrics"
    echo -e "  ${MAGENTA}▶${NC} Evaluation results:"
    python3 -c "
import json
with open('demo_assets/eval_results.json') as f:
    data = json.load(f)
print(f\"  Games played:     {data['summary']['placement']['games_played']}\")
print(f\"  Average rank:     {data['summary']['placement']['avg_rank']:.2f}\")
print(f\"  Win rate:         {data['summary']['offensive']['win_rate']:.1%}\")
print(f\"  Deal-in rate:     {data['summary']['defensive']['deal_in_rate']:.1%}\")
print(f\"  Win/DI ratio:     {data['summary']['defensive']['win_deal_in_ratio']:.2f}\")
print(f\"  Tenhou PT:        {data['summary']['placement']['avg_tenhou_pt']:.2f}\")
print(f\"  Estimated rank:   {data['estimated_rank']['rank']}\")
"
    pause

    echo -e "${GREEN}[11:00 - 14:00]${NC} LLM Integration"
    echo -e "  ${MAGENTA}▶${NC} LLM Strategic Director (3 modes):"
    echo "    Mode 1: Post-game analysis"
    echo "    Mode 2: Real-time advice"
    echo "    Mode 3: Decision explanation"
    echo ""
    echo "  Sample report (first 15 lines):"
    head -15 demo_assets/llm_report.txt
    pause

    echo -e "${GREEN}[14:00 - 15:00]${NC} Q&A"
    echo "  Open floor for questions."
    echo ""
    section "✅ Track 15 Complete"
}

# -----------------------------------------------------------------------------
# Track 30: Deep Dive
# -----------------------------------------------------------------------------
run_track_30() {
    section "🎯 Track 30: Deep Dive (30 minutes)"

    # Start with Track 15 content
    run_track_15

    echo -e "${GREEN}[15:00 - 20:00]${NC} State Representation Deep Dive"
    python3 -c "
import numpy as np
tensor = np.zeros((34, 4, 32))
print(f'  Shape: {tensor.shape}')
print(f'  Total elements: {tensor.size:,}')
print(f'  Memory: {tensor.nbytes:,} bytes')
print()
print('  Channel groups:')
print('    0-3:   Hand tiles')
print('    4-7:   Visible discards')
print('    8-11:  Exposed melds')
print('    12:    Dora indicators')
print('    13:    Riichi status')
print('    14-17: Response context')
print('    18-22: Game context')
print('    23-25: Red five tracking')
print('    26-31: Belief features ← NOVEL')
"
    pause

    echo -e "${GREEN}[20:00 - 25:00]${NC} Advanced Training Techniques"
    echo "  • Curriculum Learning: 5 progressive stages"
    echo "  • League Training: AlphaStar-style population"
    echo "  • Opponent Modeling: 16 behavioral features per opponent"
    echo "  • Belief Tracking: Genbutsu, suji, kabe, riichi danger"
    echo ""
    echo -e "  ${MAGENTA}▶${NC} Curriculum configuration:"
    grep -A 5 "criteria:" configs/curriculum.yaml 2>/dev/null | head -10 || \
        echo "  (See configs/curriculum.yaml)"
    pause

    echo -e "${GREEN}[25:00 - 30:00]${NC} Honest Assessment + Roadmap"
    echo -e "  ${YELLOW}⚠️  Critical honesty moment:${NC}"
    echo "  Say: 'The architecture is complete, but the mjx bridge has TODOs.'"
    echo "        'All current results are plumbing verification, not real Mahjong skill.'"
    echo "        'This is the critical path. Once it's working, everything transforms.'"
    echo ""
    echo "  Roadmap:"
    echo "    Q1 2027: Complete mjx bridge, validate on real data"
    echo "    Q2 2027: Architecture comparison (CNN vs Transformer)"
    echo "    Q3 2027: Production training, comparison to Mortal"
    echo "    Q4 2027: Commercialization"
    echo ""
    section "✅ Track 30 Complete"
}

# -----------------------------------------------------------------------------
# Track 60: Full Presentation
# -----------------------------------------------------------------------------
run_track_60() {
    section "🎯 Track 60: Full Presentation (60 minutes)"
    echo ""
    echo -e "${YELLOW}For the 60-minute track, use the full 26-slide presentation deck:${NC}"
    echo "  docs/presentation.md"
    echo ""
    echo "This script launches the interactive Jupyter explorer for live demos:"
    echo ""

    if [ "$DRY_RUN" = "false" ]; then
        read -p "Launch Jupyter explorer now? [y/N] " -n 1 -r
        echo ""
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            if command -v jupyter &> /dev/null; then
                echo -e "${GREEN}Launching Jupyter...${NC}"
                jupyter notebook notebooks/explorer.ipynb
            else
                echo -e "${YELLOW}Jupyter not installed. Install with: pip install jupyter${NC}"
            fi
        fi
    else
        echo "  jupyter notebook notebooks/explorer.ipynb"
    fi

    echo ""
    section "✅ Track 60 Complete"
}

# -----------------------------------------------------------------------------
# Execute selected track
# -----------------------------------------------------------------------------
case $TRACK in
    5)  run_track_5 ;;
    15) run_track_15 ;;
    30) run_track_30 ;;
    60) run_track_60 ;;
esac

# -----------------------------------------------------------------------------
# Post-demo summary
# -----------------------------------------------------------------------------
echo ""
echo -e "${CYAN}======================================================================${NC}"
echo -e "${GREEN}🎉 Demo Complete!${NC}"
echo -e "${CYAN}======================================================================${NC}"
echo ""
echo "Follow-up actions:"
echo "  1. Collect contact info from interested parties"
echo "  2. Send follow-up email within 24 hours"
echo "  3. Share documentation: docs/whitepaper.md, docs/user_guide.md"
echo "  4. Note what worked well and what to improve for next time"
echo ""
echo "Resources to share:"
echo "  • Technical Whitepaper:  docs/whitepaper.md"
echo "  • Operations Runbook:    docs/runbook.md"
echo "  • User Guide:            docs/user_guide.md"
echo "  • Architecture Diagrams: docs/architecture/"
echo "  • Presentation Deck:     docs/presentation.md"
echo ""
echo -e "${CYAN}======================================================================${NC}"