#!/usr/bin/env bash
# =============================================================================
# run_all_tests.sh
# Master test runner for the Mahjong RL project
#
# Usage:
#   chmod +x tests/run_all_tests.sh
#   ./tests/run_all_tests.sh [options]
#
# Options:
#   --verbose    Show detailed output
#   --coverage   Generate coverage report
#   --fast       Skip slow integration tests
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_ROOT"

# Parse arguments
VERBOSE=""
COVERAGE=""
FAST=""

for arg in "$@"; do
    case $arg in
        --verbose)
            VERBOSE="-v"
            ;;
        --coverage)
            COVERAGE="--cov=src --cov-report=html --cov-report=term"
            ;;
        --fast)
            FAST="--ignore=tests/test_integration.py"
            ;;
        *)
            echo "Unknown option: $arg"
            exit 1
            ;;
    esac
done

echo "============================================================"
echo "🧪 Running Mahjong RL Test Suite"
echo "============================================================"
echo "Project root: $PROJECT_ROOT"
echo "Verbose: $([ -n "$VERBOSE" ] && echo "Yes" || echo "No")"
echo "Coverage: $([ -n "$COVERAGE" ] && echo "Yes" || echo "No")"
echo "Fast mode: $([ -n "$FAST" ] && echo "Yes" || echo "No")"
echo "============================================================"

# Run pytest
pytest tests/ $VERBOSE $COVERAGE $FAST

echo ""
echo "============================================================"
echo "✅ All tests passed!"
echo "============================================================"