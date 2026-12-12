# =============================================================================
# Makefile — Convenience commands for the Riichi Mahjong AI Platform project
#
# Usage:
#   make help          # Show all available commands
#   make setup         # Run setup.sh
#   make test          # Run all tests
#   make train-bc      # Train Behavioral Cloning
#   make train-rl      # Train RL with PBT
#   make evaluate      # Run evaluation
#   make clean         # Clean artifacts
#
# NOTE: This Makefile uses TABS for recipe indentation (required by make).
# =============================================================================

# =============================================================================
# Variables
# =============================================================================
PYTHON ?= python
PIP ?= pip
PYTEST ?= pytest
SHELL := /bin/bash

# Paths
DATA_DIR ?= ./data
PROCESSED_DIR ?= $(DATA_DIR)/processed
RAW_DIR ?= $(DATA_DIR)/raw
CHECKPOINTS_DIR ?= ./checkpoints
OUTPUT_DIR ?= ./evaluation_results
PLOTS_DIR ?= ./plots
LOGS_DIR ?= ./logs

# Training defaults
BC_EPOCHS ?= 15
BC_BATCH_SIZE ?= 512
BC_LR ?= 0.0001
RL_NUM_SAMPLES ?= 8
RL_MAX_ITERATIONS ?= 100
EVAL_NUM_GAMES ?= 100

# =============================================================================
# Default target
# =============================================================================
.PHONY: all
all: help

# =============================================================================
# Help
# =============================================================================
.PHONY: help
help:
	@echo ""
	@echo "🀄 Riichi Mahjong AI Project — Available Commands"
	@echo "=========================================="
	@echo ""
	@echo "Setup:"
	@echo "  make setup              Run setup.sh (CPU mode)"
	@echo "  make setup-cuda121      Run setup.sh (CUDA 12.1)"
	@echo "  make setup-cuda118      Run setup.sh (CUDA 11.8)"
	@echo "  make build-cython       Build Cython shanten extension"
	@echo ""
	@echo "Data:"
	@echo "  make parse-data         Parse MJAI logs to NumPy arrays"
	@echo "  make merge-chunks       Merge chunked outputs"
	@echo "  make clean-data         Clean processed data"
	@echo ""
	@echo "Training:"
	@echo "  make train-bc           Train Behavioral Cloning"
	@echo "  make train-rl           Train RL with PBT"
	@echo "  make train-rl-mock      Train RL with mock engine (smoke test)"
	@echo ""
	@echo "Evaluation:"
	@echo "  make evaluate           Run evaluation"
	@echo "  make evaluate-mock      Run evaluation with mock engine"
	@echo ""
	@echo "Testing:"
	@echo "  make test               Run all tests"
	@echo "  make test-fast          Run fast tests only"
	@echo "  make test-coverage      Run tests with coverage"
	@echo ""
	@echo "Code quality:"
	@echo "  make lint               Run linters (ruff)"
	@echo "  make format             Auto-format code (black, ruff)"
	@echo "  make typecheck          Run type checker (mypy)"
	@echo ""
	@echo "Visualization:"
	@echo "  make plot-training      Plot training curves"
	@echo "  make analyze-sweep      Analyze sweep results"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean              Clean all artifacts"
	@echo "  make clean-checkpoints  Clean checkpoints only"
	@echo "  make clean-logs         Clean logs only"
	@echo ""

# =============================================================================
# Setup
# =============================================================================
.PHONY: setup setup-cuda121 setup-cuda118 build-cython

setup:
	@echo "🔧 Running setup (CPU mode)..."
	@chmod +x setup.sh
	@./setup.sh cpu

setup-cuda121:
	@echo "🔧 Running setup (CUDA 12.1)..."
	@chmod +x setup.sh
	@./setup.sh cuda121

setup-cuda118:
	@echo "🔧 Running setup (CUDA 11.8)..."
	@chmod +x setup.sh
	@./setup.sh cuda118

build-cython:
	@echo "🔨 Building Cython extension..."
	$(PYTHON) setup_cython.py build_ext --inplace

# =============================================================================
# Data
# =============================================================================
.PHONY: parse-data merge-chunks clean-data

parse-data:
	@echo "📊 Parsing MJAI logs..."
	@mkdir -p $(PROCESSED_DIR)
	$(PYTHON) src/data_pipeline/mjai_parser.py \
		--input $(RAW_DIR) \
		--output $(PROCESSED_DIR) \
		--min-rank 7dan

merge-chunks:
	@echo "📦 Merging chunks..."
	$(PYTHON) src/data_pipeline/merge_chunks.py \
		--input $(PROCESSED_DIR) \
		--cleanup

clean-data:
	@echo "🧹 Cleaning processed data..."
	rm -rf $(PROCESSED_DIR)/*

# =============================================================================
# Training
# =============================================================================
.PHONY: train-bc train-rl train-rl-mock

train-bc:
	@echo "🧠 Training Behavioral Cloning..."
	@mkdir -p $(CHECKPOINTS_DIR)
	$(PYTHON) src/training/train_bc.py \
		--data_dir $(PROCESSED_DIR) \
		--output_dir $(CHECKPOINTS_DIR) \
		--epochs $(BC_EPOCHS) \
		--batch_size $(BC_BATCH_SIZE) \
		--lr $(BC_LR)

train-rl:
	@echo "🚀 Training RL with PBT..."
	@mkdir -p $(CHECKPOINTS_DIR)/rllib_pbt
	$(PYTHON) src/training/train_rl.py \
		--config_file configs/pbt_config.yaml \
		--output_dir $(CHECKPOINTS_DIR)/rllib_pbt \
		--pretrained_weights $(CHECKPOINTS_DIR)/bc_pretrained.pth \
		--num_samples $(RL_NUM_SAMPLES) \
		--max_iterations $(RL_MAX_ITERATIONS)

train-rl-mock:
	@echo "🚀 Training RL with mock engine (smoke test)..."
	@mkdir -p $(CHECKPOINTS_DIR)/rllib_pbt
	$(PYTHON) src/training/train_rl.py \
		--config_file configs/pbt_config.yaml \
		--output_dir $(CHECKPOINTS_DIR)/rllib_pbt \
		--engine mock \
		--allow_mock \
		--num_samples 2 \
		--max_iterations 5 \
		--no_wandb

# =============================================================================
# Evaluation
# =============================================================================
.PHONY: evaluate evaluate-mock

evaluate:
	@echo "📈 Running evaluation..."
	@mkdir -p $(OUTPUT_DIR)
	$(PYTHON) evaluation/evaluate.py \
		--checkpoint_path $(CHECKPOINTS_DIR)/rllib_pbt/best \
		--num_games $(EVAL_NUM_GAMES) \
		--output_dir $(OUTPUT_DIR)

evaluate-mock:
	@echo "📈 Running evaluation with mock engine..."
	@mkdir -p $(OUTPUT_DIR)
	$(PYTHON) evaluation/evaluate.py \
		--checkpoint_path $(CHECKPOINTS_DIR)/rllib_pbt/best \
		--engine mock \
		--allow_mock \
		--num_games 20 \
		--output_dir $(OUTPUT_DIR) \
		--no_wandb

# =============================================================================
# Testing
# =============================================================================
.PHONY: test test-fast test-coverage

test:
	@echo "🧪 Running all tests..."
	$(PYTEST) tests/ -v

test-fast:
	@echo "🧪 Running fast tests..."
	$(PYTEST) tests/ -v -m "not slow and not integration"

test-coverage:
	@echo "🧪 Running tests with coverage..."
	$(PYTEST) tests/ --cov=src --cov-report=html --cov-report=term-missing
	@echo "📊 Coverage report: htmlcov/index.html"

# =============================================================================
# Code quality
# =============================================================================
.PHONY: lint format typecheck

lint:
	@echo "🔍 Running linters..."
	ruff check src/ tests/ evaluation/ scripts/
	black --check src/ tests/ evaluation/ scripts/

format:
	@echo "🎨 Formatting code..."
	ruff check --fix src/ tests/ evaluation/ scripts/
	black src/ tests/ evaluation/ scripts/

typecheck:
	@echo "🔍 Running type checker..."
	mypy src/ --ignore-missing-imports

# =============================================================================
# Visualization
# =============================================================================
.PHONY: plot-training analyze-sweep

plot-training:
	@echo "📊 Plotting training curves..."
	@mkdir -p $(PLOTS_DIR)
	$(PYTHON) scripts/plot_training.py \
		--input $(LOGS_DIR)/training.json \
		--output $(PLOTS_DIR)/training_curves.png

analyze-sweep:
	@echo "📊 Analyzing sweep results..."
	@mkdir -p $(PLOTS_DIR)
	$(PYTHON) scripts/analyze_sweep.py \
		--results $(CHECKPOINTS_DIR)/sweep/sweep_results.json \
		--full-analysis \
		--output_dir $(PLOTS_DIR)

# =============================================================================
# Maintenance
# =============================================================================
.PHONY: clean clean-checkpoints clean-logs clean-all

clean:
	@echo "🧹 Cleaning artifacts..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ .pytest_cache/ .mypy_cache/ .ruff_cache/
	rm -rf htmlcov/ .coverage
	@echo "✅ Cleaned"

clean-checkpoints:
	@echo "🧹 Cleaning checkpoints..."
	rm -rf $(CHECKPOINTS_DIR)/*
	@echo "✅ Cleaned checkpoints"

clean-logs:
	@echo "🧹 Cleaning logs..."
	rm -rf $(LOGS_DIR)/*
	rm -rf wandb/
	@echo "✅ Cleaned logs"

clean-all: clean clean-checkpoints clean-logs clean-data
	@echo "🧹 Cleaning everything..."
	rm -rf $(OUTPUT_DIR)/*
	rm -rf $(PLOTS_DIR)/*
	@echo "✅ All artifacts cleaned"

# =============================================================================
# Development workflow
# =============================================================================
.PHONY: dev-check dev-full

dev-check:
	@echo "🔍 Running development checks..."
	$(MAKE) lint
	$(MAKE) test-fast
	$(MAKE) typecheck
	@echo "✅ All checks passed"

dev-full:
	@echo "🔍 Running full development checks..."
	$(MAKE) lint
	$(MAKE) test
	$(MAKE) test-coverage
	$(MAKE) typecheck
	@echo "✅ All checks passed"

# =============================================================================
# Notes
# =============================================================================
#
# Customization:
#   - Override variables on command line: make train-bc BC_EPOCHS=30
#   - Or export them: export BC_EPOCHS=30 && make train-bc
#
# Common workflows:
#   1. First-time setup:
#      make setup
#      make build-cython
#      make parse-data
#      make merge-chunks
#      make train-bc
#      make train-rl
#      make evaluate
#
#   2. Quick smoke test:
#      make train-rl-mock
#      make evaluate-mock
#
#   3. Development iteration:
#      make format
#      make dev-check
#      make test
#
#   4. Clean slate:
#      make clean-all
#      make setup
#
# =============================================================================