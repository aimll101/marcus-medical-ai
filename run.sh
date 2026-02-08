#!/bin/bash

# Marcus MDT Medical AI - Run Script
# Usage: ./run.sh [options]
#   --samples N     Number of samples to evaluate (default: 5)
#   --dataset NAME  Dataset to use: medqa, ddxplus, symcat, medbullets (default: medqa)
#   --verbose       Show detailed output

echo "=========================================="
echo "Marcus MDT Medical AI Evaluation"
echo "=========================================="

cd "$(dirname "$0")"

# Check .env
if [ ! -f ".env" ]; then
    echo "ERROR: .env file not found!"
    echo "Create .env with:"
    echo "  QWEN_API_KEY=your_key"
    echo "  MODEL_NAME=Qwen3-32B"
    echo "  BASE_URL=https://qwen3.yoo.la/v1"
    exit 1
fi

# Load environment
set -a
source .env
set +a

# Create directories
mkdir -p logs results

echo ""
echo "Model: $MODEL_NAME"
echo "API: $BASE_URL"
echo ""

# Run evaluation
PYTHONUNBUFFERED=1 python3 run_evaluation.py "$@"

echo ""
echo "=========================================="
echo "Done! Results in: results/"
echo "=========================================="
