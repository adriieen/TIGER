#!/bin/bash
#SBATCH --job-name=tiger-lowrank-array
#SBATCH --account=pause
#SBATCH --partition=gpu
#SBATCH --qos=gpu_8h
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-15
#SBATCH --output=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%A_%a.out
#SBATCH --error=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%A_%a.err

# Phase 2: Parallel Single-GPU Slurm Array Sweep on Idiap (16 jobs x 1 GPU)
# Usage: sbatch sbatch_phase2_array.sh
set -eo pipefail

cd /idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/low_rank_study
mkdir -p /idiap/home/adubois/project_ma1/TIGER/logs
PYTHON="/idiap/temp/adubois/miniconda3/envs/tiger/bin/python"

EXPS=(
    "small none"
    "mid none"
    "tiny none"
    "small sep_and_mask --rank 48"
    "small sep_and_mask --rank 32"
    "small sep_and_mask --rank 24"
    "small sep_and_mask --rank 16"
    "small sep_and_mask --rank 12"
    "small sep_and_mask --rank 8"
    "small sep_and_mask --rank 4"
    "tiny sep_and_mask --rank 16"
    "tiny sep_and_mask --rank 12"
    "tiny sep_and_mask --rank 8"
    "tiny sep_and_mask --rank 6"
    "tiny sep_and_mask --rank 4"
    "tiny sep_and_mask --rank 2"
)

IDX="${SLURM_ARRAY_TASK_ID:-0}"
read -r FAM SCOPE EXTRA <<< "${EXPS[$IDX]}"

echo "=========================================================="
echo "[Task ${IDX}] family=${FAM} | scope=${SCOPE} | ${EXTRA}"
echo "Host: $(hostname) | Start: $(date)"
echo "=========================================================="

$PYTHON train_low_rank_tiger.py \
    --model_family "${FAM}" \
    --scope "${SCOPE}" \
    ${EXTRA} \
    --epochs 100 \
    --batch_size 4 \
    --segment 3.0 \
    --num_workers 4
