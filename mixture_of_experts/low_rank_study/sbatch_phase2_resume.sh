#!/bin/bash
#SBATCH --job-name=tiger-lr-resume
#SBATCH --account=pause
#SBATCH --partition=gpu
#SBATCH --qos=gpu_8h
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-7
#SBATCH --output=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%A_%a.out
#SBATCH --error=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%A_%a.err

# Phase 2: Resume & Complete Remaining Low-Rank Runs on Idiap (Single-GPU RTX3090)
# Usage: sbatch sbatch_phase2_resume.sh
set -eo pipefail

BASE_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/low_rank_study"
cd "${BASE_DIR}"
mkdir -p /idiap/home/adubois/project_ma1/TIGER/logs
PYTHON="/idiap/temp/adubois/miniconda3/envs/tiger/bin/python"

EXPS=(
    "small sep_and_mask 64"
    "small sep_and_mask 48"
    "mid sep_and_mask 48"
    "small sep_and_mask 80"
    "small sep_and_mask 96"
    "small sep_and_mask 24"
    "mid sep_and_mask 24"
    "mid sep_and_mask 12"
)

IDX="${SLURM_ARRAY_TASK_ID:-0}"
read -r FAM SCOPE RK <<< "${EXPS[$IDX]}"
TAG="${FAM}_${SCOPE}_rank${RK}"
SAVE_DIR="${BASE_DIR}/checkpoints/${TAG}"

echo "=========================================================="
echo "[Task ${IDX}] ${TAG} | save_dir=${SAVE_DIR}"
echo "Host: $(hostname) | Start: $(date)"
echo "=========================================================="

$PYTHON train_low_rank_tiger.py \
    --model_family "${FAM}" \
    --scope "${SCOPE}" \
    --rank "${RK}" \
    --save_dir "${SAVE_DIR}" \
    --epochs 60 \
    --patience 8 \
    --early_stop_patience 15 \
    --batch_size 4 \
    --segment 3.0 \
    --num_workers 4
