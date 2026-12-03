#!/bin/bash
#SBATCH --job-name=tiger-lr-eval
#SBATCH --account=pause
#SBATCH --partition=gpu
#SBATCH --qos=gpu_8h
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%j.out
#SBATCH --error=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%j.err

set -eo pipefail
BASE_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/low_rank_study"
cd "${BASE_DIR}"
mkdir -p /idiap/home/adubois/project_ma1/TIGER/logs
PYTHON="/idiap/temp/adubois/miniconda3/envs/tiger/bin/python"

for item in "small:64" "small:48" "mid:48"; do
    FAM="${item%%:*}"
    RK="${item##*:}"
    CKPT="${BASE_DIR}/checkpoints/${FAM}_sep_and_mask_rank${RK}/best.pt"
    echo "=== Evaluating ${FAM} r=${RK} (${CKPT}) ==="
    $PYTHON eval_checkpoints.py \
        --model_family "${FAM}" \
        --scope sep_and_mask \
        --rank "${RK}" \
        --ckpt_path "${CKPT}"
done
