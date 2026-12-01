#!/bin/bash
#SBATCH --job-name=tiger-lowrank-seq
#SBATCH --account=pause
#SBATCH --partition=gpu
#SBATCH --qos=gpu_8h
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%j.out
#SBATCH --error=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%j.err

# Sequential Single-GPU runner (also runnable directly without Slurm: ./sbatch_phase2_seq.sh)
set -eo pipefail

cd /idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/low_rank_study
mkdir -p /idiap/home/adubois/project_ma1/TIGER/logs
PYTHON="/idiap/temp/adubois/miniconda3/envs/tiger/bin/python"

run_exp() {
    local fam="$1"
    local scope="$2"
    local extra="$3"
    echo "=== Running: family=${fam} | scope=${scope} | ${extra} ==="
    $PYTHON train_low_rank_tiger.py --model_family "${fam}" --scope "${scope}" ${extra} --epochs 100 --batch_size 4 --segment 3.0 --num_workers 4
}

run_exp small none ""
run_exp mid   none ""
run_exp tiny  none ""

for r in 48 32 24 16 12 8 4; do
    run_exp small sep_and_mask "--rank ${r}"
done

for r in 16 12 8 6 4 2; do
    run_exp tiny sep_and_mask "--rank ${r}"
done

echo "=== Running Phase 3 Pareto Analysis ==="
$PYTHON analyze_pareto.py
