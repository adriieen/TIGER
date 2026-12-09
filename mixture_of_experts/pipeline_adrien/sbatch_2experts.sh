#!/bin/bash
#SBATCH --job-name=moe-2experts-v3
#SBATCH --account=pause
#SBATCH --partition=gpu
#SBATCH --gpus=rtx3090:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%j.out
#SBATCH --error=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%j.err

# Pour passer en multi-GPU sur un nœud Idiap (ex: 2 ou 4 GPUs), change simplement :
#   #SBATCH --gpus=rtx3090:2  (ou :4)
# Le script détecte automatiquement le nombre de GPUs alloués et bascule sur torchrun !
set -eo pipefail

BASE_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien"
cd "${BASE_DIR}"
mkdir -p /idiap/home/adubois/project_ma1/TIGER/logs

ENV_BIN="/idiap/temp/adubois/miniconda3/envs/tiger/bin"
PYTHON="${ENV_BIN}/python"
TORCHRUN="${ENV_BIN}/torchrun"

NB_EXPERTS="${NB_EXPERTS:-2}"
INIT_CKPT="/idiap/home/adubois/project_ma1/TIGER/trained_models/TIGER-EchoSet_cleaned_small-tiny-500ep/epoch=490.ckpt"
SAVE_DIR="${BASE_DIR}/checkpoints/2_experts_v3/moe_tiny_${NB_EXPERTS}experts_from_490ep"

NGPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)
echo "=========================================================="
echo "Joint_MoE_TIGER (${NB_EXPERTS} experts) on $(hostname) | GPUs=${NGPUS} | $(date)"
echo "Init ckpt : ${INIT_CKPT}"
echo "Save dir  : ${SAVE_DIR}"
echo "=========================================================="

COMMON_ARGS=(
    --nb_experts "${NB_EXPERTS}"
    --expert_init_ckpt "${INIT_CKPT}"
    --save_dir "${SAVE_DIR}"
    --epochs 100
    --batch_size 4
    --segment 3.0
    --num_workers 6
    --lambda_cls 2.0
    --temperature 1.0
    --lr_router 2e-3
    --lr_experts 4e-5
    --patience 25
    --early_stop_patience 50
)

mkdir -p "${SAVE_DIR}"
{
    echo "# Job: ${SLURM_JOB_ID:-local} | Host: $(hostname) | GPUs: ${NGPUS} | Date: $(date)"
    for ((i=0; i<${#COMMON_ARGS[@]}; i+=2)); do
        echo "    ${COMMON_ARGS[i]} ${COMMON_ARGS[i+1]}"
    done
} > "${SAVE_DIR}/training_config.txt"

if [[ "${NGPUS}" -gt 1 ]]; then
    "${TORCHRUN}" --standalone --nproc_per_node="${NGPUS}" train_ddp.py "${COMMON_ARGS[@]}"
else
    "${PYTHON}" train_ddp.py "${COMMON_ARGS[@]}"
fi
