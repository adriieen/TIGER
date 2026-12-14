#!/bin/bash
#SBATCH --job-name=moe-2exp-frozen-router
#SBATCH --account=pause
#SBATCH --partition=gpu
#SBATCH --gpus=rtx3090:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%j.out
#SBATCH --error=/idiap/home/adubois/project_ma1/TIGER/logs/%x_%j.err

# ==============================================================================
# Pipeline séquentielle (2 étapes) sur Idiap :
#   1) Entraînement standalone du routeur DeltaF0Router sur 2 moitiés (nb_experts=2)
#   2) Chargement de best_router.pt dans Joint_MoE_TIGER avec routeur gelé (lr_router=0)
#      + entraînement des 2 experts TIGER-tiny sur 200 epochs (lr_experts=1e-4)
# ==============================================================================
set -eo pipefail

BASE_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien"
cd "${BASE_DIR}"
mkdir -p /idiap/home/adubois/project_ma1/TIGER/logs

ENV_BIN="/idiap/temp/adubois/miniconda3/envs/tiger/bin"
PYTHON="${ENV_BIN}/python"
TORCHRUN="${ENV_BIN}/torchrun"

NB_EXPERTS=2
INIT_CKPT="/idiap/home/adubois/project_ma1/TIGER/trained_models/TIGER-EchoSet_cleaned_small-tiny-500ep/epoch=490.ckpt"
EXP_ROOT="${BASE_DIR}/checkpoints/2_experts_frozen_router"
ROUTER_DIR="${EXP_ROOT}/router_2bins"
MOE_DIR="${EXP_ROOT}/2_experts_frozen_router_unified_config"

NGPUS=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)

echo "======================================================================"
echo "  [STEP 1/2] Training standalone 2-bin DeltaF0Router on $(hostname) | GPUs=${NGPUS}"
echo "  Save dir : ${ROUTER_DIR}"
echo "======================================================================"

ROUTER_ARGS=(
    --nb_experts "${NB_EXPERTS}"
    --save_dir "${ROUTER_DIR}"
    --epochs 60
    --batch_size 16
    --segment 3.0
    --val_crop_mode active
    --val_subsample 1.0
    --val_subsample_seed 42
    --num_workers 6
    --lr 1e-3
    --weight_decay 1e-2
    --dropout 0.2
    --temperature 1.0
    --crop_freq
    --scheduler cosine
    --early_stop_patience 30
)

if [[ "${NGPUS}" -gt 1 ]]; then
    "${TORCHRUN}" --standalone --nproc_per_node="${NGPUS}" train_router_2bins.py "${ROUTER_ARGS[@]}"
else
    "${PYTHON}" train_router_2bins.py "${ROUTER_ARGS[@]}"
fi

ROUTER_CKPT="${ROUTER_DIR}/best_router.pt"
if [[ ! -f "${ROUTER_CKPT}" ]]; then
    echo "[ERROR] Missing trained router checkpoint: ${ROUTER_CKPT}"
    exit 1
fi

echo ""
echo "======================================================================"
echo "  [STEP 2/2] Training 2 TIGER-tiny experts with FROZEN router (200 ep, lr=1e-4)"
echo "  Router ckpt : ${ROUTER_CKPT}"
echo "  Expert init : ${INIT_CKPT}"
echo "  Save dir    : ${MOE_DIR}"
echo "======================================================================"

MOE_ARGS=(
    --nb_experts "${NB_EXPERTS}"
    --expert_init_ckpt "${INIT_CKPT}"
    --router_init_ckpt "${ROUTER_CKPT}"
    --freeze_router
    --save_dir "${MOE_DIR}"
    --epochs 200
    --batch_size 6
    --segment 3.0
    --val_crop_mode none
    --val_subsample 0.1
    --val_subsample_seed 42
    --num_workers 6
    --lambda_cls 0.0
    --temperature 0.1
    --lr_router 0.0
    --lr_experts 1e-4
    --patience 15
    --early_stop_patience 50
    --no_wandb
)

mkdir -p "${MOE_DIR}"
{
    echo "# Job: ${SLURM_JOB_ID:-local} | Host: $(hostname) | GPUs: ${NGPUS} | Date: $(date)"
    for arg in "${MOE_ARGS[@]}"; do
        echo "    ${arg}"
    done
} > "${MOE_DIR}/training_config.txt"

if [[ "${NGPUS}" -gt 1 ]]; then
    "${TORCHRUN}" --standalone --nproc_per_node="${NGPUS}" train_ddp.py "${MOE_ARGS[@]}"
else
    "${PYTHON}" train_ddp.py "${MOE_ARGS[@]}"
fi

echo "✅ Pipeline séquentielle terminée (Router 2-bins + MoE 2 experts routeur gelé)."
