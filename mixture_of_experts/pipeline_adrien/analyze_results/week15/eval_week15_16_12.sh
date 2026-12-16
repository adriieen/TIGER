#!/usr/bin/env bash
# ==============================================================================
# Evaluations immédiates (16/12) sur Idiap (1 GPU) pour les modèles déjà finis :
#   1) Test set : 300ep_lr_5e-4, 500ep_lr_1e-4
#   2) Spec + Oracle : 300ep_lr_5e-4, 500ep_lr_1e-4, 150ep_lr_1e-4
# Usage:
#   bash /idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien/analyze_results/week15/eval_week15_16_12.sh
# ==============================================================================
set -eo pipefail

WEEK15_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien/analyze_results/week15"
MOE_OUT="${WEEK15_DIR}/MoE_on_test_set"
SPEC_OUT="${WEEK15_DIR}/experts_specialization_study"

PIPE_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien"
EVAL_PY="${PIPE_DIR}/eval_model.py"
SPEC_PY="${PIPE_DIR}/eval_experts_specialization.py"

MOE_MODELS="/idiap/home/adubois/project_ma1/TIGER/trained_models/2_experts/pretrained_router_and_plugged_tiger"

PYTHON="/idiap/temp/adubois/miniconda3/envs/tiger/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
    PYTHON="python"
fi

mkdir -p "${MOE_OUT}" "${SPEC_OUT}"

run_test_eval() {
    local name="$1"
    local ckpt="$2"
    shift 2
    if [[ ! -f "${ckpt}" ]]; then
        echo "[WARN] Checkpoint introuvable, skip: ${ckpt}"
        return 0
    fi
    local out_txt="${MOE_OUT}/${name}.txt"
    echo ""
    echo "======================================================================"
    echo "  [Test Eval] ${name} -> ${out_txt}"
    echo "======================================================================"
    "${PYTHON}" "${EVAL_PY}" \
        --ckpt "${ckpt}" \
        --split test \
        --segment none \
        "$@" | tee "${out_txt}"
}

run_spec_eval() {
    local name="$1"
    local ckpt="$2"
    shift 2
    if [[ ! -f "${ckpt}" ]]; then
        echo "[WARN] Checkpoint introuvable, skip spec+oracle: ${ckpt}"
        return 0
    fi
    echo ""
    echo "======================================================================"
    echo "  [Spec + Oracle] ${name} -> ${SPEC_OUT}"
    echo "======================================================================"
    "${PYTHON}" "${SPEC_PY}" \
        --ckpt "${ckpt}" \
        --name "${name}" \
        --out_dir "${SPEC_OUT}" \
        "$@"
}

# 1. Test set (modèles déjà terminés)
run_test_eval "moe_tiny_from_300ep_lr_5e-4" "${MOE_MODELS}/full_from_300ep/lr_5e-4/best.pt" --temperature 0.1
run_test_eval "moe_tiny_from_500ep_lr_1e-4" "${MOE_MODELS}/full_from_500ep/lr_1e-4/best.pt" --temperature 0.1

# 2. Spécialisation individuelle + Oracle (modèles déjà terminés)
run_spec_eval "moe_tiny_from_300ep_lr_5e-4" "${MOE_MODELS}/full_from_300ep/lr_5e-4/best.pt" --temperature 0.1
run_spec_eval "moe_tiny_from_500ep_lr_1e-4" "${MOE_MODELS}/full_from_500ep/lr_1e-4/best.pt" --temperature 0.1
run_spec_eval "moe_tiny_from_150ep_lr_1e-4" "${MOE_MODELS}/full_from_150ep/best.pt"          --temperature 0.1

echo ""
echo "✅ Evaluations 16/12 terminées !"
