#!/usr/bin/env bash
# ==============================================================================
# Sequential Test + Expert Specialization + Oracle Evaluation on Idiap (1 GPU)
# Usage:
#   bash /idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien/analyze_results/week15/eval_week15.sh
# ==============================================================================
set -eo pipefail

WEEK15_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien/analyze_results/week15"
MOE_OUT="${WEEK15_DIR}/MoE_on_test_set"
CUR_OUT="${WEEK15_DIR}/curriculum"
SPEC_OUT="${WEEK15_DIR}/experts_specialization_study"

PIPE_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien"
EVAL_PY="${PIPE_DIR}/eval_model.py"
SPEC_PY="${PIPE_DIR}/eval_experts_specialization.py"

MOE_MODELS="/idiap/home/adubois/project_ma1/TIGER/trained_models/2_experts/pretrained_router_and_plugged_tiger"
CUR_MODELS="/idiap/home/adubois/project_ma1/TIGER/trained_models/2_experts/post-training-with-low_DF0/from_300_ep"

PYTHON="/idiap/temp/adubois/miniconda3/envs/tiger/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
    PYTHON="python"
fi

mkdir -p "${MOE_OUT}" "${CUR_OUT}" "${SPEC_OUT}"

run_test_eval() {
    local out_dir="$1"
    local name="$2"
    local ckpt="$3"
    shift 3
    if [[ ! -f "${ckpt}" ]]; then
        echo "[WARN] Checkpoint introuvable, skip: ${ckpt}"
        return 0
    fi
    local out_txt="${out_dir}/${name}.txt"
    if [[ -s "${out_txt}" ]]; then
        echo "[Skip] Déjà évalué : ${out_txt}"
        return 0
    fi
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
    if [[ -s "${SPEC_OUT}/${name}_specialization.txt" && -s "${SPEC_OUT}/${name}_oracle.txt" ]]; then
        echo "[Skip] Déjà évalué (spec+oracle) : ${name}"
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

# ------------------------------------------------------------------------------
# 1. Evaluations sur le test set (MoE_on_test_set/ et curriculum/)
# ------------------------------------------------------------------------------
run_test_eval "${MOE_OUT}" "moe_tiny_from_300ep_lr_5e-4" "${MOE_MODELS}/full_from_300ep/lr_5e-4/best.pt" --temperature 0.1
run_test_eval "${MOE_OUT}" "moe_tiny_from_500ep_lr_1e-4" "${MOE_MODELS}/full_from_500ep/lr_1e-4/best.pt" --temperature 0.1
run_test_eval "${MOE_OUT}" "moe_tiny_from_500ep_lr_5e-4" "${MOE_MODELS}/full_from_500ep/lr_5e-4/best.pt" --temperature 0.1

run_test_eval "${CUR_OUT}" "curriculum_300ep_lr_5e-4" "${CUR_MODELS}/lr_5e-4/best_model.pth" --nb_experts 2
run_test_eval "${CUR_OUT}" "curriculum_300ep_lr_1e-3" "${CUR_MODELS}/lr_1e-3/best_model.pth" --nb_experts 2

# ------------------------------------------------------------------------------
# 2. Spécialisation individuelle des experts + Oracle Routing (experts_specialization_study/)
# ------------------------------------------------------------------------------
run_spec_eval "moe_tiny_from_300ep_lr_5e-4" "${MOE_MODELS}/full_from_300ep/lr_5e-4/best.pt" --temperature 0.1
run_spec_eval "moe_tiny_from_500ep_lr_1e-4" "${MOE_MODELS}/full_from_500ep/lr_1e-4/best.pt" --temperature 0.1
run_spec_eval "moe_tiny_from_500ep_lr_5e-4" "${MOE_MODELS}/full_from_500ep/lr_5e-4/best.pt" --temperature 0.1
run_spec_eval "moe_tiny_from_150ep_lr_1e-4" "${MOE_MODELS}/full_from_150ep/best.pt"          --temperature 0.1

echo ""
echo "✅ Toutes les évaluations week15 (test + spécialisation + oracle) sont terminées."
