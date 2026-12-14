#!/usr/bin/env bash
# ==============================================================================
# Sequential Test Evaluation on Idiap -> saves one .txt console log per model
# Usage:
#   bash /idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien/analyze_results/week15/eval_week15.sh
# ==============================================================================
set -eo pipefail

OUT_DIR="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien/analyze_results/week15"
EVAL_PY="/idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/pipeline_adrien/eval_model.py"
MODELS="/idiap/home/adubois/project_ma1/TIGER/trained_models/2_experts/pretrained_router_and_plugged_tiger"

PYTHON="/idiap/temp/adubois/miniconda3/envs/tiger/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
    PYTHON="python"
fi

mkdir -p "${OUT_DIR}"

run_eval() {
    local name="$1"
    local ckpt="$2"
    shift 2
    local out_txt="${OUT_DIR}/${name}.txt"

    echo ""
    echo "======================================================================"
    echo "  [Eval] ${name} -> ${out_txt}"
    echo "======================================================================"
    "${PYTHON}" "${EVAL_PY}" \
        --ckpt "${ckpt}" \
        --split test \
        --segment none \
        "$@" | tee "${out_txt}"
}

run_eval "moe_tiny_from_150ep_T0.1" "${MODELS}/full_from_150ep/best.pt" --temperature 0.1
run_eval "moe_tiny_from_300ep_T0.1" "${MODELS}/full_from_300ep/best.pt" --temperature 0.1
run_eval "moe_tiny_from_500ep_T1.0" "${MODELS}/full_from_500ep/best.pt" --temperature 1.0
run_eval "baseline_tiny_300ep"      "${MODELS}/full_from_300ep/baseline_tiny_300ep_best_model.pth" --nb_experts 2
run_eval "baseline_tiny_500ep"      "${MODELS}/full_from_500ep/baseline_tiny_500ep_best_model.pth" --nb_experts 2

echo ""
echo "✅ Toutes les évaluations week15 sont terminées dans ${OUT_DIR}"
