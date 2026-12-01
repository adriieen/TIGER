#!/usr/bin/env bash
set -euo pipefail

cd /users/eleves-a/2023/adrien.dubois/4A/project_ma1/TIGER

PYTHON="/users/eleves-a/2023/adrien.dubois/.conda/envs/tiger/bin/python"
CONF_DIR="/users/eleves-a/2023/adrien.dubois/4A/project_ma1/X_training/training_per_features/quintiles"

CONFIGS=(
    "quintile2_f0mean.yml"
    "quintile3_f0mean.yml"
    "quintile4_f0mean.yml"
    "quintile5_f0mean.yml"
    "uniform_sample_same_config.yml"
)

for conf in "${CONFIGS[@]}"; do
    echo "=========================================================="
    echo "[$(date)] Testing: ${conf}"
    echo "=========================================================="
    "$PYTHON" audio_test_modified.py --conf_dir "${CONF_DIR}/${conf}"
done

echo "✅ Tous les tests sont terminés !"
