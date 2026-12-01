# Low-Rank / LoRA Threshold Study (Single-GPU Cluster / Idiap)

Pipeline autonome pour exécuter les Phases 0 à 3 de [`lora_threshold_guide.md`](../lora_threshold_guide.md) sur des nœuds Single-GPU (`rtx3090:1` / `a100:1`).

## Commandes d'exécution sur le cluster Idiap

```bash
cd /idiap/home/adubois/project_ma1/TIGER/mixture_of_experts/low_rank_study

# Phase 0 : Audit Params & MACs (sans training)
/idiap/temp/adubois/miniconda3/envs/tiger/bin/python low_rank_layers.py

# Phase 2 : Sweep complet (16 runs) en parallèle via Slurm Array (recommandé)
sbatch sbatch_phase2_array.sh

# Ou en séquentiel sur 1 seul GPU :
# sbatch sbatch_phase2_seq.sh

# Phase 3 : Frontière de Pareto & sélection de r* (une fois les runs terminés)
/idiap/temp/adubois/miniconda3/envs/tiger/bin/python analyze_pareto.py
```

Les résultats sont agrégés automatiquement (avec verrou fichier `flock`) dans `results/benchmark_results.csv`, puis analysés dans `results/pareto/` (`pareto_frontier.png`, `pareto_frontier.html`, `pareto_summary.json`).
