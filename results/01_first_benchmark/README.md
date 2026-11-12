# Phase 1 Benchmark Results Directory (`results/01_first_benchmark`)

Ce répertoire est destiné à recevoir l'archive `first_benchmark_results.zip` générée automatiquement à la fin de l'exécution du notebook Kaggle [`notebooks/01_first_slm_benchmark.ipynb`](../../notebooks/01_first_slm_benchmark.ipynb).

## Procédure d'importation après exécution sur Kaggle

1. Téléchargez `first_benchmark_results.zip` depuis l'onglet **Output** (`/kaggle/working/`) de votre session Kaggle.
2. Décompressez son contenu directement dans ce dossier (`results/01_first_benchmark/`) :
   - `REPORT_FIRST_BENCHMARK.md` : Rapport exécutif généré automatiquement avec sélection du meilleur SLM.
   - `tables/` : Tableaux comparatifs (`.csv` et `.md`) prêts pour le rapport final et le dashboard LLMOps.
   - `figures/` : Graphiques haute résolution (`300 DPI` `.png`) — Radar multi-tâches, Frontière de Pareto Qualité/Vitesse/VRAM, Distribution Latence & TTFT, Empreinte VRAM & Énergie, Heatmap par tâche.
   - `predictions/` : Générations brutes `.jsonl` par modèle (traçabilité complète).
   - `metadata/experiment_manifest.json` : Empreinte matérielle et logicielle exacte de la session GPU T4.
3. Commitez les résultats dans Git :
   ```bash
   git add results/01_first_benchmark/
   git commit -m "results(benchmark): add Phase 1 zero-shot SLM benchmark artifacts from Kaggle T4"
   ```
