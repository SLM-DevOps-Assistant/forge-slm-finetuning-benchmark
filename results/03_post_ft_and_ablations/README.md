# Phase 3 Post-Fine-Tuning Evaluation & Ablation Studies (`results/03_post_ft_and_ablations`)

Ce dossier est destiné à recevoir l'archive `phase3_post_ft_and_ablations.zip` générée automatiquement par le notebook Kaggle [`notebooks/03_post_ft_ablations_and_quantization.ipynb`](../../notebooks/03_post_ft_ablations_and_quantization.ipynb).

## Les 5 Études Expérimentales Couvertes (Section 2.3 & Section 4 du PDF)

1. **`Base SLM vs Fine-Tuned SLM`** : Comparaison complète sur les `180` cas Forge + `18` tâches Python exécutables (`198` évaluations) face aux 3 SLMs de Phase 1 sur les **16 métriques du cahier des charges**.
2. **`FP16 vs INT8 vs INT4 (NF4)`** : Étude de quantification post-entraînement (VRAM poids & pic, TTFT, latence, débit `tokens/s`, énergie GPU en Joules, rétention de score et `pass@1`).
3. **`Standard vs Optimized Prompting`** : Impact de l'optimisation de prompts sur la consommation de tokens (entrée/sortie), la latence, le coût et la qualité.
4. **`Full vs Reduced Context`** : Impact de la compression déterministe de contexte code (`token_optimizer.py`) sur les tokens d'entrée et le `TTFT`.
5. **`Systems Optimization (KV Cache, SDPA, Batching)` & `Single-Agent vs Multi-Agent Workflow`** : Gain matériel du KV Cache / Batching (`1, 4, 8`) et comparaison d'un appel monolithique face à une chaîne de 3 agents Forge spécialisés (`Analyzer -> Debugger -> Test-Generator`).
