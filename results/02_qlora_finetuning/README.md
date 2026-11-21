# Phase 2 QLoRA Fine-Tuning Results Directory (`results/02_qlora_finetuning`)

Ce dossier est destiné à recevoir l'archive `phase2_finetuning_results.zip` générée par le notebook Kaggle [`notebooks/02_qlora_finetuning_qwen3b.ipynb`](../../notebooks/02_qlora_finetuning_qwen3b.ipynb).

## Contenu attendu après décompression
- `REPORT_PHASE2_FINETUNING.md` : Rapport complet d'entraînement (courbes de loss, réduction de perplexité avant/après sur les 6 tâches Forge, efficacité mémoire VRAM PEFT, aperçu qualitatif).
- `lora_adapter/` : Adaptateur PEFT LoRA (`r=16, alpha=32`, ~115 Mo) — réutilisé directement en **Phase 3** (Post-Benchmark & Ablations `FP16 vs INT8 vs INT4` + Optimisation de Tokens).
- `tables/` : Historique d'entraînement `.csv`/`.md`, perplexité par domaine avant/après fine-tuning, et bilan matériel/énergie.
- `figures/` : 4 graphiques `300 DPI` `.png` (Courbe Train/Val Loss, Réduction de Perplexité par Tâche, Schedule LR & Grad Norm, Efficacité VRAM PEFT).
- `metadata/finetuning_manifest.json` : Empreinte complète de reproductibilité.

*(Note : Le gros fichier binaire `.gguf` [~1,93 Go] téléchargé séparément depuis Kaggle Output doit être placé dans `deployment/` pour Ollama — il est automatiquement ignoré par `.gitignore` pour ne pas bloquer GitHub).*
