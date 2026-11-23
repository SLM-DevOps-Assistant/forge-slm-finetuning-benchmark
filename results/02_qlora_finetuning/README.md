# Phase 2 QLoRA Fine-Tuning Results (`results/02_qlora_finetuning`)

Ce dossier contient l'ensemble des artefacts expérimentaux issus de l'entraînement QLoRA 4-bit (`bitsandbytes_4bit_nf4_qlora_sdpa`, `r=16, alpha=32`, Response-Only Loss Masking) de **`Qwen/Qwen2.5-Coder-3B-Instruct`** sur les `14 728` exemples équilibrés de `train-v3.jsonl` exécuté sur Kaggle `Tesla T4`.

## Résultats Clés ([`REPORT_PHASE2_FINETUNING.md`](./REPORT_PHASE2_FINETUNING.md))

- **Convergence & Early-Stopping Optimal (`Step 200`)** :
  - **Validation Loss globale** : `1.3008` (Base) $\rightarrow$ **`0.9759`** (`-25,0 %`)
  - **Validation Perplexity globale** : `3.672` (Base) $\rightarrow$ **`2.654`** (**`-27,7 %`**)
- **Réduction de Perplexité par Domaine Forge** :
  - `code-analysis` (*PrimeVul* CWE) : `27.488` $\rightarrow$ **`2.900`** (**`-89,45 %`**)
  - `documentation` (*CodeSearchNet*) : `19.026` $\rightarrow$ **`8.038`** (**`-57,75 %`**)
  - `devops` (*NL2SH-ALFA*) : `5.598` $\rightarrow$ **`3.235`** (**`-42,22 %`**)
  - `code-review` (*GitHub PR Diff*) : `10.584` $\rightarrow$ **`6.597`** (**`-37,67 %`**)
  - `debugging` (*Unified Diff Patch*) : `2.860` $\rightarrow$ **`2.355`** (**`-17,68 %`**)
  - `test-generation` (*TestGenEval*) : `2.521` $\rightarrow$ **`2.303`** (**`-8,67 %`**)
- **Efficience Matérielle PEFT** :
  - Seulement **`29 933 568` paramètres entraînables (`1,73 %`)**
  - **Économie de VRAM** : **`51,26 %`** (`14,4 Go` sur un seul GPU T4 contre `~29,6 Go` estimés en Full Fine-Tuning)

## Arborescence des Fichiers

- [`REPORT_PHASE2_FINETUNING.md`](./REPORT_PHASE2_FINETUNING.md) : Rapport complet d'entraînement et aperçus qualitatifs sur les 6 agents.
- `tables/` :
  - `01_training_loss_history.csv` / `.md` (`921` optimizer steps)
  - `02_validation_checkpoints.csv` / `.md` (suivi tous les `100` steps)
  - `03_per_task_perplexity_before_vs_after.csv` / `.md`
  - `04_peft_efficiency_and_hardware_summary.csv` / `.md`
- `figures/` (`300 DPI` `.png`) :
  - `01_training_and_validation_loss_curve.png`
  - `02_perplexity_before_vs_after_by_task.png`
  - `03_lr_schedule_and_gradient_norm.png`
  - `04_peft_memory_and_parameter_efficiency.png`
- `metadata/finetuning_manifest.json` : Audit matériel, énergétique (`263,13 Wh`) et hyperparamétrique.
- `lora_adapter/` : Métadonnées PEFT (`adapter_config.json`, `chat_template.jinja`, `tokenizer_config.json` versionnés dans Git ; `adapter_model.safetensors` [`114,25 Mo`] conservé localement et exclu de GitHub via `.gitignore` pour respecter la limite de `100 Mo`).
