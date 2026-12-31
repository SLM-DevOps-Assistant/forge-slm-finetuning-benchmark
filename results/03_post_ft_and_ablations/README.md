# Phase 3 Post-Fine-Tuning Evaluation & 5-Axis Ablation Results (`results/03_post_ft_and_ablations`)

Ce dossier rassemble les résultats expérimentaux finaux exécutés sur Kaggle `Tesla T4` ([`REPORT_PHASE3_ABLATIONS.md`](./REPORT_PHASE3_ABLATIONS.md)), couvrant la comparaison **Base vs Fine-Tuned** sur les 16 métriques du cahier des charges ainsi que les **5 études d'ablation** exigées par les Sections 2.3 et 4 du PDF.

---

## Résultats Principaux

1. **Gain sur les 6 Domaines Forge (`Base Qwen2.5-Coder-3B` vs `Fine-Tuned Forge`)** :
   - **Score Moyen Forge 6-Tâches** : `35.72%` $\rightarrow$ **`50.31%`** (**`+14.59 pp`**, soit **`+40,8 %` de gain relatif**), battant les 3 SLMs de base sur **100 % des 6 domaines** :
     - `debugging` : `19.91%` $\rightarrow$ **`53.34%`** (`+33.43 pp`)
     - `test-generation` : `36.04%` $\rightarrow$ **`54.94%`** (`+18.90 pp`)
     - `code-analysis` : `44.74%` $\rightarrow$ **`56.55%`** (`+11.81 pp`)
     - `devops` : `49.14%` $\rightarrow$ **`59.32%`** (`+10.18 pp`)
     - `code-review` : `34.80%` $\rightarrow$ **`43.37%`** (`+8.57 pp`)
     - `documentation` : `29.72%` $\rightarrow$ **`34.33%`** (`+4.61 pp`)
   - **Réduction massive de la verbosité, de la latence, de l'énergie et des hallucinations** :
     - Tokens générés : `246` $\rightarrow$ **`110` tokens/tâche** (**`-55,3 %`**)
     - Latence moyenne : `11.43 s` $\rightarrow$ **`4.97 s`** (**`-56,5 %`**, `2,3×` plus rapide)
     - Énergie GPU & Coût : `752.85 J` $\rightarrow$ **`328.10 J/tâche`** (**`-56,4 %`**, `$1.11` $\rightarrow$ **`$0.48 / 1k tâches`**)
     - Taux d'hallucination / erreur structurelle : `21.67%` $\rightarrow$ **`6.67%`** (**`-69,2 %`**)
     - Succès de compilation/syntaxe : `57.69%` $\rightarrow$ **`79.49%`** (`+21.80 pp`)
2. **Quantification (`FP16` vs `INT4 NF4 Double-Quant` vs `FP4`)** :
   - `INT4 NF4 Double-Quant` conserve **100 % de la qualité** (`45.31%` Composite contre `44.36%` en `FP16`, et `44.44%` Vuln F1 contre `33.33%`), tandis qu'une quantification naïve `FP4` dégrade fortement la précision (`18.17%`), justifiant le choix de **`NF4`** sur GPU et **`GGUF Q8_0`** (`3.06 Go`, `-50.4 %` de taille disque face aux `6.17 Go` FP16) sur Ollama local.
3. **Optimisation de Prompts (`Standard Verbose` vs `Forge Aligned` vs `Token-Optimized Compact`)** :
   - Le prompt compact préserve **`99,8 %` du score (`48.84%` vs `48.94%`)** tout en économisant **`-13,85 %` de tokens totaux**, **`-38,7 %` de tokens générés**, **`-37,8 %` de latence** (`8.47 s` $\rightarrow$ `5.27 s`) et **`-38,6 %` d'énergie/coût**.
4. **Compression de Contexte Code (`Full` vs `Reduced Context`)** :
   - Réduit les tokens d'entrée de **`-16,24 %`** (`378.2` $\rightarrow$ `316.8`), accélère le **`TTFT` de `+14,49 %`** (`250.2 ms` $\rightarrow$ `214.0 ms`), et **améliore même le score de `48.94%` à `50.03%` (`+1.09 pp`)** en éliminant le bruit (en-têtes de licences, checklists d'issues, commentaires décoratifs).
5. **Optimisations Systèmes (`KV Cache`, `SDPA`, `Batching`) & Architecture Agentique (`Single-Agent` vs `3-Agent Specialized Workflow`)** :
   - **KV Cache ON vs OFF** : **`4,43×` plus de débit** (`4.42` $\rightarrow$ `19.59 tok/s`) et **`12,1×` moins de latence** (`18.25 s` $\rightarrow$ `1.51 s`).
   - **Attention `SDPA` vs `Eager`** : **`-48,2 %` de Peak VRAM** (`12 084 Mo` $\rightarrow$ `6 264 Mo`).
   - **Batching (`Batch=1` $\rightarrow$ `Batch=4`)** : **`+82,0 %` de débit système** (`19.91` $\rightarrow$ `36.23 tok/s`).
   - **Single-Agent Monolithique vs Pipeline Spécialisé 3-Agents Forge (`Analyzer -> Debugger -> TestGen`)** : Le `pass@1` de correction de bugs/failles bondit de **`25.00%` $\rightarrow$ `66.67%` (`2,67×`)** et le taux d'assertions validées passe de **`46.53%` $\rightarrow$ `90.00%`** !

---

## Contenu du Répertoire

- [`REPORT_PHASE3_ABLATIONS.md`](./REPORT_PHASE3_ABLATIONS.md) : Rapport complet avec les 7 tableaux Markdown et les 6 graphiques.
- `tables/` : `01` à `07` en `.csv` et `.md`.
- `figures/` : `01` à `06` en `.png` (`300 DPI`).
- `predictions/` : Générations complètes `forge_ft_fp16_forge_180.jsonl` et `forge_ft_fp16_exec_18.jsonl`.
- `metadata/` : Traces JSON détaillées de chaque étude d'ablation.
