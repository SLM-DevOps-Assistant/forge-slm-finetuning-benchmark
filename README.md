# Efficient Small Language Models (SLMs) for Software Engineering, Testing & DevOps

> **Repository Role**: Dedicated **LLM Research, Benchmarking, Parameter-Efficient Fine-Tuning (PEFT/QLoRA), Performance Optimization & Local Ollama Deployment** repository within our Software Engineering AI Platform organization.

---

## 1. Engineering Scope & 4-Stage Experimental Pipeline

This repository implements the experimental and model-engineering backbone for **Forge**, a multi-agent AI Software Engineering assistant spanning **6 specialized domains**:
1. **`code-analysis`** — Security vulnerability & CWE weakness detection (`PrimeVul`).
2. **`code-review`** — Actionable pull-request diff review (`GitHub CodeReview`).
3. **`debugging`** — Failure root-cause diagnosis & minimal unified diff patch generation.
4. **`devops`** — Natural language to safe, syntactically valid shell/DevOps commands (`NL2SH-ALFA`).
5. **`documentation`** — Grounded developer documentation without hallucinated APIs (`CodeSearchNet`).
6. **`test-generation`** — Unit, edge-case, and regression test generation (`TestGenEval`).

| Stage | Status | Execution Environment | Key Findings & Artifacts |
| :--- | :---: | :--- | :--- |
| **Phase 1 — First SLM Benchmark** | **Completed** | Kaggle `Tesla T4` (`FP16`, `SDPA`) | **Winner: `Qwen2.5-Coder-3B-Instruct` (`43.72%` Composite, `63.17%` Unit-Test Pass, `79.41%` Coverage, `6.40 GB` Peak VRAM)** vs `Phi-3.5-Mini` (`42.69%`) & `DeepSeek-Coder-1.3B` (`38.49%`). Artifacts: [`results/01_first_benchmark/`](results/01_first_benchmark/REPORT_FIRST_BENCHMARK.md). |
| **Phase 2 — QLoRA Fine-Tuning** | **Completed** | Kaggle `Tesla T4` (`4-bit NF4 QLoRA`, `r=16`) | Trained on `14,728` balanced `train-v3` samples (`29.9M` trainable params = `1.73%`, `51.3%` VRAM savings). **Overall Perplexity `-27.7%`** (`3.672 -> 2.654`); **`code-analysis` `-89.5%`**, **`documentation` `-57.8%`**, **`devops` `-42.2%`**, **`code-review` `-37.7%`**. Artifacts: [`results/02_qlora_finetuning/`](results/02_qlora_finetuning/REPORT_PHASE2_FINETUNING.md). |
| **Phase 3 — Post-FT & Ablations** | **Ready** | Kaggle `GPU T4 x2` | Head-to-head `Base vs Fine-Tuned` (`198` tasks) + `FP16 vs INT8 vs INT4` + `Standard vs Optimized Prompt` + `Full vs Reduced Context` + `KV Cache/SDPA/Batching` + `Single vs Multi-Agent` via [`notebooks/03_post_ft_ablations_and_quantization.ipynb`](notebooks/03_post_ft_ablations_and_quantization.ipynb). |
| **Phase 4 — Ollama & HF Hub** | **Ready** | Local **Ollama** (`Q8_0` GGUF, `3.06 GB`) | Standalone `forge-qwen2.5-coder-3b-q8_0.gguf` + [`deployment/Modelfile`](deployment/Modelfile), [`scripts/smoke_test_ollama.py`](scripts/smoke_test_ollama.py), and [`scripts/publish_to_huggingface.py`](scripts/publish_to_huggingface.py). |

---

## 2. Summary of Experimental Results So Far

### A. Phase 1 — Zero-Shot Baseline SLM Leaderboard (`180` Forge + `18` Executable Tasks)
| Model | Params | Composite (%) | Forge 6-Task (%) | Exec `pass@1` (%) | Unit-Test Pass (%) | Line Cov (%) | Vuln F1 (%) | TTFT (ms) | Throughput (tok/s) | Peak VRAM (MB) | Energy/Task (J) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-Coder-3B-Instruct`** | `3.09B` | **43.72** | 35.72 | **38.89** | **63.17** | **79.41** | 51.85 | 222.96 | 21.44 | 6,397 | 752.85 |
| `Phi-3.5-Mini-Instruct` | `3.82B` | 42.69 | 35.98 | **38.89** | 46.76 | 57.15 | **62.86** | 292.48 | 20.24 | 8,242 | 850.18 |
| `DeepSeek-Coder-1.3B-Instruct` | `1.35B` | 38.49 | **36.75** | 16.67 | 43.80 | 74.66 | 47.06 | **93.90** | **43.76** | **3,059** | **381.08** |

### B. Phase 2 — Domain Specialization via 4-Bit NF4 QLoRA (`Step 200` Best Checkpoint)
| Forge Agent Domain | Pre-FT Val Loss | Post-FT Val Loss | Pre-FT Perplexity | Post-FT Perplexity | Perplexity Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`code-analysis`** (`PrimeVul`) | `3.3138` | **`1.0648`** | `27.488` | **`2.900`** | **`-89.45%`** |
| **`documentation`** (`CodeSearchNet`) | `2.9458` | **`2.0841`** | `19.026` | **`8.038`** | **`-57.75%`** |
| **`devops`** (`NL2SH-ALFA`) | `1.7225` | **`1.1739`** | `5.598` | **`3.235`** | **`-42.22%`** |
| **`code-review`** (`GitHub Diff`) | `2.3593` | **`1.8866`** | `10.584` | **`6.597`** | **`-37.67%`** |
| **`debugging`** (`Unified Diff`) | `1.0509` | **`0.8564`** | `2.860` | **`2.355`** | **`-17.68%`** |
| **`test-generation`** (`TestGenEval`) | `0.9248` | **`0.8341`** | `2.521` | **`2.303`** | **`-8.67%`** |
| **Overall Stratified Validation** | `1.3008` | **`0.9759`** | `3.672` | **`2.654`** | **`-27.74%`** |

---

## 3. Repository Structure

```text
.
├── configs/
│   ├── benchmark_phase1.yaml               # Phase 1 Baseline SLM Benchmark config
│   └── finetuning_phase2.yaml              # Phase 2 Multi-Task QLoRA & GGUF export config
├── dataset/                                # Curated Forge datasets (manifest.json + train-v3.jsonl tracked)
├── data/
│   ├── README.md                           # Data lineage, balancing quotas & zero-leakage proofs
│   ├── benchmark/                          # 180 Forge test cases + 18 executable Python tasks
│   ├── finetuning/                         # Stratified validation split & SHA-256 manifest
│   └── kaggle_upload/                      # Deterministic Kaggle Dataset upload bundles
├── deployment/
│   ├── Modelfile                           # Ollama Q8_0 GGUF configuration (ChatML + stop tokens)
│   └── OLLAMA_DEPLOYMENT.md                # Local smoke test, HF Hub publishing & LangGraph integration
├── notebooks/
│   ├── 01_first_slm_benchmark.ipynb        # Phase 1 Kaggle T4 Zero-Shot Benchmark notebook
│   ├── 02_qlora_finetuning_qwen3b.ipynb    # Phase 2 Kaggle T4 4-bit NF4 QLoRA + GGUF export notebook
│   └── 03_post_ft_ablations_and_quantization.ipynb # Phase 3 Post-FT Benchmark & 5-Axis Ablation notebook
├── results/
│   ├── 01_first_benchmark/                 # Phase 1 tables, 300-DPI figures, predictions & report
│   ├── 02_qlora_finetuning/                # Phase 2 loss/perplexity tables, figures, adapter config & report
│   └── 03_post_ft_and_ablations/           # Phase 3 Post-FT leaderboard & 5 ablation study artifacts
├── scripts/
│   ├── build_benchmark_dataset.py          # Phase 1 deterministic benchmark builder
│   ├── build_finetuning_dataset.py         # Phase 2 balanced train-v3 builder (0% leakage verified)
│   ├── build_phase3_bundle.py              # Phase 3 self-contained Kaggle bundle packager
│   ├── smoke_test_ollama.py                # 6-agent local Ollama verification script
│   ├── publish_to_huggingface.py           # Automated LoRA + GGUF + Model Card uploader to HF Hub
│   └── validate_notebook.py                # AST & nbformat v4 validator for Kaggle notebooks
├── src/
│   ├── benchmark/
│   │   └── evaluators.py                   # Modular evaluation metrics suite (quality, security, AST, ROUGE)
│   └── optimization/
│       └── token_optimizer.py              # Prompt optimization & source-code context compression engine
└── tests/
    ├── test_benchmark_pipeline.py          # Phase 1 unit & simulation tests
    ├── test_finetuning_pipeline.py         # Phase 2 data balance, zero-leakage & notebook AST tests
    └── test_phase3_ablations_pipeline.py   # Phase 3 optimizer, bundle & 7-table simulation tests
```

---

## 4. Running Phase 3 (Post-Fine-Tuning Benchmark & 5-Axis Ablation Study on Kaggle)

1. **Kaggle Datasets**: Create a private Dataset named **`se-slm-phase3-bundle`** by uploading **`data/kaggle_upload/se_slm_phase3_eval_bundle.zip`** (`~108 MB`, self-contained bundle with `se_benchmark_v1.jsonl`, `se_executable_eval_v1.jsonl`, `se_composite_agentic_eval_v1.jsonl`, Phase 1 baseline tables, and Phase 2 Step-200 `lora_adapter/`).
2. **Kaggle Notebooks**: Import **`notebooks/03_post_ft_ablations_and_quantization.ipynb`**, set **Accelerator = `GPU T4 x2`**, **Internet = `ON`**, and attach **`se-slm-phase3-bundle`** in **Input**.
3. **Background Execution (Wi-Fi Safe!)**: Click **`Save Version` $\rightarrow$ `Save & Run All (Commit)`** (~50–65 minutes).
4. **Extract Outputs**: Download **`phase3_post_ft_and_ablations.zip`** from Kaggle Output and extract into **`results/03_post_ft_and_ablations/`**.

---

## 5. Local Ollama Verification & Hugging Face Hub Publishing

> Note: Large binary weights (`deployment/*.gguf` [3.06 GB] and `lora_adapter/*.safetensors` [114 MB]) are intentionally excluded from Git via [`.gitignore`](.gitignore) and distributed via **Hugging Face Hub**.

```powershell
# 1. Build local Ollama model from deployment/forge-qwen2.5-coder-3b-q8_0.gguf
Push-Location deployment
ollama create forge-se-3b -f Modelfile
Pop-Location

# 2. Run automated 6-agent smoke test against local Ollama API
python scripts/smoke_test_ollama.py --model forge-se-3b

# 3. Publish LoRA adapter + GGUF + Model Card to Hugging Face Hub for teammates
huggingface-cli login
python scripts/publish_to_huggingface.py --repo-id <YOUR_HF_USER_OR_ORG>/forge-qwen2.5-coder-3b

# 4. Run local engineering test suite (12 unit tests, < 15s, zero GPU required)
python -m unittest discover -s tests -v
```
