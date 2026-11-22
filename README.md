# Efficient Small Language Models (SLMs) for Software Engineering, Testing & DevOps

> **Repository Role**: Dedicated **LLM Research, Benchmarking, Parameter-Efficient Fine-Tuning (PEFT/QLoRA) & Performance Optimization** repository within our Software Engineering AI Platform organization.

---

## 1. Engineering Scope & Scientific Objective

This repository implements the experimental and model-engineering backbone for **Forge**, a multi-agent AI Software Engineering assistant spanning **6 specialized domains**:
1. **`code-analysis`** — Security vulnerability & CWE weakness detection (`PrimeVul`).
2. **`code-review`** — Actionable pull-request diff review (`GitHub CodeReview`).
3. **`debugging`** — Failure root-cause diagnosis & minimal unified diff patch generation.
4. **`devops`** — Natural language to safe, syntactically valid shell/DevOps commands (`NL2SH-ALFA`).
5. **`documentation`** — Grounded developer documentation without hallucinated APIs (`CodeSearchNet`).
6. **`test-generation`** — Unit, edge-case, and regression test generation (`TestGenEval`).

Our research methodology follows a strict, reproducible **4-Stage ML Engineering Pipeline**:

| Stage | Status | Execution Environment | Objective & Artifacts |
| :--- | :---: | :--- | :--- |
| **Phase 1 — First SLM Benchmark** | **Completed** | Kaggle `Tesla T4` (`FP16`, `SDPA`) | **Winner: `Qwen2.5-Coder-3B-Instruct` (`43.72%` Composite, `63.17%` Unit-Test Pass, `6.40 GB` Peak VRAM)**. Full artifacts in [`results/01_first_benchmark/`](results/01_first_benchmark/REPORT_FIRST_BENCHMARK.md). |
| **Phase 2 — QLoRA Fine-Tuning** | **Ready** | Kaggle `GPU T4 x2` (`QLoRA r=16`) | Multi-task PEFT specialization on balanced `train-v3.jsonl` (`14,728` rows, 100% `PrimeVul` vulnerable CWEs retained) + LoRA adapter & standalone Ollama GGUF (`Q4_K_M`) export via [`notebooks/02_qlora_finetuning_qwen3b.ipynb`](notebooks/02_qlora_finetuning_qwen3b.ipynb). |
| **Phase 3 — Post-FT & Ablations** | Planned | Kaggle `GPU T4 x2` | `Base vs Fine-Tuned`, `FP16 vs INT8 vs INT4`, `Standard vs Optimized Prompt`, `Full vs Reduced Context`. |
| **Phase 4 — Local Deployment** | Ready (`Modelfile`) | Local **Ollama** (`Q4_K_M`) | Low-latency OpenAI-compatible serving via [`deployment/Modelfile`](deployment/Modelfile) for LangGraph & FastAPI. |

---

## 2. Repository Structure

```text
.
├── configs/
│   └── benchmark_phase1.yaml               # Declarative configuration for Phase 1 SLM Benchmark
├── dataset/                                # Curated Forge datasets (manifest.json + train-v3.jsonl tracked)
├── data/
│   ├── README.md                           # Data lineage, schema & SHA-256 checksums
│   ├── benchmark/
│   │   ├── se_benchmark_v1.jsonl           # 180 stratified Forge test samples (30/task, seed=20261107)
│   │   ├── se_executable_eval_v1.jsonl     # 18 executable Python coding & unit-test tasks (real pass@1 & coverage)
│   │   └── benchmark_manifest.json         # Statistical summary & integrity hashes
│   └── kaggle_upload/
│       └── se_slm_benchmark_bundle.zip     # Single-file bundle to upload as a Kaggle Dataset
├── notebooks/
│   └── 01_first_slm_benchmark.ipynb        # Self-contained, zero-error Kaggle GPU T4 benchmark notebook
├── results/
│   └── 01_first_benchmark/                 # Extracted tables (.csv/.md), 300-DPI figures (.png) & logs
├── scripts/
│   ├── build_benchmark_dataset.py          # Streaming deterministic benchmark builder (0 GPU/RAM overhead)
│   └── validate_notebook.py                # AST, JSON & cell-structure validator for Kaggle notebooks
├── src/
│   └── benchmark/
│       └── evaluators.py                   # Modular evaluation metrics suite (quality, security, AST, ROUGE)
└── tests/
    └── test_benchmark_pipeline.py          # Automated local verification suite
```

---

## 3. Running Phase 1 (First SLM Benchmarking on Kaggle)

> **Zero Local Compute Requirement**: No LLM is ever loaded on your local machine during benchmarking. All GPU inference and hardware telemetry (`VRAM`, `TTFT`, `tokens/s`, `NVML GPU Energy in Joules`) run natively on Kaggle's cloud **NVIDIA Tesla T4**.

### Step 1 — Upload the Benchmark Bundle to Kaggle Datasets (Once, ~15 seconds)
1. Open [Kaggle Datasets](https://www.kaggle.com/datasets) $\rightarrow$ click **+ New Dataset**.
2. Drag and drop **`data/kaggle_upload/se_slm_benchmark_bundle.zip`** (contains `se_benchmark_v1.jsonl`, `se_executable_eval_v1.jsonl`, and `benchmark_manifest.json`).
3. Title it `se-slm-benchmark-v1` (Private) and click **Create**.

### Step 2 — Run `notebooks/01_first_slm_benchmark.ipynb` on Kaggle
1. On Kaggle, click **+ New Notebook** $\rightarrow$ **File $\rightarrow$ Import Notebook** $\rightarrow$ select **`notebooks/01_first_slm_benchmark.ipynb`**.
2. In the right sidebar (**Notebook Options**):
   - **Accelerator**: Select **`GPU T4 x2`** *(Important: choose T4, NOT P100, for native Turing Tensor Core FP16 & Unsloth compatibility)*.
   - **Internet**: Toggle **ON** *(required to pull open weights from Hugging Face Hub)*.
   - **Input**: Click **+ Add Input** and attach your **`se-slm-benchmark-v1`** dataset *(the notebook automatically discovers its path under `/kaggle/input/`)*.
3. Click **Save Version $\rightarrow$ Save & Run All (Commit)** (or **Run All** interactively). Runtime is **~25–32 minutes** for all 3 models.

### Step 3 — Download & Commit Results (Done)
Extracted and committed inside **`results/01_first_benchmark/`** — see [`REPORT_FIRST_BENCHMARK.md`](results/01_first_benchmark/REPORT_FIRST_BENCHMARK.md).

---

## 4. Running Phase 2 (Multi-Task QLoRA Fine-Tuning & Ollama GGUF Export on Kaggle)

### Step 1 — Upload the `train-v3` Fine-Tuning Bundle to Kaggle Datasets (~5 seconds)
1. Open [Kaggle Datasets](https://www.kaggle.com/datasets) $\rightarrow$ **+ New Dataset**.
2. Drag and drop **`data/kaggle_upload/se_slm_finetuning_v3_bundle.zip`** (containing `se_train_v3_balanced.jsonl` [`14,728` balanced samples], `se_val_v3_stratified.jsonl` [`240` samples], and `finetuning_manifest.json` with cryptographic 0% benchmark leakage proof).
3. Title it **`se-slm-finetuning-v3`** (Private) and click **Create**.

### Step 2 — Run `notebooks/02_qlora_finetuning_qwen3b.ipynb` on Kaggle
1. Import **`notebooks/02_qlora_finetuning_qwen3b.ipynb`** into a new Kaggle Notebook.
2. Right sidebar: **Accelerator = `GPU T4 x2`**, **Internet = `ON`**, **+ Add Input = `se-slm-finetuning-v3`**.
3. Click **Save Version $\rightarrow$ Save & Run All (Commit)** (~1h50–2h15).

### Step 3 — Download Phase 2 Outputs
From Kaggle's **Output** tab (`/kaggle/working/`), download:
1. **`phase2_finetuning_results.zip`** (~115 MB) $\rightarrow$ extract into **`results/02_qlora_finetuning/`** (contains `lora_adapter/` for Phase 3 Post-Benchmark & Ablations, 4 tables, 4 `300-DPI` figures, and `REPORT_PHASE2_FINETUNING.md`).
2. **`forge-qwen2.5-coder-3b-q4_k_m.gguf`** (~1.93 GB) $\rightarrow$ place inside **`deployment/`** and run `ollama create forge-se-3b -f Modelfile`!

---

## 5. Local Engineering Verification

Run the local verification suite (executes in < 2 seconds on any laptop without GPU):

```bash
python scripts/build_benchmark_dataset.py
python scripts/validate_notebook.py notebooks/01_first_slm_benchmark.ipynb
python -m unittest discover -s tests -v
```
