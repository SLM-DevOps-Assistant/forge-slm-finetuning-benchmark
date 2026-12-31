# Efficient Small Language Models (SLMs) for Intelligent Software Engineering, Testing & DevOps

> **Full Experimental & Model-Engineering Report (`README.md`)**  
> **Repository Scope**: SLM Benchmarking, Parameter-Efficient Fine-Tuning (4-bit NF4 QLoRA), Post-Training Quantization, Token/Context Optimization, Multi-Agent Workflow Ablations, and Local **Ollama** / **Hugging Face Hub** Deployment for the **Forge** AI Software Engineering Platform.

---

## 1. Executive Summary & Core Research Findings

This repository investigates a central research question in modern AI-assisted Software Engineering:
> *Can a compact **Small Language Model (`~3B` parameters)**, specialized via **Parameter-Efficient Fine-Tuning (QLoRA)** and paired with **Quantization, Prompt/Context Token Optimization, and Multi-Agent Specialization**, deliver high-utility Software Engineering & DevOps capabilities under strict low-resource hardware constraints?*

Across **3 reproducible experimental phases** executed on **NVIDIA Tesla T4 (`15 GB VRAM`, Turing `sm_75`)**, our empirical study establishes five key conclusions:

1. **Baseline SLM Selection (Phase 1)**: Among three open compact SLMs evaluated zero-shot across `198` tasks (`180` multi-domain **Forge** benchmarks + `18` sandboxed executable Python tasks), **`Qwen/Qwen2.5-Coder-3B-Instruct`** achieved the highest holistic Composite Score (**`43.72%`**, **`63.17%`** unit-test pass rate, **`79.41%`** line coverage) while consuming **`22.4%` less Peak VRAM (`6.25 GB` vs `8.05 GB`)** than `Phi-3.5-Mini-Instruct (3.8B)`.
2. **Multi-Task QLoRA Specialization (Phase 2)**: Fine-tuning **only `1.73%` (`29.93M`)** of parameters via **4-bit NF4 Double-Quant QLoRA (`r=16, alpha=32`)** with **Response-Only Loss Masking** on `14,728` temperature-balanced `train-v3` samples (`51.26%` VRAM savings vs Full FT) reduced overall validation perplexity by **`-27.74%`** (`3.672 -> 2.654`) at the optimal early-stopping checkpoint (`Step 200`), including a **`-89.45%` perplexity drop on `code-analysis` (`PrimeVul` CWE detection)**, **`-57.75%` on `documentation`**, and **`-42.22%` on `devops`**.
3. **Post-Fine-Tuning Gains & Output Conciseness (Phase 3 — Study 1)**: On the held-out `180`-sample Forge test suite (`0%` cryptographic overlap with train/val), **`Forge-Qwen2.5-Coder-3B`** improved the 6-Domain Forge Score from **`35.72%` $\rightarrow$ `50.31%` (`+14.59 pp` / `+40.8%` relative gain)**, outperforming all three base SLMs on **every single domain** (`debugging +33.43 pp`, `test-generation +18.90 pp`, `code-analysis +11.81 pp`, `devops +10.18 pp`), while slashing generated output tokens by **`-55.3%` (`246 -> 110`)**, end-to-end latency by **`-56.5%` (`11.43s -> 4.97s`)**, GPU energy & cost by **`-56.4%` (`752.9 J -> 328.1 J/task`)**, and structural hallucinations by **`-69.2%` (`21.67% -> 6.67%`)**.
4. **Quantization, Token Optimization & Systems Efficiency (Phase 3 — Studies 2, 3, 4, 5A)**:
   - **`INT4 NF4 Double-Quant`** retained **100% of FP16 task quality** (`45.31%` vs `44.36%`), whereas naive `FP4` degraded severely (`18.17%`), validating **`NF4`** (GPU) and **`GGUF Q8_0` (`3.06 GB`, `-50.4%` disk size)** for local **Ollama** serving.
   - **Compact Schema Prompting** reduced total tokens by **`-13.85%`** and latency/energy by **`-38%`** with **`99.8%` quality retention**.
   - **Source-Code Context Compression** reduced input tokens by **`-16.24%`**, accelerated **`TTFT` by `+14.49%`**, and **boosted task accuracy by `+1.09 pp` (`48.94% -> 50.03%`)**.
   - **`KV Cache`** delivered a **`4.43×` throughput speedup** (`12.1×` lower latency), **`SDPA` attention** saved **`-48.2%` Peak VRAM** over eager attention (`12.08 GB -> 6.26 GB`), and **`Batch=4`** increased system throughput by **`+82.0%`** (`36.23 tok/s`).
5. **Multi-Agent Orchestration Synergy (Phase 3 — Study 5B)**: Decomposing composite Software Engineering tasks across a **3-Agent Specialized Forge Pipeline (`Analyzer -> Debugger -> Test-Generator`)** instead of a single monolithic prompt multiplied end-to-end bug/security fix **`pass@1` by `2.67×` (`25.00%` $\rightarrow$ `66.67%`)** and increased assertion pass rate from **`46.53%` $\rightarrow$ `90.00%`**, proving why domain-specialized SLMs and **LangGraph** multi-agent workflows are deeply complementary.

---

## 2. End-to-End Experimental Architecture

```mermaid
flowchart LR
    D["Curated Forge v3 Datasets<br/>6 SE Domains (21,132 train-v3)<br/>0% Benchmark Leakage Verified"] --> P1
    P1["Phase 1: Zero-Shot Benchmark<br/>Qwen2.5-Coder-3B vs Phi-3.5-Mini<br/>vs DeepSeek-Coder-1.3B (198 Tasks)"] --> P2
    P2["Phase 2: 4-Bit NF4 QLoRA<br/>r=16, alpha=32, Response-Only Loss<br/>14,728 Balanced Samples (Step 200 Best)"] --> P3
    P3["Phase 3: Post-FT & 5 Ablations<br/>Quantization + Prompt/Context Opt<br/>+ KV/SDPA/Batch + Single vs Multi-Agent"] --> P4
    P4["Phase 4: Production Handoff<br/>GGUF Q8_0 (Ollama) + HF Hub<br/>+ LLMOps JSON Telemetry"]
```

---

## 3. Dataset Engineering, Balancing & Security Hygiene

All experiments cover the **6 specialized Forge Software Engineering agents**, with strict cryptographic SHA-256 verification ensuring **0% prompt overlap** between training, validation, and the held-out `180`-sample benchmark test suite ([`data/README.md`](data/README.md)):

| Forge Agent (`task`) | Upstream Corpus | Raw `train-v3` | Phase 2 Balanced Mixture | Stratified Val | Held-Out Test Benchmark |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`code-analysis`** | `PrimeVul` (C/C++ CWE Detection) | `3,634` (`35%` vuln) | **`2,540`** (`50%` vuln / `50%` safe) | `40` (`20/20`) | `30` (`15` vuln / `15` safe) |
| **`code-review`** | `GitHub CodeReview` (PR Diffs) | `6,000` | **`3,000`** | `40` | `30` |
| **`debugging`** | GitHub Issues $\rightarrow$ Unified Diffs | `437` | **`1,748`** (`4×` upsampled) | `40` | `30` |
| **`devops`** | `NL2SH-ALFA` (NL $\rightarrow$ Safe Bash) | `6,000` | **`3,000`** | `40` | `30` |
| **`documentation`** | `CodeSearchNet` (Python Docs) | `4,701` | **`3,000`** | `40` | `30` |
| **`test-generation`** | `TestGenEval` (`pytest` Suites) | `360` | **`1,440`** (`4×` upsampled) | `40` | `30` |
| **TOTAL** | **6 SE Domains + Regex Secret Audit** | **`21,132`** | **`14,728` (`0` secrets)** | **`240`** | **`180` + `18` Exec + `12` Agentic** |

---

## 4. Detailed Experimental Results

### 4.1 Phase 1 & Phase 3 — Base SLMs vs QLoRA Fine-Tuned Forge (All 16 Metrics)

Full reports: [`results/01_first_benchmark/REPORT_FIRST_BENCHMARK.md`](results/01_first_benchmark/REPORT_FIRST_BENCHMARK.md) & [`results/03_post_ft_and_ablations/REPORT_PHASE3_ABLATIONS.md`](results/03_post_ft_and_ablations/REPORT_PHASE3_ABLATIONS.md).

| Model | Params | Forge 6-Task (%) | Compile / Syntax OK (%) | Maintainability Idx | Safe Code (%) | Hallucination (%) | TTFT (ms) | Latency (s) | Throughput (tok/s) | Peak VRAM (MB) | Avg In/Out Tokens | Energy / Task (J) | Cost / 1k ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Forge-Qwen2.5-Coder-3B (Fine-Tuned)`** | `3.09B` | **`50.31`** | **`79.49`** | **`82.12`** | **`100.0`** | **`6.67`** | `209.85` | **`4.97`** | `21.24` | `6,397` | **`385 / 110`** | **`328.10`** | **`0.48`** |
| `Qwen2.5-Coder-3B-Instruct (Base)` | `3.09B` | `35.72` | `57.69` | `75.18` | `100.0` | `21.67` | `222.96` | `11.43` | `21.44` | `6,397` | `385 / 246` | `752.85` | `1.11` |
| `Phi-3.5-Mini-Instruct (Base)` | `3.82B` | `35.98` | `46.15` | `83.08` | `100.0` | `30.56` | `292.48` | `12.88` | `20.24` | `8,242` | `493 / 262` | `850.18` | `1.25` |
| `DeepSeek-Coder-1.3B-Instruct (Base)` | `1.35B` | `36.75` | `71.79` | `77.33` | `100.0` | `18.89` | **`93.90`** | `5.78` | **`43.76`** | **`3,059`** | `500 / 252` | `381.08` | `0.56` |

#### Per-Domain Progression (`Base Qwen2.5-Coder-3B` $\rightarrow$ `Fine-Tuned Forge`)
| Domain (`task`) | Base Score (%) | Fine-Tuned Score (%) | Score Gain | Base Out Tokens | Fine-Tuned Out Tokens | Base Latency (s) | Fine-Tuned Latency (s) | Val Perplexity Reduction (Phase 2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`debugging`** | `19.91` | **`53.34`** | **`+33.43 pp`** | `352.0` | **`232.9`** | `16.35` | **`10.58`** | `-17.68%` |
| **`test-generation`** | `36.04` | **`54.94`** | **`+18.90 pp`** | `448.0` | **`312.0`** | `21.43` | **`14.09`** | `-8.67%` |
| **`code-analysis`** | `44.74` | **`56.55`** | **`+11.81 pp`** | `189.2` | **`25.8`** | `9.01` | **`1.41`** | **`-89.45%`** (`27.49 -> 2.90`) |
| **`devops`** | `49.14` | **`59.32`** | **`+10.18 pp`** | `96.3` | **`18.0`** | `4.32` | **`0.78`** | **`-42.22%`** (`5.60 -> 3.23`) |
| **`code-review`** | `34.80` | **`43.37`** | **`+8.57 pp`** | `222.3` | **`20.9`** | `10.03` | **`0.98`** | **`-37.67%`** (`10.58 -> 6.60`) |
| **`documentation`** | `29.72` | **`34.33`** | **`+4.61 pp`** | `192.0` | **`13.4`** | `8.75` | **`0.63`** | **`-57.75%`** (`19.03 -> 8.04`) |

![Radar Base vs Fine-Tuned](results/03_post_ft_and_ablations/figures/01_radar_base_vs_finetuned.png)
![Per-Task Gain & Conciseness](results/03_post_ft_and_ablations/figures/02_per_task_gain_and_conciseness.png)

---

### 4.2 Phase 2 — QLoRA Convergence & Early-Stopping Analysis

Full report: [`results/02_qlora_finetuning/REPORT_PHASE2_FINETUNING.md`](results/02_qlora_finetuning/REPORT_PHASE2_FINETUNING.md).

- **Configuration**: 4-bit NF4 Double-Quant QLoRA (`r=16, lora_alpha=32, dropout=0.05`) across all 7 attention & MLP projections (`q, k, v, o, gate, up, down_proj`), training `29,933,568` parameters (`1.73%`), effective batch size `16`, cosine schedule (`lr=2e-4`), **Response-Only Loss Masking** (`labels = -100` on prompts).
- **Convergence Insight**: Validation loss dropped sharply from **`1.3008` (`Step 0`) $\rightarrow$ `0.9759` (`Step 200`, `3,200` samples)**, after which repeated exposure to upsampled domains induced mild overfitting (`1.0309` at `Step 921`). Automatic best-checkpoint restoration selected `Step 200` for all downstream exports.

![QLoRA Loss Curve](results/02_qlora_finetuning/figures/01_training_and_validation_loss_curve.png)
![Perplexity Reduction](results/02_qlora_finetuning/figures/02_perplexity_before_vs_after_by_task.png)

---

### 4.3 Phase 3 — Summary of the 4 Optimization & Agentic Ablation Studies

#### A. Quantization (`FP16` vs `INT4 NF4 Double-Quant` vs `FP4` + `GGUF Q8_0`)
- **`INT4 NF4 Double-Quant`** preserved **100% of accuracy** (`45.31%` Composite vs `44.36%` FP16; `44.44%` Vuln F1 vs `33.33%` FP16; identical `22.22%` `pass@1`), whereas non-normal-float `FP4` degraded severely (`18.17%`). For local **Ollama** serving on CPU/GPU laptops, we export **`GGUF Q8_0` (`3.06 GB`, `-50.4%` vs `6.17 GB` FP16)** for near-lossless local inference.

#### B. Prompt Optimization (`Standard Verbose` vs `Forge Aligned` vs `Token-Optimized Compact`)
| Prompting Strategy | Forge 6-Task Score (%) | Avg In / Out Tokens | Total Token Savings | Mean Latency (s) | Energy / Task (J) | Cost / 1k ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Standard Verbose Prompt` | `48.94` | `396.1 / 136.1` | `0.00%` | `8.47` | `541.26` | `0.82` |
| `Forge Domain-Aligned Prompt` | `48.94` | `378.2 / 119.4` | **`-6.50%`** | `7.60` | `474.04` | `0.74` |
| **`Token-Optimized Compact Prompt`** | **`48.84`** (`99.8%` retained) | **`375.1 / 83.4`** | **`-13.85%`** (`-38.7%` out) | **`5.27`** (`-37.8%`) | **`332.54`** (`-38.6%`) | **`0.51`** |

#### C. Context Compression (`Full Context` vs `Reduced Context` via [`token_optimizer.py`](src/optimization/token_optimizer.py))
| Context Regime | Avg Input Tokens | Input Reduction | Mean TTFT (ms) | TTFT Speedup | Forge 6-Task Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Full Unpruned Context` | `378.2` | `0.00%` | `250.23` | `0.00%` | `48.94` |
| **`Reduced Context (Pruned)`** | **`316.8`** | **`-16.24%`** | **`213.96`** | **`+14.49%`** | **`50.03` (`+1.09 pp`)** |

![Prompt & Context Optimization](results/03_post_ft_and_ablations/figures/04_prompt_and_context_optimization.png)

#### D. Systems Optimization (`KV Cache`, `SDPA Attention`, `Batching`) & `Single-Agent vs Multi-Agent`
- **`KV Cache ON vs OFF`**: **`4.43×` higher throughput** (`4.42 -> 19.59 tok/s`) and **`12.1×` lower latency** (`18.25s -> 1.51s`).
- **`SDPA` vs `Eager` Attention**: **`-48.2%` Peak GPU VRAM** (`12,084.5 MB -> 6,263.6 MB`).
- **Batched Inference (`Batch=1 -> 4`)**: **`+82.0%` aggregate system throughput** (`19.91 -> 36.23 tok/s`).
- **`Single-Agent Monolithic` vs `3-Agent Specialized Forge Workflow` (`12` Composite Scenarios)**:

| Architecture | Composite Workflow Score | Bug/Security Fix `pass@1` | Assertion Pass Rate | Latency (s) |
| :--- | :---: | :---: | :---: | :---: |
| `Single-Agent Monolithic Call` | `14.17%` | `25.00%` | `46.53%` | `13.56` |
| **`3-Agent Specialized Forge Pipeline`** | **`34.44%` (`2.43×`)** | **`66.67%` (`2.67×`)** | **`90.00%` (`1.93×`)** | `23.03` |

![KV Cache & Batching](results/03_post_ft_and_ablations/figures/05_kv_cache_attention_and_batching.png)
![Single vs Multi-Agent Workflow](results/03_post_ft_and_ablations/figures/06_single_vs_multi_agent_workflow.png)

---

## 5. Repository Structure

```text
.
├── configs/                                # Declarative YAML experiment specifications (Phases 1, 2, 3)
├── dataset/                                # Curated Forge v3 datasets (manifest.json + train-v3.jsonl)
├── data/                                   # Deterministic benchmark suites, SHA-256 manifests & lineage
├── deployment/
│   ├── Modelfile                           # Local Ollama Q8_0 GGUF config (ChatML + stop tokens)
│   └── OLLAMA_DEPLOYMENT.md                # Local smoke test, HF Hub publishing & LangGraph integration
├── notebooks/
│   ├── 01_first_slm_benchmark.ipynb        # Phase 1 Zero-Shot SLM Benchmark (Kaggle T4)
│   ├── 02_qlora_finetuning_qwen3b.ipynb    # Phase 2 4-Bit NF4 QLoRA + GGUF Export (Kaggle T4)
│   └── 03_post_ft_ablations_and_quantization.ipynb # Phase 3 Post-FT & 5-Axis Ablations (Kaggle T4)
├── results/
│   ├── 01_first_benchmark/                 # Phase 1 tables, 5x 300-DPI figures, predictions & report
│   ├── 02_qlora_finetuning/                # Phase 2 loss/perplexity tables, 4x figures, adapter & report
│   ├── 03_post_ft_and_ablations/           # Phase 3 7x ablation tables, 6x figures, predictions & report
│   └── llmops_dashboard_payload.json       # Unified JSON metrics feed for the React/FastAPI LLMOps UI
├── scripts/                                # Dataset builders, Ollama smoke test, HF uploader, LLMOps exporter
├── src/
│   ├── benchmark/evaluators.py             # Domain, static-analysis, security & Python sandbox evaluators
│   └── optimization/token_optimizer.py     # Reusable prompt compression & code-context pruning module
└── tests/                                  # 16 automated unit & notebook simulation verification tests
```

---

## 6. Deployment, Hugging Face Hub & Reproducibility Commands

```powershell
# 1. Run full local verification suite (16 automated unit tests, < 16s, zero GPU needed)
python -m unittest discover -s tests -v

# 2. Local Ollama deployment & 3-agent smoke test (requires deployment/forge-qwen2.5-coder-3b-q8_0.gguf)
Push-Location deployment; ollama create forge-se-3b -f Modelfile; Pop-Location
python scripts/smoke_test_ollama.py --model forge-se-3b

# 3. Publish LoRA adapter + Q8_0 GGUF + Model Card to Hugging Face Hub for LangGraph/FastAPI teammates
huggingface-cli login
python scripts/publish_to_huggingface.py --repo-id <YOUR_HF_ORG_OR_USER>/forge-qwen2.5-coder-3b

# 4. Refresh unified LLMOps JSON payload for the React/FastAPI monitoring dashboard
python scripts/export_llmops_metrics_json.py
```
