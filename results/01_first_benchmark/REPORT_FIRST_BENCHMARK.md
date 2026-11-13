# Phase 1 Experimental Report — Baseline Small Language Model (SLM) Benchmark

**Experiment ID**: `phase1_baseline_slm_benchmark_v1`  
**Execution Hardware**: `Tesla T4` (`14912 MB VRAM`, Compute Capability `7.5`, Precision `FP16`)  
**Software Stack**: `PyTorch 2.11.0+cu130` | `Transformers 5.20.2` | `CUDA 13.0`  
**Evaluation Corpus**: `180` stratified **Forge** test cases (`30/task × 6 SE domains`) + `18` sandboxed executable Python coding/testing tasks (`seed = 20261107`)

---

## 1. Overall SLM Leaderboard (All 16 Specification Metrics)

| Model | Params (B) | Composite Score (%) | Forge 6-Task Score (%) | Exec pass@1 (%) | Unit-Test Pass (%) | Line Coverage (%) | Vuln Detection F1 (%) | Compile/Syntax OK (%) | Maintainability Idx | Safe Code Rate (%) | Hallucination Rate (%) | TTFT (ms) | Latency (s) | Throughput (tok/s) | Peak VRAM (MB) | Avg In/Out Tokens | Energy/Task (J) | Cost / 1k Tasks ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-3B-Instruct | 3.09 | 43.72 | 35.72 | 38.89 | 63.17 | 79.41 | 51.85 | 57.69 | 75.18 | 100.00 | 21.67 | 222.96 | 11.43 | 21.44 | 6397.00 | 385 / 246 | 752.85 | 1.11 |
| Phi-3.5-Mini-Instruct (3.8B) | 3.82 | 42.69 | 35.98 | 38.89 | 46.76 | 57.15 | 62.86 | 46.15 | 83.08 | 100.00 | 30.56 | 292.48 | 12.88 | 20.24 | 8242.10 | 493 / 262 | 850.18 | 1.25 |
| DeepSeek-Coder-1.3B-Instruct | 1.35 | 38.49 | 36.75 | 16.67 | 43.80 | 74.66 | 47.06 | 71.79 | 77.33 | 100.00 | 18.89 | 93.90 | 5.78 | 43.76 | 3058.90 | 500 / 252 | 381.08 | 0.56 |

---

## 2. Per-Domain Quality Breakdown Across the 6 Forge Agents (%)

| Model | code-analysis | code-review | debugging | devops | documentation | test-generation |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-3B-Instruct | 44.74 | 34.80 | 19.91 | 49.14 | 29.72 | 36.04 |
| Phi-3.5-Mini-Instruct (3.8B) | 44.76 | 34.59 | 16.62 | 48.48 | 29.40 | 42.06 |
| DeepSeek-Coder-1.3B-Instruct | 32.23 | 36.76 | 27.61 | 41.90 | 30.09 | 51.91 |

---

## 3. Security Vulnerability Detection (`PrimeVul`) & Sandboxed Executable Python Suite

| Model | Vuln Precision (%) | Vuln Recall (%) | Vuln F1 (%) | Vuln Specificity (%) | CWE Exact Match (%) | TP / FP / TN / FN | CodeGen pass@1 (%) | BugFix pass@1 (%) | TestGen PassRate (%) | Exec Line Coverage (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-3B-Instruct | 58.33 | 46.67 | 51.85 | 66.67 | 0.00 | 7/5/10/8 | 50.00 | 66.67 | 28.97 | 79.41 |
| Phi-3.5-Mini-Instruct (3.8B) | 55.00 | 73.33 | 62.86 | 40.00 | 0.00 | 11/9/6/4 | 50.00 | 66.67 | 0.00 | 57.15 |
| DeepSeek-Coder-1.3B-Instruct | 42.11 | 53.33 | 47.06 | 26.67 | 0.00 | 8/11/4/7 | 33.33 | 16.67 | 13.33 | 74.66 |

---

## 4. Hardware Telemetry, Latency Percentiles, Memory, Energy & Cloud Cost

| Model | Weights VRAM (MB) | Peak VRAM (MB) | CPU RAM (MB) | TTFT Mean ± Std (ms) | TTFT P50 / P95 (ms) | Latency Mean ± Std (s) | Latency P50 / P95 (s) | Throughput (tok/s) | Avg Input Tokens | Avg Output Tokens | Energy / Task (J) | Total Energy (Wh) | Cost / 1k Tasks ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-Coder-3B-Instruct | 5886.00 | 6397.00 | 1815.20 | 223.0 ± 224.2 | 103.1 / 698.0 | 11.43 ± 5.72 | 10.10 / 21.72 | 21.44 | 385.30 | 245.70 | 752.85 | 41.41 | 1.11 |
| Phi-3.5-Mini-Instruct (3.8B) | 13183.20 | 8242.10 | 2540.50 | 292.5 ± 259.7 | 185.9 / 804.7 | 12.88 ± 5.13 | 11.20 / 21.76 | 20.24 | 493.40 | 262.00 | 850.18 | 46.76 | 1.25 |
| DeepSeek-Coder-1.3B-Instruct | 9865.50 | 3058.90 | 2549.00 | 93.9 ± 91.6 | 42.9 / 298.2 | 5.77 ± 2.40 | 5.13 / 10.29 | 43.76 | 500.10 | 252.10 | 381.08 | 20.96 | 0.56 |

---

## 5. Visual Analysis Artifacts (`figures/`)

1. ![Radar Capabilities](figures/01_radar_se_capabilities.png)
2. ![Pareto Quality vs Throughput](figures/02_pareto_quality_vs_throughput_vram.png)
3. ![Domain Heatmap & Executable KPIs](figures/03_domain_heatmap_and_executable_kpis.png)
4. ![TTFT & Latency Distributions](figures/04_ttft_and_latency_distributions.png)
5. ![VRAM, Tokens & GPU Energy](figures/05_memory_tokens_and_energy_profile.png)

---

## 6. Engineering Conclusion & Phase 2 Fine-Tuning Transition

- **Top Baseline Model**: **Qwen2.5-Coder-3B-Instruct** achieved the highest holistic Composite Software Engineering Score (**43.72%**).
- **Phase 2 Transition**: Based on code specialization, multi-task generalization across the 6 Forge domains, and low-resource local inference compatibility with **Ollama (`GGUF Q4_K_M`, ~1.9 GB)**, **`Qwen/Qwen2.5-Coder-3B-Instruct`** is established as our primary baseline for **Phase 2 Unsloth QLoRA Fine-Tuning** on the curated `train-v3.jsonl` splits.
