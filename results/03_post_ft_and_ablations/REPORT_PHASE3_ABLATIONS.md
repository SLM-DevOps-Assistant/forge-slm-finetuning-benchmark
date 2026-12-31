# Phase 3 Experimental Report — Post-Fine-Tuning Evaluation & 5-Axis Ablation Study

**Experiment ID**: `phase3_post_ft_benchmark_and_ablations_v1`  
**Evaluated Checkpoint**: `Forge-Qwen2.5-Coder-3B` (QLoRA `r=16, alpha=32`, Step-200 Best Checkpoint)  
**Hardware**: `Tesla T4` (`14912 MB VRAM`, Compute Capability `7.5`)  

---

## 1. Base SLMs vs Fine-Tuned Forge Qwen2.5-Coder-3B (All 16 Specification Metrics)

| Model | Params (B) | Composite Score (%) | Forge 6-Task Score (%) | Exec pass@1 (%) | Unit-Test Pass (%) | Line Coverage (%) | Vuln Detection F1 (%) | Compile/Syntax OK (%) | Maintainability Idx | Safe Code Rate (%) | Hallucination Rate (%) | TTFT (ms) | Latency (s) | Throughput (tok/s) | Peak VRAM (MB) | Avg In/Out Tokens | Energy/Task (J) | Cost / 1k Tasks ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forge-Qwen2.5-Coder-3B (QLoRA Fine-Tuned) | 3.09 | 41.29 | 50.31 | 22.22 | 43.80 | 58.29 | 12.50 | 79.49 | 82.12 | 100.00 | 6.67 | 209.85 | 4.97 | 21.24 | 6397.00 | 385 / 110 | 328.10 | 0.48 |
| Qwen2.5-Coder-3B-Instruct | 3.09 | 43.72 | 35.72 | 38.89 | 63.17 | 79.41 | 51.85 | 57.69 | 75.18 | 100.00 | 21.67 | 222.96 | 11.43 | 21.44 | 6397.00 | 385 / 246 | 752.85 | 1.11 |
| Phi-3.5-Mini-Instruct (3.8B) | 3.82 | 42.69 | 35.98 | 38.89 | 46.76 | 57.15 | 62.86 | 46.15 | 83.08 | 100.00 | 30.56 | 292.48 | 12.88 | 20.24 | 8242.10 | 493 / 262 | 850.18 | 1.25 |
| DeepSeek-Coder-1.3B-Instruct | 1.35 | 38.49 | 36.75 | 16.67 | 43.80 | 74.66 | 47.06 | 71.79 | 77.33 | 100.00 | 18.89 | 93.90 | 5.78 | 43.76 | 3058.90 | 500 / 252 | 381.08 | 0.56 |

---

## 2. Per-Domain Quality & Output Conciseness: Base Qwen-3B vs Fine-Tuned Forge

| Task | Base Qwen-3B Score (%) | Fine-Tuned Forge Score (%) | Score Delta (pp) | Base Avg Out Tokens | Fine-Tuned Avg Out Tokens | Base Latency (s) | Fine-Tuned Latency (s) | Fine-Tuned Energy (J) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code-analysis | 44.74 | 56.55 | +11.81 | 189.20 | 25.80 | 9.01 | 1.41 | 95.70 |
| code-review | 34.80 | 43.37 | +8.57 | 222.30 | 20.90 | 10.03 | 0.98 | 65.40 |
| debugging | 19.91 | 53.34 | +33.43 | 352.00 | 232.90 | 16.35 | 10.58 | 696.60 |
| devops | 49.14 | 59.32 | +10.18 | 96.30 | 18.00 | 4.32 | 0.78 | 51.90 |
| documentation | 29.72 | 34.33 | +4.61 | 192.00 | 13.40 | 8.75 | 0.63 | 41.80 |
| test-generation | 36.04 | 54.94 | +18.90 | 448.00 | 312.00 | 21.43 | 14.09 | 927.50 |

---

## 3. Ablation Study A — Post-Training Quantization (`FP16 vs INT8 vs INT4 NF4`)

| Precision | Backend | Weights VRAM (MB) | Peak VRAM (MB) | VRAM Savings (%) | Composite Score (%) | Forge 6-Task (%) | Exec pass@1 (%) | Vuln F1 (%) | TTFT (ms) | Latency (s) | Throughput (tok/s) | Energy/Task (J) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | FP16 (sdpa) | 5886.00 | 6263.60 | 0.00 | 44.36 | 50.89 | 22.22 | 33.33 | 170.54 | 5.55 | 21.59 | 366.82 |
| INT8 | BitsAndBytes FP4 (INT8-fallback) | 13863.60 | 14232.10 | -135.54 | 18.17 | 23.37 | 11.11 | 0.00 | 223.49 | 4.28 | 11.97 | 265.95 |
| INT4 | BitsAndBytes INT4 NF4 Double-Quant (sdpa) | 13740.60 | 14109.10 | -133.45 | 45.31 | 48.94 | 22.22 | 44.44 | 221.45 | 8.19 | 15.30 | 494.15 |

---

## 4. Ablation Study B — Prompt Engineering & Token Reduction (`Standard vs Forge vs Compact`)

| Prompting Strategy | Forge 6-Task Score (%) | Avg Input Tokens | Avg Output Tokens | Avg Total Tokens | Total Token Savings (%) | Mean Latency (s) | Energy/Task (J) | Cost / 1k Tasks ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard Verbose Prompt | 48.94 | 396.10 | 136.10 | 532.20 | -0.00 | 8.47 | 541.26 | 0.82 |
| Forge Domain-Aligned Prompt | 48.94 | 378.20 | 119.40 | 497.60 | 6.50 | 7.60 | 474.04 | 0.74 |
| Token-Optimized Compact Prompt | 48.84 | 375.10 | 83.40 | 458.50 | 13.85 | 5.27 | 332.54 | 0.51 |

---

## 5. Ablation Study C — Source-Code Context Compression (`Full vs Reduced Context`)

| Context Regime | Avg Input Tokens | Input Token Reduction (%) | Mean TTFT (ms) | TTFT Speedup (%) | Mean Latency (s) | Forge 6-Task Score (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Unpruned Context | 378.20 | 0.00 | 250.23 | 0.00 | 7.60 | 48.94 |
| Reduced Context (Header/Comment/Window Pruned) | 316.80 | 16.24 | 213.96 | 14.49 | 7.25 | 50.03 |

---

## 6. Ablation Study D — Systems Optimization (`KV Cache, SDPA Attention & Batch Scaling`)

| Configuration | Throughput (tok/s) | Mean TTFT (ms) | Mean Latency (s) | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: |
| FP16 + SDPA + KV Cache OFF (Batch=1) | 4.42 | 392.58 | 18.25 | 6252.80 |
| FP16 + Eager Attention + KV Cache ON (Batch=1) | 20.94 | 255.56 | 1.38 | 12084.50 |
| FP16 + SDPA + KV Cache ON (Batch=1) | 19.59 | 301.20 | 1.51 | 6263.60 |
| FP16 + SDPA + KV Cache ON (Batch=4) | 36.23 | - | 0.81 | 6367.20 |
| FP16 + SDPA + KV Cache ON (Batch=8) | 33.95 | - | 0.86 | 6839.40 |

---

## 7. Ablation Study E — Agentic Architecture (`Single-Agent Monolithic vs 3-Agent Specialized Forge Workflow`)

| Agent Architecture | Composite Workflow Score (%) | Bug/Security Fix pass@1 (%) | Assertion Pass Rate (%) | Generated Unit-Tests Pass (%) | Test Line Coverage (%) | Total In/Out Tokens | End-to-End Latency (s) | Energy / Scenario (J) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-Agent Monolithic Call | 14.17 | 25.00 | 46.53 | 0.00 | 8.33 | 182 / 220 | 13.56 | 754.50 |
| 3-Agent Specialized Forge Workflow (Analyzer -> Debugger -> TestGen) | 34.44 | 66.67 | 90.00 | 0.00 | 5.56 | 601 / 372 | 23.03 | 1310.00 |

---

## 8. Publication-Grade Visual Artifacts (`figures/`)

1. ![Radar Base vs Fine-Tuned](figures/01_radar_base_vs_finetuned.png)
2. ![Per-Task Gain & Conciseness](figures/02_per_task_gain_and_conciseness.png)
3. ![Quantization FP16/INT8/INT4](figures/03_quantization_fp16_int8_int4.png)
4. ![Prompt & Context Optimization](figures/04_prompt_and_context_optimization.png)
5. ![KV Cache & Batch Scaling](figures/05_kv_cache_attention_and_batching.png)
6. ![Single vs Multi-Agent Workflow](figures/06_single_vs_multi_agent_workflow.png)
