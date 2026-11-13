| Task | Model | Task Score (%) | ROUGE-L (%) | Hallucination (%) | Mean TTFT (ms) | Mean Latency (s) | Throughput (tok/s) | Avg Out Tokens | Avg Energy (J) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code-analysis | Qwen2.5-Coder-3B-Instruct | 44.74 | 8.96 | 16.67 | 384.69 | 9.01 | 19.49 | 189.20 | 597.01 |
| code-analysis | Phi-3.5-Mini-Instruct (3.8B) | 44.76 | 9.03 | 30.00 | 507.04 | 11.25 | 20.12 | 224.00 | 740.95 |
| code-analysis | DeepSeek-Coder-1.3B-Instruct | 32.23 | 8.90 | 36.67 | 160.60 | 5.24 | 42.82 | 224.00 | 344.84 |
| code-review | Qwen2.5-Coder-3B-Instruct | 34.80 | 7.22 | 0.00 | 137.11 | 10.03 | 22.15 | 222.30 | 660.99 |
| code-review | Phi-3.5-Mini-Instruct (3.8B) | 34.59 | 8.53 | 6.67 | 204.06 | 11.20 | 20.00 | 224.00 | 738.97 |
| code-review | DeepSeek-Coder-1.3B-Instruct | 36.76 | 9.16 | 0.00 | 55.20 | 5.05 | 44.08 | 222.80 | 334.25 |
| debugging | Qwen2.5-Coder-3B-Instruct | 19.91 | 14.14 | 0.00 | 397.05 | 16.35 | 21.55 | 352.00 | 1074.86 |
| debugging | Phi-3.5-Mini-Instruct (3.8B) | 16.62 | 14.26 | 0.00 | 480.48 | 17.14 | 20.54 | 352.00 | 1132.71 |
| debugging | DeepSeek-Coder-1.3B-Instruct | 27.61 | 14.49 | 0.00 | 162.63 | 7.14 | 43.06 | 307.50 | 471.03 |
| devops | Qwen2.5-Coder-3B-Instruct | 49.14 | 29.44 | 3.33 | 52.95 | 4.32 | 22.31 | 96.30 | 285.34 |
| devops | Phi-3.5-Mini-Instruct (3.8B) | 48.48 | 28.96 | 16.67 | 62.58 | 5.72 | 19.63 | 112.00 | 376.18 |
| devops | DeepSeek-Coder-1.3B-Instruct | 41.90 | 21.71 | 0.00 | 26.46 | 2.40 | 44.33 | 106.60 | 158.86 |
| documentation | Qwen2.5-Coder-3B-Instruct | 29.72 | 11.58 | 10.00 | 89.78 | 8.75 | 21.97 | 192.00 | 576.12 |
| documentation | Phi-3.5-Mini-Instruct (3.8B) | 29.40 | 12.44 | 30.00 | 139.19 | 9.51 | 20.21 | 192.00 | 627.70 |
| documentation | DeepSeek-Coder-1.3B-Instruct | 30.09 | 12.60 | 13.33 | 37.40 | 4.34 | 44.21 | 192.00 | 286.82 |
| test-generation | Qwen2.5-Coder-3B-Instruct | 36.04 | 22.67 | 100.00 | 364.82 | 21.43 | 20.92 | 448.00 | 1408.18 |
| test-generation | Phi-3.5-Mini-Instruct (3.8B) | 42.06 | 24.29 | 100.00 | 475.13 | 21.50 | 20.86 | 448.00 | 1420.47 |
| test-generation | DeepSeek-Coder-1.3B-Instruct | 51.91 | 25.51 | 63.33 | 158.75 | 9.98 | 43.63 | 435.30 | 657.66 |
