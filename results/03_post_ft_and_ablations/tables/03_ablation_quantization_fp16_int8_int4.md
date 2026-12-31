| Precision | Backend | Weights VRAM (MB) | Peak VRAM (MB) | VRAM Savings (%) | Composite Score (%) | Forge 6-Task (%) | Exec pass@1 (%) | Vuln F1 (%) | TTFT (ms) | Latency (s) | Throughput (tok/s) | Energy/Task (J) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | FP16 (sdpa) | 5886.00 | 6263.60 | 0.00 | 44.36 | 50.89 | 22.22 | 33.33 | 170.54 | 5.55 | 21.59 | 366.82 |
| INT8 | BitsAndBytes FP4 (INT8-fallback) | 13863.60 | 14232.10 | -135.54 | 18.17 | 23.37 | 11.11 | 0.00 | 223.49 | 4.28 | 11.97 | 265.95 |
| INT4 | BitsAndBytes INT4 NF4 Double-Quant (sdpa) | 13740.60 | 14109.10 | -133.45 | 45.31 | 48.94 | 22.22 | 44.44 | 221.45 | 8.19 | 15.30 | 494.15 |
