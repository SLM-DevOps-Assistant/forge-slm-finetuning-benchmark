| Configuration | Throughput (tok/s) | Mean TTFT (ms) | Mean Latency (s) | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: |
| FP16 + SDPA + KV Cache OFF (Batch=1) | 4.42 | 392.58 | 18.25 | 6252.80 |
| FP16 + Eager Attention + KV Cache ON (Batch=1) | 20.94 | 255.56 | 1.38 | 12084.50 |
| FP16 + SDPA + KV Cache ON (Batch=1) | 19.59 | 301.20 | 1.51 | 6263.60 |
| FP16 + SDPA + KV Cache ON (Batch=4) | 36.23 | - | 0.81 | 6367.20 |
| FP16 + SDPA + KV Cache ON (Batch=8) | 33.95 | - | 0.86 | 6839.40 |
