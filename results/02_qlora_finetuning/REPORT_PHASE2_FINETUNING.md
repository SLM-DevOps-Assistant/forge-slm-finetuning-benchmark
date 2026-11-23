# Phase 2 Experimental Report — Multi-Task QLoRA Fine-Tuning of Qwen2.5-Coder-3B-Instruct

**Experiment ID**: `phase2_qwen25_coder_3b_qlora_v1`  
**Base Model**: `Qwen/Qwen2.5-Coder-3B-Instruct` (Phase 1 Baseline Winner — `43.72%` Composite Score)  
**Active PEFT Backend**: `bitsandbytes_4bit_nf4_qlora_sdpa` (`r=16, alpha=32`, Response-Only Loss Masking)  
**Hardware**: `Tesla T4` (`14912 MB VRAM`, Peak Training VRAM `14415.7 MB`)  

---

## 1. PEFT Architecture & Resource Efficiency Summary

| Base Model | PEFT Backend | LoRA Rank (r / alpha) | Trainable Params | Train / Val Samples | Optimizer Steps | Base Val Loss -> Best Val Loss | Base PPL -> Post-FT PPL | Peak Training VRAM (MB) | VRAM Savings vs Full FT (%) | Training Time (min) | Total GPU Energy (Wh) | Cloud GPU Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen2.5-Coder-3B-Instruct | bitsandbytes_4bit_nf4_qlora_sdpa | 16 / 32 | 29,933,568 (1.73%) | 14728 / 240 | 921 | 1.3008 -> 0.9759 | 3.672 -> 2.654 (-27.7%) | 14415.7000 | 51.2600 | 216.1900 | 263.1280 | 1.2611 |

---

## 2. Domain Specialization: Validation Loss & Perplexity Before vs After Fine-Tuning

| Task | Pre-FT Val Loss | Post-FT Val Loss | Pre-FT Perplexity | Post-FT Perplexity | Perplexity Reduction (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| code-analysis | 3.3138 | 1.0648 | 27.4880 | 2.9000 | 89.4500 |
| code-review | 2.3593 | 1.8866 | 10.5840 | 6.5970 | 37.6700 |
| debugging | 1.0509 | 0.8564 | 2.8600 | 2.3550 | 17.6800 |
| devops | 1.7225 | 1.1739 | 5.5980 | 3.2350 | 42.2200 |
| documentation | 2.9458 | 2.0841 | 19.0260 | 8.0380 | 57.7500 |
| test-generation | 0.9248 | 0.8341 | 2.5210 | 2.3030 | 8.6700 |

---

## 3. Validation Progression Across Training Checkpoints

| step | eval_loss | perplexity | is_best |
| :--- | ---: | ---: | ---: |
| 0 | 1.3008 | 3.6724 | False |
| 100 | 0.9836 | 2.6740 | True |
| 200 | 0.9759 | 2.6535 | True |
| 300 | 0.9839 | 2.6748 | False |
| 400 | 0.9898 | 2.6906 | False |
| 500 | 1.0064 | 2.7357 | False |
| 600 | 1.0030 | 2.7264 | False |
| 700 | 1.0174 | 2.7659 | False |
| 800 | 1.0222 | 2.7793 | False |
| 900 | 1.0279 | 2.7951 | False |
| 921 | 1.0309 | 2.8035 | False |

---

## 4. Training Visualizations (`figures/`)

1. ![Loss Curve](figures/01_training_and_validation_loss_curve.png)
2. ![Perplexity Reduction](figures/02_perplexity_before_vs_after_by_task.png)
3. ![LR and Grad Norm](figures/03_lr_schedule_and_gradient_norm.png)
4. ![PEFT Memory Efficiency](figures/04_peft_memory_and_parameter_efficiency.png)

---

## 5. Qualitative Sanity Check Across the 6 Forge Agents

### Domain: `code-analysis`
- **Prompt Excerpt**: `Analyse this function for security issues: static bool warning_is_error(int severity) {     if (is_valid_warning(severity))         return !!(warning_state[WARN_IDX(severity)] & WA...`
- **Ground-Truth Excerpt**: `Summary: No security vulnerability identified in this function. - Finding: none. Next step: no security fix needed....`
- **Fine-Tuned Forge Output**: `Summary: Likely security vulnerability: CWE-125 (Out-of-bounds Read). - Finding: The warning_is_error function in lib/compile.c in GCC allows remote attackers to cause a denial of service (out-of-bounds read) via a crafted C source file. Next step: check the i`

### Domain: `code-review`
- **Prompt Excerpt**: `File: discord/utils.py  Change to review: @@ -288,13 +288,14 @@ def oauth_url(      redirect_uri: str = MISSING,      scopes: Iterable[str] = MISSING,      disable_guild_select: bo...`
- **Ground-Truth Excerpt**: ````suggestion         ``permissions``, ``guild``, ``redirect_uri``, and ``scopes`` parameters ```  This isn't a v1.7 -> v2 change....`
- **Fine-Tuned Forge Output**: `No issues found.`

### Domain: `debugging`
- **Prompt Excerpt**: `Repository: facebookresearch/hydra  Reported failure / issue: [Feature Request] Add a resolve flag to when using --cfg to output the config # 🚀 Feature Request  Add some way to p...`
- **Ground-Truth Excerpt**: `Fix (unified diff): diff --git a/hydra/_internal/hydra.py b/hydra/_internal/hydra.py --- a/hydra/_internal/hydra.py +++ b/hydra/_internal/hydra.py @@ -179,6 +179,7 @@ def show_cfg(          overrides: List[str],         ...`
- **Fine-Tuned Forge Output**: `Fix (unified diff): diff --git a/hydra/_internal/cli/commands.py b/hydra/_internal/cli/commands.py --- a/hydra/_internal/cli/commands.py +++ b/hydra/_internal/cli/commands.py @@ -45,6 +45,7 @@ def __init__(          self,          hydra: "HydraCore",          `

### Domain: `devops`
- **Prompt Excerpt**: `Mark a package as implicitly installed...`
- **Ground-Truth Excerpt**: ````bash sudo pacman --database --asdeps package ```...`
- **Fine-Tuned Forge Output**: ````bash cargo metadata --manifest-path path/to/Cargo.toml | jq -r '.packages[] | select(.implicitly_included) | .name' ````

### Domain: `documentation`
- **Prompt Excerpt**: `Write documentation for this function: def register(self, result):         """                  """         if self._stopped:             raise ReactorStopped()         self._resul...`
- **Ground-Truth Excerpt**: `Register an EventualResult.          May be called in any thread....`
- **Fine-Tuned Forge Output**: `Register a new result to be processed by the reactor.`

### Domain: `test-generation`
- **Prompt Excerpt**: `Write focused unit tests for this code: import distutils.version import importlib import sys import types from typing import Optional import warnings  # Update install.rst when upd...`
- **Ground-Truth Excerpt**: `import sys import types  import pytest  from pandas.compat._optional import VERSIONS, import_optional_dependency  import pandas._testing as tm   def test_import_optional():     match = "Missing .*notapackage.* pip .* con...`
- **Fine-Tuned Forge Output**: `import os import tempfile import unittest  import numpy as np import pandas as pd import pyarrow as pa import pytest from pandas.compat import is_platform_windows from pandas.errors import ParserError from pandas.util._decorators import doc  from pandas.io.exc`


---

## 6. Deliverables Ready for Phase 3 (Ablations) & Phase 4 (Local Ollama)

- **PEFT LoRA Adapter (`lora_adapter/`)**: Bundled inside `phase2_finetuning_results.zip` (~115 MB) — attach directly to **Phase 3 Notebook (`03_post_ft_ablations_and_quantization.ipynb`)** to run the head-to-head `Base vs Fine-Tuned`, `FP16 vs INT8 vs INT4`, and `Prompt/Context Token Optimization` benchmarks on the exact 198 Phase 1 test problems.
- **Standalone Ollama GGUF (`forge-qwen2.5-coder-3b-q8_0.gguf`, `3133.3 MB`)**: Ready in `/kaggle/working/` for local deployment via `ollama create forge-se-3b -f Modelfile`.
