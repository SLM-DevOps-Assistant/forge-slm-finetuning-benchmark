#!/usr/bin/env python3
"""
Publish Fine-Tuned Forge Qwen2.5-Coder-3B Artifacts to Hugging Face Hub.

Uploads:
  1. `results/02_qlora_finetuning/lora_adapter/` -> `lora_adapter/` (PEFT r=16 weights & tokenizer)
  2. `deployment/forge-qwen2.5-coder-3b-q8_0.gguf` -> root of HF repo (enables direct
     `ollama run hf.co/<repo-id>:Q8_0` for all teammates!)
  3. `deployment/Modelfile` -> root of HF repo
  4. Auto-generated Hugging Face Model Card (`README.md`) with YAML metadata and
     Phase 1 & Phase 2 experimental tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path


MODEL_CARD_TEMPLATE = """---
language:
- en
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-3B-Instruct
tags:
- software-engineering
- devops
- code-analysis
- vulnerability-detection
- qlora
- peft
- gguf
- ollama
- forge
library_name: peft
---

# Forge — Qwen2.5-Coder-3B-Instruct (Multi-Task QLoRA Fine-Tuned for Software Engineering & DevOps)

**Forge-Qwen2.5-Coder-3B** is a compact Small Language Model (`3.09B` parameters) specialized via **4-bit NF4 Double-Quant QLoRA (`r=16, alpha=32`, `1.73%` trainable parameters)** with **Response-Only Loss Masking** across **6 Software Engineering & DevOps agent domains**:
- `code-analysis` (*PrimeVul* security vulnerability & CWE detection — **`+11.81 pp` score gain**, **`-89.45%` perplexity reduction**)
- `code-review` (*GitHub PR Diff* actionable review — **`+8.57 pp` score gain**, **`-37.67%` perplexity reduction**)
- `debugging` (Root-cause failure diagnosis & minimal `unified diff` patch generation — **`+33.43 pp` score gain**)
- `devops` (*NL2SH-ALFA* natural language to safe shell commands — **`+10.18 pp` score gain**, **`-42.22%` perplexity reduction**)
- `documentation` (*CodeSearchNet* grounded developer documentation — **`+4.61 pp` score gain**, **`-57.75%` perplexity reduction**)
- `test-generation` (*TestGenEval* `pytest` unit test generation — **`+18.90 pp` score gain**)

### Key Empirical Highlights (Evaluated on NVIDIA Tesla T4)
- **6-Domain Forge Quality Score**: **`35.72%` (Base) $\\rightarrow$ `50.31%` (Fine-Tuned)** (`+40.8%` relative improvement)
- **Efficiency & Conciseness**: **`-55.3%` fewer generated tokens** (`246 -> 110`), **`-56.5%` lower latency** (`11.43s -> 4.97s`), **`-56.4%` lower GPU energy/cost**, and **`-69.2%` lower hallucination rate** (`21.67% -> 6.67%`)
- **Multi-Agent Workflow Synergy**: `3-Agent Specialized Forge Pipeline` boosts end-to-end bug/security fix `pass@1` from **`25.00%` $\\rightarrow$ `66.67%` (`2.67x`)** and assertion pass rate to **`90.00%`**

---

## Quick Start with Ollama (Direct Pull from Hugging Face Hub)

```bash
ollama run hf.co/{repo_id}:Q8_0
```

Or using the bundled `Modelfile` locally:
```bash
ollama create forge-se-3b -f Modelfile
ollama run forge-se-3b
```

---

## Repository Contents
- `forge-qwen2.5-coder-3b-q8_0.gguf` (`3.06 GB`): Merged & 8-bit quantized standalone GGUF for Ollama / `llama.cpp`.
- `Modelfile`: Official Ollama configuration (ChatML template, `temperature=0.2`, stop tokens).
- `lora_adapter/`: Raw Hugging Face PEFT LoRA adapter (`adapter_model.safetensors`, `r=16, alpha=32`) on top of `Qwen/Qwen2.5-Coder-3B-Instruct`.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Forge QLoRA adapter & GGUF to Hugging Face Hub.")
    parser.add_argument("--repo-id", required=True, help="Target HF repo, e.g. my-org/forge-qwen2.5-coder-3b")
    parser.add_argument("--private", action="store_true", help="Create private repository on Hugging Face Hub")
    parser.add_argument("--skip-gguf", action="store_true", help="Upload only LoRA adapter (~115 MB), skip 3.1 GB GGUF")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("Please install huggingface_hub: pip install huggingface_hub") from exc

    repo_root = Path(__file__).resolve().parents[1]
    adapter_dir = repo_root / "results" / "02_qlora_finetuning" / "lora_adapter"
    gguf_path = repo_root / "deployment" / "forge-qwen2.5-coder-3b-q8_0.gguf"
    modelfile_path = repo_root / "deployment" / "Modelfile"

    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing LoRA weights at {adapter_dir / 'adapter_model.safetensors'}")

    api = HfApi()
    print(f"[1/4] Ensuring Hugging Face repository `{args.repo_id}` exists...")
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    print("[2/4] Uploading Model Card (README.md) & Ollama Modelfile...")
    card_bytes = MODEL_CARD_TEMPLATE.format(repo_id=args.repo_id).encode("utf-8")
    api.upload_file(
        path_or_fileobj=card_bytes,
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="docs: add Forge Qwen2.5-Coder-3B model card",
    )
    if modelfile_path.exists():
        api.upload_file(
            path_or_fileobj=str(modelfile_path),
            path_in_repo="Modelfile",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="feat: add Ollama Modelfile",
        )

    print(f"[3/4] Uploading PEFT LoRA Adapter from {adapter_dir} (~115 MB)...")
    api.upload_folder(
        folder_path=str(adapter_dir),
        path_in_repo="lora_adapter",
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="feat: upload Phase 2 best QLoRA adapter (Step 200, Eval Loss 0.9759)",
    )

    if not args.skip_gguf:
        if not gguf_path.exists():
            raise FileNotFoundError(f"Missing GGUF file at {gguf_path}")
        print(f"[4/4] Uploading {gguf_path.name} (3.06 GB — resumable LFS upload)...")
        api.upload_file(
            path_or_fileobj=str(gguf_path),
            path_in_repo=gguf_path.name,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="feat: upload Q8_0 GGUF model for direct Ollama deployment",
        )
    else:
        print("[4/4] Skipped GGUF upload (--skip-gguf set).")

    print("=" * 76)
    print(f"[PUBLISHED] https://huggingface.co/{args.repo_id}")
    if not args.skip_gguf:
        print(f"Teammates can now run directly: ollama run hf.co/{args.repo_id}:Q8_0")
    print("=" * 76)


if __name__ == "__main__":
    main()
