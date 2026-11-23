# Data Architecture & Lineage (`data/`)

## 1. Source Datasets (`dataset/<task>/`)

Each task directory corresponds to one specialized **Forge** Software Engineering agent:

| Task (`agent`) | Upstream Source | Format | Tracked in Git (`train-v3.jsonl`) | Phase 2 Balanced Mixture (`se_train_v3_balanced.jsonl`) |
| :--- | :--- | :--- | :---: | :---: |
| `code-analysis` | `PrimeVul` (C/C++ Vulnerability & CWE Detection) | ChatML `messages` + `label`/`cwe` | `3,634` rows | **`2,540`** (`1,270` vuln + `1,270` safe, `50/50`) |
| `code-review` | `ronantakizawa/github-codereview` | ChatML `messages` (Diff review) | `6,000` rows | **`3,000`** |
| `debugging` | GitHub Issues $\rightarrow$ Unified Diff Patches | ChatML `messages` | `437` rows | **`1,748`** (`4×` temperature upsampling) |
| `devops` | `westenfelder/NL2SH-ALFA` (NL $\rightarrow$ Safe Bash) | ChatML `messages` | `6,000` rows | **`3,000`** |
| `documentation` | `code-search-net/code_search_net` (Python Docs) | ChatML `messages` | `4,701` rows | **`3,000`** |
| `test-generation` | `kjain14/testgeneval` (`pytest` Unit Tests) | ChatML `messages` | `360` rows | **`1,440`** (`4×` temperature upsampling) |
| **TOTAL** | **6 Specialized Forge Domains** | **ChatML Multi-Turn** | **`21,132` rows** | **`14,728` balanced rows + `240` stratified val** |

## 2. Deterministic Benchmark Suite (`data/benchmark/`)

Generated reproducibly via `python scripts/build_benchmark_dataset.py` (`seed = 20261107`):

- **`se_benchmark_v1.jsonl`** (`180` samples = `30` per task):
  - Stratified from `dataset/<task>/test.jsonl` (cryptographically verified **0% prompt overlap** with `se_train_v3_balanced.jsonl` and `se_val_v3_stratified.jsonl`).
  - For `code-analysis`, strictly balanced (`15` vulnerable `label=1` + `15` non-vulnerable `label=0`) to guarantee unbiased **Precision, Recall, and F1** calculation.
  - Audited by regex secret filters to ensure zero credential leakage.
- **`se_executable_eval_v1.jsonl`** (`18` self-contained Python tasks):
  - Standard-library Python function generation, bug-fixing, and unit-test generation problems paired with executable assertions & mutant checks.
  - Enables genuine sandboxed measurement of **`pass@1`**, **`compilation/execution success`**, **`unit-test pass rate`**, and **`line test coverage (%)`**.
- **`benchmark_manifest.json`** & **`data/finetuning/finetuning_manifest.json`**:
  - SHA-256 checksums, zero-leakage proofs, and per-task length distributions.
