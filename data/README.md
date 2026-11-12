# Data Architecture & Lineage (`data/`)

## 1. Source Datasets (`dataset/<task>/`)

Each task directory corresponds to one specialized **Forge** Software Engineering agent:

| Task (`agent`) | Upstream Source | Format | Tracked in Git (`train-v3.jsonl`) | Raw Splits Ignored by Git |
| :--- | :--- | :--- | :---: | :---: |
| `code-analysis` | `PrimeVul` (C/C++ Vulnerability & CWE Detection) | ChatML `messages` + `label`/`cwe` | Yes (`3,634` rows) | `train.jsonl`, `validation.jsonl`, `test.jsonl` |
| `code-review` | `ronantakizawa/github-codereview` | ChatML `messages` (Diff review) | Yes (`6,000` rows) | `train.jsonl`, `validation.jsonl`, `test.jsonl` |
| `debugging` | GitHub Issues $\rightarrow$ Unified Diff Patches | ChatML `messages` | Yes (`437` rows) | `train.jsonl`, `validation.jsonl`, `test.jsonl` |
| `devops` | `westenfelder/NL2SH-ALFA` (NL $\rightarrow$ Safe Bash) | ChatML `messages` | Yes (`6,000` rows) | `train.jsonl`, `validation.jsonl`, `test.jsonl` |
| `documentation` | `code-search-net/code_search_net` (Python Docs) | ChatML `messages` | Yes (`4,701` rows) | `train.jsonl`, `validation.jsonl`, `test.jsonl` |
| `test-generation` | `kjain14/testgeneval` (`pytest` Unit Tests) | ChatML `messages` | Yes (`360` rows) | `train.jsonl`, `validation.jsonl`, `test.jsonl` |

## 2. Deterministic Benchmark Suite (`data/benchmark/`)

Generated reproducibly via `python scripts/build_benchmark_dataset.py` (`seed = 20261107`):

- **`se_benchmark_v1.jsonl`** (`180` samples = `30` per task):
  - Stratified from `dataset/<task>/test.jsonl` (strictly disjoint from all training data).
  - For `code-analysis`, strictly balanced (`15` vulnerable `label=1` + `15` non-vulnerable `label=0`) to guarantee unbiased **Precision, Recall, and F1** calculation.
  - Audited by regex secret filters to ensure zero credential leakage.
- **`se_executable_eval_v1.jsonl`** (`18` self-contained Python tasks):
  - Standard-library Python function generation, bug-fixing, and unit-test generation problems paired with executable assertions.
  - Enables genuine sandboxed measurement of **`pass@1`**, **`compilation/execution success`**, **`unit-test pass rate`**, and **`line test coverage (%)`** without external repository dependency failures.
- **`benchmark_manifest.json`**:
  - SHA-256 checksums and per-task token/length distributions.
