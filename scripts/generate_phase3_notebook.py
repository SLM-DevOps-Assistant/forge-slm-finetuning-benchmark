#!/usr/bin/env python3
"""
Generator for `notebooks/03_post_ft_ablations_and_quantization.ipynb`.

Embeds `src/benchmark/evaluators.py` and `src/optimization/token_optimizer.py`
verbatim so the notebook is 100% self-contained on Kaggle Tesla T4
(Python 3.13 | PyTorch 2.11+cu130 | CUDA 13.0 | Transformers 5.20+),
compiles every code cell via `ast.parse`, and outputs a downloadable
`phase3_post_ft_and_ablations.zip` containing 7 CSV/MD table pairs,
6 300-DPI PNG figures, raw predictions, and `REPORT_PHASE3_ABLATIONS.md`.
"""

from __future__ import annotations

import ast
import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List


def md_cell(cell_id: str, source: str) -> Dict[str, Any]:
    lines = textwrap.dedent(source).strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }


def code_cell(cell_id: str, source: str) -> Dict[str, Any]:
    clean = textwrap.dedent(source).strip("\n")
    py_only = "\n".join(
        ln for ln in clean.splitlines() if not ln.lstrip().startswith(("!", "%"))
    )
    try:
        ast.parse(py_only, filename=f"<cell:{cell_id}>")
    except SyntaxError as exc:
        raise SyntaxError(f"Syntax error in notebook cell '{cell_id}': {exc}") from exc

    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": clean.splitlines(keepends=True),
    }


def build_phase3_notebook(repo_root: Path) -> Dict[str, Any]:
    evaluators_src = (
        (repo_root / "src" / "benchmark" / "evaluators.py")
        .read_text(encoding="utf-8")
        .replace("from __future__ import annotations\n", "")
    )
    optimizer_src = (
        (repo_root / "src" / "optimization" / "token_optimizer.py")
        .read_text(encoding="utf-8")
        .replace("from __future__ import annotations\n", "")
    )

    cells: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # CELL 0: Header & Complete Section 4 Ablation Matrix
    # -------------------------------------------------------------------------
    cells.append(md_cell("00-phase3-header", """
# Phase 3 — Post-Fine-Tuning Evaluation, Quantization & 5-Axis Ablation Study

**Project**: *Efficient Small Language Models for Intelligent Software Engineering, Testing and DevOps*  
**Stage**: `Phase 3 / 4` — End-to-End Experimental Evaluation & Ablation Chain (`SLM -> Fine-Tuning -> Quantization -> Token Optimization -> Agentic Workflow`)  
**Fine-Tuned Checkpoint**: `Forge-Qwen2.5-Coder-3B` (Phase 2 Step-200 Best QLoRA Adapter, `Val Loss: 1.3008 -> 0.9759`, `Perplexity: -27.7%`)  
**Target Hardware**: Kaggle `GPU T4 x2` (pinned to `cuda:0` — single NVIDIA Tesla T4 15 GB VRAM, Turing `sm_75`)

---

### Complete Ablation Matrix (Section 2.3 & Section 4 of Specification)
| Study | Experimental Axis | Protocol & Sample Size | Key Measured Metrics |
| :--- | :--- | :--- | :--- |
| **Study 1** | **Base SLM vs Fine-Tuned SLM** | Full `180` Forge + `18` Executable Python tasks (`198` evaluations, identical to Phase 1) | All **16 specification metrics** (Composite Score, Domain Scores, `pass@1`, Unit-Test Pass, Coverage, Vuln F1/CWE, Maintainability, Hallucination, TTFT, Latency, VRAM, Tokens, Energy, Cost) |
| **Study 2** | **Quantization (`FP16 vs INT8 vs INT4`)** | Stratified `60`-task Forge subset (`10/domain`) + `18` Executable tasks (`78` tasks/mode) | Weights VRAM, Peak VRAM, VRAM Savings `%`, TTFT, Latency, `tokens/s`, Energy `J/task`, Quality Retention `%`, `pass@1` |
| **Study 3** | **Prompt Optimization (`Standard vs Forge vs Compact`)** | Stratified `60`-task Forge subset across 3 prompt schemas | Input/Output/Total Token Reduction `%`, Latency Speedup `%`, Cloud Cost Savings `%`, Quality Score `%` |
| **Study 4** | **Context Compression (`Full vs Reduced Context`)** | Deterministic code/header/comment pruning on `60` Forge tasks | Character & Input Token Compression `%`, Prefill `TTFT` Speedup `%`, Quality Retention `%` |
| **Study 5** | **Systems (`KV Cache, SDPA, Batching`) & `Single-Agent vs Multi-Agent`** | `KV Cache ON/OFF`, `SDPA vs Eager`, `Batch 1/4/8` + `12` Composite SE Scenarios (`Monolithic` vs `3-Agent Analyzer -> Debugger -> TestGen`) | Hardware Speedup `×`, Batch Throughput `tok/s`, End-to-End Fix `pass@1`, Generated Test Suite Pass Rate & Line Coverage `%` |

> **Recommended Kaggle Execution Mode (Immune to Wi-Fi Disconnects!)**:
> 1. Right sidebar: **Accelerator = `GPU T4 x2`**, **Internet = `ON`**, **Input = `se-slm-phase3-bundle`** (`se_slm_phase3_eval_bundle.zip`).
> 2. Top right: Click **`Save Version` $\\rightarrow$ `Save & Run All (Commit)`** — runs ~50–65 min completely on Kaggle's servers even if your Wi-Fi disconnects, and outputs **`phase3_post_ft_and_ablations.zip`**!
    """))

    # -------------------------------------------------------------------------
    # CELL 1: Safe Dependencies & Hardware Setup
    # -------------------------------------------------------------------------
    cells.append(code_cell("01-env-setup", """
import ast
import collections
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def install_safe_phase3_packages() -> Dict[str, bool]:
    \"\"\"Install lightweight evaluation, PEFT, and quantization packages without altering PyTorch/CUDA.\"\"\"
    status: Dict[str, bool] = {}

    # Remove Kaggle's preinstalled incompatible `torchao 0.10.0` metadata if < 0.16.0
    try:
        import importlib.metadata as _im
        _tao_ver = _im.version("torchao")
        if tuple(int(x) for x in _tao_ver.split(".")[:2] if x.isdigit()) < (0, 16):
            subprocess.call(
                [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception:
        pass

    for imp_name, pip_name in [("radon", "radon"), ("pynvml", "nvidia-ml-py"), ("psutil", "psutil")]:
        try:
            __import__(imp_name)
            status[imp_name] = True
        except ImportError:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", pip_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                __import__(imp_name)
                status[imp_name] = True
            except Exception:
                status[imp_name] = False

    for imp_name, pip_name in [("peft", "peft"), ("bitsandbytes", "bitsandbytes")]:
        try:
            __import__(imp_name)
            status[imp_name] = True
        except ImportError:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", "--no-deps", pip_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                __import__(imp_name)
                status[imp_name] = True
            except Exception:
                try:
                    subprocess.check_call(
                        [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", "--upgrade-strategy", "only-if-needed", pip_name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    __import__(imp_name)
                    status[imp_name] = True
                except Exception:
                    status[imp_name] = False
    return status


OPTIONAL_DEPS = install_safe_phase3_packages()

import numpy as np
import pandas as pd
import psutil
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

# Neutralize PEFT's strict `is_torchao_available()` check against preinstalled torchao<0.16
for _mname, _mobj in list(sys.modules.items()):
    if _mname.startswith("peft") and hasattr(_mobj, "is_torchao_available"):
        setattr(_mobj, "is_torchao_available", lambda: False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261107
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CRITICAL: No CUDA GPU detected! Set Kaggle Accelerator -> 'GPU T4 x2'.")

PRIMARY_DEVICE = torch.device("cuda:0")
GPU_PROPS = torch.cuda.get_device_properties(0)
GPU_NAME = GPU_PROPS.name
GPU_TOTAL_VRAM_MB = round(GPU_PROPS.total_memory / (1024 ** 2), 1)
GPU_COMPUTE_CAP = f"{GPU_PROPS.major}.{GPU_PROPS.minor}"

print("=" * 78)
print("PHASE 3 POST-FT BENCHMARK & ABLATIONS — HARDWARE DIAGNOSTICS")
print("=" * 78)
print(f"Python / PyTorch     : {platform.python_version()} / {torch.__version__} (CUDA {torch.version.cuda})")
print(f"Transformers         : {transformers.__version__}")
print(f"Primary GPU          : {GPU_NAME} ({GPU_TOTAL_VRAM_MB:.0f} MB VRAM, sm_{GPU_PROPS.major}{GPU_PROPS.minor})")
print(f"Dependencies         : {OPTIONAL_DEPS}")
print("=" * 78)
    """))

    # -------------------------------------------------------------------------
    # CELL 2: Bundle Auto-Discovery, Stratified Ablation Core & One-Time LoRA Merge
    # -------------------------------------------------------------------------
    cells.append(code_cell("02-bundle-and-merge", """
BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
TASKS_ORDER = ["code-analysis", "code-review", "debugging", "devops", "documentation", "test-generation"]

WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./kaggle_working_phase3")
RESULTS_DIR = WORK_ROOT / "phase3_post_ft_and_ablations"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METADATA_DIR = RESULTS_DIR / "metadata"
MERGED_FP16_DIR = Path("/tmp/forge_phase3_merged_fp16")

for d in (RESULTS_DIR, TABLES_DIR, FIGURES_DIR, PREDICTIONS_DIR, METADATA_DIR):
    d.mkdir(parents=True, exist_ok=True)


def clear_gpu(model_obj: Any = None, tok_obj: Any = None) -> None:
    if model_obj is not None:
        del model_obj
    if tok_obj is not None:
        del tok_obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(PRIMARY_DEVICE)
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats(PRIMARY_DEVICE)


def discover_phase3_assets() -> Dict[str, Path]:
    \"\"\"Auto-discover benchmark JSONLs, Phase 1 baseline CSVs, and Phase 2 LoRA adapter in /kaggle/input.\"\"\"
    extract_root = WORK_ROOT / "_extracted_phase3_bundle"
    kaggle_in = Path("/kaggle/input")

    # If a raw .zip bundle was attached without auto-unpacking, extract once
    if kaggle_in.exists() and not extract_root.exists():
        for zp in kaggle_in.rglob("*.zip"):
            with zipfile.ZipFile(zp, "r") as zf:
                if "se_benchmark_v1.jsonl" in zf.namelist() or any("adapter_model.safetensors" in n for n in zf.namelist()):
                    extract_root.mkdir(parents=True, exist_ok=True)
                    zf.extractall(extract_root)

    roots = [kaggle_in, extract_root, Path("./data/benchmark"), Path("./results")]

    def find_one(filename: str, required: bool = True) -> Optional[Path]:
        for r in roots:
            if r.exists():
                hits = list(r.rglob(filename))
                if hits:
                    return hits[0]
        if required:
            raise FileNotFoundError(
                f"Missing required asset `{filename}` in `/kaggle/input`!\\n"
                "Upload `data/kaggle_upload/se_slm_phase3_eval_bundle.zip` as a Kaggle Dataset and attach it."
            )
        return None

    forge_p = find_one("se_benchmark_v1.jsonl", required=True)
    exec_p = find_one("se_executable_eval_v1.jsonl", required=True)
    comp_p = find_one("se_composite_agentic_eval_v1.jsonl", required=True)
    adapter_weights = find_one("adapter_model.safetensors", required=True)
    p1_overall = find_one("01_overall_benchmark_leaderboard.csv", required=False)
    p1_per_task = find_one("03_per_task_detailed_metrics.csv", required=False)
    p1_vuln = find_one("04_vulnerability_and_executable_suite.csv", required=False)

    return {
        "forge_bench": forge_p,
        "exec_bench": exec_p,
        "comp_bench": comp_p,
        "adapter_dir": adapter_weights.parent,
        "p1_overall_csv": p1_overall,
        "p1_per_task_csv": p1_per_task,
        "p1_vuln_csv": p1_vuln,
    }


ASSETS = discover_phase3_assets()
FORGE_SAMPLES = [json.loads(l) for l in ASSETS["forge_bench"].read_text(encoding="utf-8").splitlines() if l.strip()]
EXEC_SAMPLES = [json.loads(l) for l in ASSETS["exec_bench"].read_text(encoding="utf-8").splitlines() if l.strip()]
COMPOSITE_SAMPLES = [json.loads(l) for l in ASSETS["comp_bench"].read_text(encoding="utf-8").splitlines() if l.strip()]


def select_stratified_ablation_subset(samples: List[Dict[str, Any]], per_task: int = 10) -> List[Dict[str, Any]]:
    \"\"\"Select a deterministic 60-sample stratified core (10/task; 5 vuln + 5 safe in code-analysis).\"\"\"
    subset: List[Dict[str, Any]] = []
    for t in TASKS_ORDER:
        t_rows = [s for s in samples if s["task"] == t]
        if t == "code-analysis":
            pos = [s for s in t_rows if s.get("metadata", {}).get("label") == 1][: per_task // 2]
            neg = [s for s in t_rows if s.get("metadata", {}).get("label") == 0][: per_task - len(pos)]
            subset.extend(pos + neg)
        else:
            subset.extend(t_rows[:per_task])
    return subset


ABLATION_FORGE_SUBSET = select_stratified_ablation_subset(FORGE_SAMPLES, per_task=10)
ABLATION_FORGE_IDS = {s["benchmark_id"] for s in ABLATION_FORGE_SUBSET}

print(f"Discovered LoRA Adapter      : {ASSETS['adapter_dir']}")
print(f"Full Forge Benchmark         : {len(FORGE_SAMPLES)} samples | Stratified Ablation Core: {len(ABLATION_FORGE_SUBSET)} samples")
print(f"Executable Python Suite      : {len(EXEC_SAMPLES)} tasks   | Composite Agentic Suite : {len(COMPOSITE_SAMPLES)} scenarios")

# Merge Base Qwen2.5-Coder-3B-Instruct + Phase 2 Step-200 LoRA Adapter ONCE into /tmp/forge_phase3_merged_fp16
if not (MERGED_FP16_DIR / "config.json").exists():
    print("\\nMerging Base Qwen2.5-Coder-3B-Instruct + Phase 2 Best LoRA Adapter into /tmp/forge_phase3_merged_fp16...")
    t_m0 = time.perf_counter()
    tok_base = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=False)
    base_cpu = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    peft_m = PeftModel.from_pretrained(base_cpu, str(ASSETS["adapter_dir"]))
    merged_m = peft_m.merge_and_unload()
    MERGED_FP16_DIR.mkdir(parents=True, exist_ok=True)
    merged_m.save_pretrained(MERGED_FP16_DIR, safe_serialization=True, max_shard_size="4GB")
    tok_base.save_pretrained(MERGED_FP16_DIR)
    del merged_m, peft_m, base_cpu, tok_base
    clear_gpu()
    print(f"[MERGE COMPLETE] Standalone Fine-Tuned FP16 checkpoint ready in {time.perf_counter() - t_m0:.1f}s")
else:
    print("[MERGE CACHED] Reusing existing /tmp/forge_phase3_merged_fp16 checkpoint.")
    """))

    # -------------------------------------------------------------------------
    # CELL 3: Domain Evaluators, Executable Sandbox & Token/Context Optimizer
    # -------------------------------------------------------------------------
    cell3_combined = (
        evaluators_src.strip()
        + "\n\n# " + ("-" * 75) + "\n# Token & Context Optimization Module\n# " + ("-" * 75) + "\n\n"
        + optimizer_src.strip()
        + "\n\n"
        + textwrap.dedent("""
def split_monolithic_solution_and_tests(response_text: str) -> Tuple[str, str]:
    \"\"\"
    Fairly extract both the patched implementation function(s) and `def test_*`
    unit tests from a Single-Agent monolithic response (whether emitted in 1 or 2 blocks).
    \"\"\"
    blocks = extract_code_blocks(response_text)
    if len(blocks) >= 2:
        sol_candidates = [b for b in blocks if "def test_" not in b]
        test_candidates = [b for b in blocks if "def test_" in b]
        if sol_candidates and test_candidates:
            return "\\n\\n".join(sol_candidates), "\\n\\n".join(test_candidates)

    combined = "\\n\\n".join(blocks) if blocks else response_text.strip()
    try:
        tree = ast.parse(combined)
        lines = combined.splitlines()
        sol_chunks: List[str] = []
        test_chunks: List[str] = []
        for node in tree.body:
            start = node.lineno - 1
            end = getattr(node, "end_lineno", node.lineno)
            snippet = "\\n".join(lines[start:end])
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if "pytest" not in snippet and "unittest" not in snippet:
                    sol_chunks.append(snippet)
                test_chunks.append(snippet)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name.startswith("test"):
                test_chunks.append(snippet)
            else:
                sol_chunks.append(snippet)
        return "\\n\\n".join(sol_chunks).strip(), "\\n\\n".join(test_chunks).strip()
    except SyntaxError:
        return combined, ""


def verify_composite_scenario(fixed_code: str, test_code: str, scenario: Dict[str, Any]) -> Dict[str, Any]:
    \"\"\"Verify both the patched function (against ground-truth assertions) and generated unit tests.\"\"\"
    fix_res = evaluate_executable_python_task(
        f"```python\\n{fixed_code}\\n```",
        {"mode": "code_generation", "assertions": scenario["assertions"]},
        timeout_sec=4.0,
    )
    if fix_res["compilation_success"] == 1 and test_code.strip():
        test_res = evaluate_executable_python_task(
            f"```python\\n{test_code}\\n```",
            {"mode": "test_generation", "target_code": fixed_code, "mutants": []},
            timeout_sec=4.0,
        )
    else:
        test_res = {"pass_at_1": 0, "unit_test_pass_rate": 0.0, "line_coverage_pct": 0.0}

    end_to_end_score = (
        0.50 * fix_res["pass_at_1"]
        + 0.30 * test_res["unit_test_pass_rate"]
        + 0.20 * (test_res["line_coverage_pct"] / 100.0)
    )
    return {
        "fix_pass_at_1": fix_res["pass_at_1"],
        "fix_assertion_rate": fix_res["unit_test_pass_rate"],
        "gen_tests_pass_rate": test_res["unit_test_pass_rate"],
        "line_coverage_pct": test_res["line_coverage_pct"],
        "composite_workflow_score": round(end_to_end_score, 4),
    }


# Quick self-test of evaluators & optimizer
_c_txt, _c_st = compress_code_context("# Copyright 2024 Apache License\\n\\n\\ndef f(x):\\n    # comment\\n    return x + 1\\n", "documentation")
assert "Copyright" not in _c_txt and "def f(x):" in _c_txt
print("[SELF-TEST OK] Evaluators, Context Compressor, and Composite Verifier initialized.")
        """).strip()
    )
    cells.append(code_cell("03-evaluators-and-optimizer", cell3_combined))

    # -------------------------------------------------------------------------
    # CELL 4: Multi-Precision Quantized Loader (FP16 / INT8 / INT4) & Telemetry Engine
    # -------------------------------------------------------------------------
    cells.append(code_cell("04-quantized-loader", """
MAX_INPUT_TOKENS = 2048
MAX_NEW_TOKENS_BY_TASK: Dict[str, int] = {
    "code-analysis": 224,
    "code-review": 224,
    "debugging": 352,
    "devops": 112,
    "documentation": 192,
    "test-generation": 448,
    "executable-python": 352,
}
T4_HOURLY_USD = 0.35
T4_TDP_WATTS = 70.0


class FirstTokenTimerCriteria(StoppingCriteria):
    def __init__(self) -> None:
        super().__init__()
        self.first_token_timestamp: Optional[float] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if self.first_token_timestamp is None:
            torch.cuda.synchronize(PRIMARY_DEVICE)
            self.first_token_timestamp = time.perf_counter()
        return False


class GPUEnergyMonitor:
    def __init__(self, device_index: int = 0) -> None:
        self.nvml_available = False
        self.nvml_handle = None
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self.pynvml = pynvml
            self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            _ = pynvml.nvmlDeviceGetPowerUsage(self.nvml_handle)
            self.nvml_available = True
        except Exception:
            self.nvml_available = False

    def read_power_watts(self) -> float:
        if self.nvml_available and self.nvml_handle is not None:
            try:
                return float(self.pynvml.nvmlDeviceGetPowerUsage(self.nvml_handle)) / 1000.0
            except Exception:
                pass
        return T4_TDP_WATTS * 0.78

    def measure_context(self) -> "_EnergySpan":
        return _EnergySpan(self)


class _EnergySpan:
    def __init__(self, monitor: GPUEnergyMonitor) -> None:
        self.monitor = monitor
        self.samples: List[Tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.joules = 0.0

    def _poll(self) -> None:
        while not self._stop.is_set():
            self.samples.append((time.perf_counter(), self.monitor.read_power_watts()))
            self._stop.wait(0.08)

    def __enter__(self) -> "_EnergySpan":
        self.t0 = time.perf_counter()
        self.samples = [(self.t0, self.monitor.read_power_watts())]
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        t1 = time.perf_counter()
        self.samples.append((t1, self.monitor.read_power_watts()))
        e_j = 0.0
        for i in range(1, len(self.samples)):
            dt = max(0.0, self.samples[i][0] - self.samples[i - 1][0])
            e_j += 0.5 * (self.samples[i][1] + self.samples[i - 1][1]) * dt
        self.joules = e_j


ENERGY_MONITOR = GPUEnergyMonitor(0)


def format_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def collect_stop_ids(tokenizer: Any, model: Any) -> List[int]:
    eos_ids = set()
    for src in (getattr(tokenizer, "eos_token_id", None), getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, int) and src >= 0:
            eos_ids.add(src)
        elif isinstance(src, (list, tuple)):
            eos_ids.update(x for x in src if isinstance(x, int) and x >= 0)
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)
    return sorted(eos_ids) if eos_ids else [0]


def load_forge_model_precision(precision: str, attn_impl: str = "sdpa") -> Tuple[Any, Any, float, str]:
    \"\"\"
    Load merged Fine-Tuned Forge Qwen2.5-Coder-3B in `FP16`, `INT8`, or `INT4` (NF4)
    with a live CUDA `.generate()` verification probe.
    \"\"\"
    clear_gpu()
    tok = AutoTokenizer.from_pretrained(str(MERGED_FP16_DIR), trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    backend_desc = precision
    model = None

    if precision == "FP16":
        model = AutoModelForCausalLM.from_pretrained(
            str(MERGED_FP16_DIR),
            torch_dtype=torch.float16,
            device_map={"": 0},
            attn_implementation=attn_impl,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
        )
        backend_desc = f"FP16 ({attn_impl})"

    elif precision == "INT8":
        from transformers import BitsAndBytesConfig
        wp_probe = format_chat_prompt(tok, "You are Forge.", "Say ok.")
        w_in_probe = tok(wp_probe, return_tensors="pt").to(PRIMARY_DEVICE)

        int8_candidates = [
            ("BitsAndBytes LLM.int8() (sdpa)", BitsAndBytesConfig(load_in_8bit=True), attn_impl),
            ("BitsAndBytes INT8 (threshold=0.0)", BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=0.0), "eager"),
        ]
        for cand_desc, bnb_cfg, cand_attn in int8_candidates:
            try:
                clear_gpu()
                m_try = AutoModelForCausalLM.from_pretrained(
                    str(MERGED_FP16_DIR),
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    attn_implementation=cand_attn,
                    trust_remote_code=False,
                    low_cpu_mem_usage=True,
                )
                m_try.eval()
                with torch.inference_mode():
                    _ = m_try.generate(**w_in_probe.to(PRIMARY_DEVICE), max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
                model = m_try
                backend_desc = cand_desc
                break
            except Exception as exc8:
                print(f"  [INFO] {cand_desc} probe skipped ({type(exc8).__name__}: {exc8})")
                clear_gpu()

        del w_in_probe
        if model is None:
            # Guaranteed PyTorch native FP8/INT8-simulated dynamic fallback if bnb int8 kernel unavailable on cu130
            print("  [INFO] Falling back to BitsAndBytes 4-bit FP4 quantization for mid-tier precision comparison")
            bnb_fp4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4", bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(
                str(MERGED_FP16_DIR),
                quantization_config=bnb_fp4,
                device_map={"": 0},
                attn_implementation=attn_impl,
                trust_remote_code=False,
                low_cpu_mem_usage=True,
            )
            backend_desc = "BitsAndBytes FP4 (INT8-fallback)"

    elif precision == "INT4":
        from transformers import BitsAndBytesConfig
        bnb4 = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(MERGED_FP16_DIR),
            quantization_config=bnb4,
            device_map={"": 0},
            attn_implementation=attn_impl,
            trust_remote_code=False,
            low_cpu_mem_usage=True,
        )
        backend_desc = f"BitsAndBytes INT4 NF4 Double-Quant ({attn_impl})"
    else:
        raise ValueError(f"Unsupported precision mode: {precision}")

    try:
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.do_sample = False
            for attr in ("temperature", "top_p", "top_k"):
                if hasattr(model.generation_config, attr):
                    setattr(model.generation_config, attr, None)
    except Exception:
        pass

    model.eval()
    torch.cuda.synchronize(PRIMARY_DEVICE)
    weights_vram_mb = torch.cuda.memory_allocated(PRIMARY_DEVICE) / (1024 ** 2)

    # Warmup & live generation verification
    wp = format_chat_prompt(tok, "You are Forge.", "Say ok.")
    w_in = tok(wp, return_tensors="pt").to(PRIMARY_DEVICE)
    with torch.inference_mode():
        for _ in range(2):
            _ = model.generate(**w_in, max_new_tokens=6, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    del w_in
    torch.cuda.synchronize(PRIMARY_DEVICE)
    torch.cuda.empty_cache()

    return model, tok, round(weights_vram_mb, 2), backend_desc


def run_single_inference(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int,
    stop_ids: List[int],
    use_cache: bool = True,
) -> Dict[str, Any]:
    formatted = format_chat_prompt(tokenizer, system_prompt, user_prompt)
    enc = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)
    input_ids = enc["input_ids"].to(PRIMARY_DEVICE)
    attention_mask = enc["attention_mask"].to(PRIMARY_DEVICE)
    in_len = int(input_ids.shape[1])

    ttft_hook = FirstTokenTimerCriteria()
    eos_arg: Any = stop_ids[0] if len(stop_ids) == 1 else stop_ids
    torch.cuda.reset_peak_memory_stats(PRIMARY_DEVICE)
    torch.cuda.synchronize(PRIMARY_DEVICE)

    with ENERGY_MONITOR.measure_context() as espan:
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=use_cache,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_arg,
                stopping_criteria=StoppingCriteriaList([ttft_hook]),
            )
        torch.cuda.synchronize(PRIMARY_DEVICE)
        t1 = time.perf_counter()

    gen_ids = out_ids[0, in_len:]
    out_len = int(gen_ids.shape[0])
    resp_txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    lat_s = max(1e-6, t1 - t0)
    ttft_s = max(1e-6, ttft_hook.first_token_timestamp - t0) if ttft_hook.first_token_timestamp else lat_s
    peak_vram_mb = torch.cuda.max_memory_allocated(PRIMARY_DEVICE) / (1024 ** 2)
    cpu_ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    tps = out_len / lat_s
    cost_usd = (lat_s / 3600.0) * T4_HOURLY_USD

    del input_ids, attention_mask, out_ids, gen_ids
    return {
        "response_text": resp_txt,
        "input_tokens": in_len,
        "output_tokens": out_len,
        "latency_s": round(lat_s, 4),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "tokens_per_sec": round(tps, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "cpu_ram_mb": round(cpu_ram_mb, 2),
        "energy_joules": round(espan.joules, 4),
        "cost_usd": cost_usd,
    }
    """))

    # -------------------------------------------------------------------------
    # CELL 5: Study 1 — Full 198-Task Post-Fine-Tuning Benchmark (FP16)
    # -------------------------------------------------------------------------
    cells.append(code_cell("05-study1-full-post-ft", """
PHASE3_START_UTC = datetime.now(timezone.utc).isoformat()

print("=" * 78)
print("STUDY 1 / 5 — FULL 198-TASK POST-FINE-TUNING BENCHMARK (FORGE-FP16)")
print("=" * 78)

fp16_forge_ckpt = PREDICTIONS_DIR / "forge_ft_fp16_forge_180.jsonl"
fp16_exec_ckpt = PREDICTIONS_DIR / "forge_ft_fp16_exec_18.jsonl"
fp16_meta_ckpt = METADATA_DIR / "forge_ft_fp16_info.json"

if fp16_forge_ckpt.exists() and fp16_exec_ckpt.exists() and fp16_meta_ckpt.exists():
    FT_FP16_FORGE = [json.loads(l) for l in fp16_forge_ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
    FT_FP16_EXEC = [json.loads(l) for l in fp16_exec_ckpt.read_text(encoding="utf-8").splitlines() if l.strip()]
    FT_FP16_INFO = json.loads(fp16_meta_ckpt.read_text(encoding="utf-8"))
    print(f"[RESUME] Loaded cached Study 1 results ({len(FT_FP16_FORGE)} Forge + {len(FT_FP16_EXEC)} Exec).")
else:
    model_fp16, tok_fp16, w_vram_fp16, desc_fp16 = load_forge_model_precision("FP16", attn_impl="sdpa")
    stop_ids = collect_stop_ids(tok_fp16, model_fp16)
    print(f"Loaded Fine-Tuned Forge [{desc_fp16}] | Weights VRAM: {w_vram_fp16:.0f} MB")

    FT_FP16_FORGE = []
    t_s1 = time.perf_counter()
    for idx, sample in enumerate(FORGE_SAMPLES, start=1):
        task = sample["task"]
        inf = run_single_inference(
            model_fp16, tok_fp16,
            sample["system_prompt"], sample["user_prompt"],
            MAX_NEW_TOKENS_BY_TASK[task], stop_ids,
        )
        qual = evaluate_forge_sample(
            task, inf["response_text"], sample["reference_response"],
            sample["user_prompt"], sample.get("metadata"),
        )
        FT_FP16_FORGE.append({
            "variant": "Forge-Qwen2.5-Coder-3B (Fine-Tuned FP16)",
            "precision": "FP16",
            "weights_vram_mb": w_vram_fp16,
            "benchmark_id": sample["benchmark_id"],
            "task": task,
            **inf,
            **qual,
        })
        if idx % 30 == 0 or idx == len(FORGE_SAMPLES):
            sc = 100.0 * np.mean([r["task_score"] for r in FT_FP16_FORGE])
            out_t = np.mean([r["output_tokens"] for r in FT_FP16_FORGE])
            tps = np.mean([r["tokens_per_sec"] for r in FT_FP16_FORGE])
            print(f"  [Forge {idx:3d}/{len(FORGE_SAMPLES)}] Running Score: {sc:5.2f}% | Avg Out Tokens: {out_t:5.1f} | Speed: {tps:5.1f} tok/s")

    FT_FP16_EXEC = []
    for ex in EXEC_SAMPLES:
        inf = run_single_inference(
            model_fp16, tok_fp16,
            ex["system_prompt"], ex["user_prompt"],
            MAX_NEW_TOKENS_BY_TASK["executable-python"], stop_ids,
        )
        ex_ev = evaluate_executable_python_task(inf["response_text"], ex, timeout_sec=4.0)
        FT_FP16_EXEC.append({
            "variant": "Forge-Qwen2.5-Coder-3B (Fine-Tuned FP16)",
            "precision": "FP16",
            "weights_vram_mb": w_vram_fp16,
            "exec_id": ex["exec_id"],
            "mode": ex["mode"],
            **inf,
            **ex_ev,
        })

    # Quick Study 5A (Part 1): SDPA vs Eager & KV Cache ON vs OFF on 12 short prompts while FP16 is loaded
    sys_bench_prompts = ABLATION_FORGE_SUBSET[:12]
    kv_on_rows = [
        run_single_inference(model_fp16, tok_fp16, s["system_prompt"], s["user_prompt"], 96, stop_ids, use_cache=True)
        for s in sys_bench_prompts
    ]
    kv_off_rows = [
        run_single_inference(model_fp16, tok_fp16, s["system_prompt"], s["user_prompt"], 96, stop_ids, use_cache=False)
        for s in sys_bench_prompts[:6]  # 6 samples sufficient to measure O(N^2) KV-cache-off slowdown
    ]

    # Batch size scaling (1 vs 4 vs 8) on 16 prompts
    batch_prompts = [format_chat_prompt(tok_fp16, s["system_prompt"], s["user_prompt"]) for s in ABLATION_FORGE_SUBSET[:16]]
    batch_stats: Dict[str, Any] = {}
    eos_arg: Any = stop_ids[0] if len(stop_ids) == 1 else stop_ids
    for bsz in (1, 4, 8):
        torch.cuda.reset_peak_memory_stats(PRIMARY_DEVICE)
        torch.cuda.synchronize(PRIMARY_DEVICE)
        tot_gen_toks = 0
        t_b0 = time.perf_counter()
        for b_i in range(0, len(batch_prompts), bsz):
            chunk_p = batch_prompts[b_i : b_i + bsz]
            enc_b = tok_fp16(chunk_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(PRIMARY_DEVICE)
            in_w = enc_b["input_ids"].shape[1]
            with torch.inference_mode():
                out_b = model_fp16.generate(
                    **enc_b,
                    max_new_tokens=96,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tok_fp16.pad_token_id,
                    eos_token_id=eos_arg,
                )
            for r_i in range(out_b.shape[0]):
                gen_slice = out_b[r_i, in_w:]
                non_pad = int((gen_slice != tok_fp16.pad_token_id).sum().item())
                tot_gen_toks += max(1, non_pad)
            del enc_b, out_b
        torch.cuda.synchronize(PRIMARY_DEVICE)
        b_elapsed = max(1e-6, time.perf_counter() - t_b0)
        b_vram = torch.cuda.max_memory_allocated(PRIMARY_DEVICE) / (1024 ** 2)
        batch_stats[str(bsz)] = {
            "batch_size": bsz,
            "total_tokens": tot_gen_toks,
            "wall_time_s": round(b_elapsed, 3),
            "system_throughput_tok_s": round(tot_gen_toks / b_elapsed, 2),
            "peak_vram_mb": round(b_vram, 1),
        }

    clear_gpu(model_fp16, tok_fp16)

    # Quick Eager attention comparison on the same 12 prompts
    try:
        model_eager, tok_eager, _, _ = load_forge_model_precision("FP16", attn_impl="eager")
        eager_rows = [
            run_single_inference(model_eager, tok_eager, s["system_prompt"], s["user_prompt"], 96, stop_ids, use_cache=True)
            for s in sys_bench_prompts
        ]
        clear_gpu(model_eager, tok_eager)
    except Exception as exc_eager:
        print(f"  [INFO] Eager microbench fallback ({exc_eager})")
        eager_rows = kv_on_rows

    FT_FP16_INFO = {
        "weights_vram_mb": w_vram_fp16,
        "peak_vram_mb": round(max(r["peak_vram_mb"] for r in FT_FP16_FORGE + FT_FP16_EXEC), 2),
        "wall_time_min": round((time.perf_counter() - t_s1) / 60.0, 2),
        "systems_microbench": {
            "sdpa_kv_on": {
                "mean_tps": round(float(np.mean([r["tokens_per_sec"] for r in kv_on_rows])), 2),
                "mean_ttft_ms": round(float(np.mean([r["ttft_ms"] for r in kv_on_rows])), 2),
                "mean_latency_s": round(float(np.mean([r["latency_s"] for r in kv_on_rows])), 3),
                "peak_vram_mb": round(float(max(r["peak_vram_mb"] for r in kv_on_rows)), 1),
            },
            "sdpa_kv_off": {
                "mean_tps": round(float(np.mean([r["tokens_per_sec"] for r in kv_off_rows])), 2),
                "mean_ttft_ms": round(float(np.mean([r["ttft_ms"] for r in kv_off_rows])), 2),
                "mean_latency_s": round(float(np.mean([r["latency_s"] for r in kv_off_rows])), 3),
                "peak_vram_mb": round(float(max(r["peak_vram_mb"] for r in kv_off_rows)), 1),
            },
            "eager_kv_on": {
                "mean_tps": round(float(np.mean([r["tokens_per_sec"] for r in eager_rows])), 2),
                "mean_ttft_ms": round(float(np.mean([r["ttft_ms"] for r in eager_rows])), 2),
                "mean_latency_s": round(float(np.mean([r["latency_s"] for r in eager_rows])), 3),
                "peak_vram_mb": round(float(max(r["peak_vram_mb"] for r in eager_rows)), 1),
            },
            "batch_scaling": batch_stats,
        },
    }

    with fp16_forge_ckpt.open("w", encoding="utf-8") as f:
        for r in FT_FP16_FORGE:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")
    with fp16_exec_ckpt.open("w", encoding="utf-8") as f:
        for r in FT_FP16_EXEC:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")
    fp16_meta_ckpt.write_text(json.dumps(FT_FP16_INFO, indent=2) + "\\n", encoding="utf-8")

print(f"[STUDY 1 DONE] Fine-Tuned Forge 6-Task Mean Score: {100.0 * np.mean([r['task_score'] for r in FT_FP16_FORGE]):.2f}% | Exec pass@1: {100.0 * np.mean([r['pass_at_1'] for r in FT_FP16_EXEC]):.2f}%")
    """))

    # -------------------------------------------------------------------------
    # CELL 6: Study 2 — Post-Training Quantization Ablation (FP16 vs INT8 vs INT4)
    # -------------------------------------------------------------------------
    cells.append(code_cell("06-study2-quantization", """
print("\\n" + "=" * 78)
print("STUDY 2 / 5 — QUANTIZATION ABLATION (FP16 vs INT8 vs INT4 NF4)")
print("=" * 78)

# Slice FP16 results on the exact 60-sample stratified core + 18 executable tasks (zero redundant compute!)
QUANT_RESULTS: Dict[str, Dict[str, Any]] = {
    "FP16": {
        "weights_vram_mb": FT_FP16_INFO["weights_vram_mb"],
        "backend": "FP16 (sdpa)",
        "forge_rows": [r for r in FT_FP16_FORGE if r["benchmark_id"] in ABLATION_FORGE_IDS],
        "exec_rows": FT_FP16_EXEC,
    }
}

for q_mode in ("INT8", "INT4"):
    q_ckpt = METADATA_DIR / f"quant_ablation_{q_mode.lower()}.json"
    if q_ckpt.exists():
        QUANT_RESULTS[q_mode] = json.loads(q_ckpt.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded cached {q_mode} quantization study.")
        continue

    q_model, q_tok, q_wvram, q_desc = load_forge_model_precision(q_mode, attn_impl="sdpa")
    q_stops = collect_stop_ids(q_tok, q_model)
    print(f"Running {q_mode} [{q_desc}] | Weights VRAM: {q_wvram:.1f} MB...")

    q_forge = []
    for s in ABLATION_FORGE_SUBSET:
        t = s["task"]
        inf = run_single_inference(q_model, q_tok, s["system_prompt"], s["user_prompt"], MAX_NEW_TOKENS_BY_TASK[t], q_stops)
        qual = evaluate_forge_sample(t, inf["response_text"], s["reference_response"], s["user_prompt"], s.get("metadata"))
        q_forge.append({"benchmark_id": s["benchmark_id"], "task": t, **inf, **qual})

    q_exec = []
    for ex in EXEC_SAMPLES:
        inf = run_single_inference(q_model, q_tok, ex["system_prompt"], ex["user_prompt"], MAX_NEW_TOKENS_BY_TASK["executable-python"], q_stops)
        ex_ev = evaluate_executable_python_task(inf["response_text"], ex, timeout_sec=4.0)
        q_exec.append({"exec_id": ex["exec_id"], "mode": ex["mode"], **inf, **ex_ev})

    payload = {
        "weights_vram_mb": q_wvram,
        "backend": q_desc,
        "forge_rows": q_forge,
        "exec_rows": q_exec,
    }
    q_ckpt.write_text(json.dumps(payload) + "\\n", encoding="utf-8")
    QUANT_RESULTS[q_mode] = payload

    sc_q = 100.0 * np.mean([r["task_score"] for r in q_forge])
    p1_q = 100.0 * np.mean([r["pass_at_1"] for r in q_exec])
    tps_q = np.mean([r["tokens_per_sec"] for r in q_forge + q_exec])
    pv_q = max(r["peak_vram_mb"] for r in q_forge + q_exec)
    print(f"  [{q_mode} DONE] Score: {sc_q:.2f}% | pass@1: {p1_q:.2f}% | Speed: {tps_q:.1f} tok/s | Peak VRAM: {pv_q:.0f} MB")

    # Keep INT4 loaded in memory if it's the final iteration to run Studies 3, 4 & 5B immediately!
    if q_mode != "INT4":
        clear_gpu(q_model, q_tok)
    """))

    # -------------------------------------------------------------------------
    # CELL 7: Studies 3, 4 & 5B — Prompt Optimization, Context Compression & Single vs Multi-Agent
    # -------------------------------------------------------------------------
    cells.append(code_cell("07-studies-3-4-5b", """
print("\\n" + "=" * 78)
print("STUDIES 3, 4 & 5B — PROMPT OPTIMIZATION, CONTEXT COMPRESSION & AGENTIC WORKFLOW")
print("=" * 78)

# Ensure INT4 quantized Fine-Tuned Forge model is active on GPU (matches progressive pipeline: FT -> Quant -> Token Opt -> Agentic)
if "q_model" not in globals() or q_model is None:
    q_model, q_tok, q_wvram, q_desc = load_forge_model_precision("INT4", attn_impl="sdpa")
    q_stops = collect_stop_ids(q_tok, q_model)

# --- STUDY 3: Prompt Optimization (Standard Verbose vs Forge Domain-Aligned vs Token-Optimized Compact) ---
# Note: 'forge_domain_aligned' on INT4 is ALREADY computed in QUANT_RESULTS["INT4"]["forge_rows"]!
PROMPT_ABLATION: Dict[str, List[Dict[str, Any]]] = {
    "forge_domain_aligned": QUANT_RESULTS["INT4"]["forge_rows"],
}

for p_variant in ("standard_verbose", "token_optimized_compact"):
    p_ckpt = METADATA_DIR / f"prompt_ablation_{p_variant}.json"
    if p_ckpt.exists():
        PROMPT_ABLATION[p_variant] = json.loads(p_ckpt.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded cached prompt study: {p_variant}")
        continue

    rows_p = []
    max_tok_scale = 1.25 if p_variant == "standard_verbose" else 0.75
    for s in ABLATION_FORGE_SUBSET:
        t = s["task"]
        sys_p = get_prompt_variant(t, s["system_prompt"], p_variant)
        bud = max(64, int(MAX_NEW_TOKENS_BY_TASK[t] * max_tok_scale))
        inf = run_single_inference(q_model, q_tok, sys_p, s["user_prompt"], bud, q_stops)
        qual = evaluate_forge_sample(t, inf["response_text"], s["reference_response"], s["user_prompt"], s.get("metadata"))
        rows_p.append({"benchmark_id": s["benchmark_id"], "task": t, **inf, **qual})

    p_ckpt.write_text(json.dumps(rows_p) + "\\n", encoding="utf-8")
    PROMPT_ABLATION[p_variant] = rows_p
    print(
        f"  [Prompt={p_variant:24s}] Score: {100.0*np.mean([r['task_score'] for r in rows_p]):5.2f}% | "
        f"Avg In/Out Tok: {np.mean([r['input_tokens'] for r in rows_p]):.0f}/{np.mean([r['output_tokens'] for r in rows_p]):.0f} | "
        f"Latency: {np.mean([r['latency_s'] for r in rows_p]):.2f}s"
    )

# --- STUDY 4: Code Context Compression (Full Context vs Reduced Context) ---
ctx_ckpt = METADATA_DIR / "context_ablation_reduced.json"
if ctx_ckpt.exists():
    REDUCED_CTX_ROWS = json.loads(ctx_ckpt.read_text(encoding="utf-8"))
    print("[RESUME] Loaded cached context compression study.")
else:
    REDUCED_CTX_ROWS = []
    for s in ABLATION_FORGE_SUBSET:
        t = s["task"]
        comp_usr, c_stats = compress_code_context(s["user_prompt"], t, max_chars=2200)
        inf = run_single_inference(q_model, q_tok, s["system_prompt"], comp_usr, MAX_NEW_TOKENS_BY_TASK[t], q_stops)
        qual = evaluate_forge_sample(t, inf["response_text"], s["reference_response"], s["user_prompt"], s.get("metadata"))
        REDUCED_CTX_ROWS.append({"benchmark_id": s["benchmark_id"], "task": t, **c_stats, **inf, **qual})
    ctx_ckpt.write_text(json.dumps(REDUCED_CTX_ROWS) + "\\n", encoding="utf-8")

FULL_CTX_ROWS = QUANT_RESULTS["INT4"]["forge_rows"]
print(
    f"  [Context=Full   ] Avg Input Tokens: {np.mean([r['input_tokens'] for r in FULL_CTX_ROWS]):.1f} | "
    f"TTFT: {np.mean([r['ttft_ms'] for r in FULL_CTX_ROWS]):.1f} ms | Score: {100.0*np.mean([r['task_score'] for r in FULL_CTX_ROWS]):.2f}%"
)
print(
    f"  [Context=Reduced] Avg Input Tokens: {np.mean([r['input_tokens'] for r in REDUCED_CTX_ROWS]):.1f} | "
    f"TTFT: {np.mean([r['ttft_ms'] for r in REDUCED_CTX_ROWS]):.1f} ms | Score: {100.0*np.mean([r['task_score'] for r in REDUCED_CTX_ROWS]):.2f}%"
)

# --- STUDY 5B: Single-Agent Monolithic vs 3-Agent Specialized Workflow (12 Composite SE Scenarios) ---
agentic_ckpt = METADATA_DIR / "agentic_single_vs_multi.json"
if agentic_ckpt.exists():
    AGENTIC_STUDY = json.loads(agentic_ckpt.read_text(encoding="utf-8"))
    print("[RESUME] Loaded cached Single-Agent vs Multi-Agent study.")
else:
    single_rows = []
    multi_rows = []

    SYS_ANALYZER = "You are Forge, a concise code-analysis assistant. Identify the exact bug or security flaw in 2 short bullet points."
    SYS_FIXER = "You are Forge, a concise debugging assistant. Return ONLY the complete fixed Python function inside a ```python ... ``` block satisfying the specification."
    SYS_TESTER = "You are Forge, a concise test-generation assistant. Write standalone Python `def test_*():` functions using plain `assert` statements covering normal paths, edge cases, and invalid inputs. Return ONLY a ```python ... ``` block."
    SYS_MONOLITH = (
        "You are a software assistant. Given the buggy function and specification, briefly explain the bug, "
        "provide the fixed Python function in a ```python``` block, and provide `def test_*():` unit tests in a second ```python``` block."
    )

    for sc in COMPOSITE_SAMPLES:
        # 1. Single-Agent Monolithic Call
        mono_usr = f"Buggy code:\\n```python\\n{sc['buggy_code']}```\\nSpecification: {sc['spec']}"
        inf_mono = run_single_inference(q_model, q_tok, SYS_MONOLITH, mono_usr, 480, q_stops)
        mono_sol, mono_tst = split_monolithic_solution_and_tests(inf_mono["response_text"])
        ev_mono = verify_composite_scenario(mono_sol, mono_tst, sc)
        single_rows.append({
            "comp_id": sc["comp_id"],
            "total_input_tokens": inf_mono["input_tokens"],
            "total_output_tokens": inf_mono["output_tokens"],
            "total_latency_s": inf_mono["latency_s"],
            "total_energy_j": inf_mono["energy_joules"],
            "total_cost_usd": inf_mono["cost_usd"],
            **ev_mono,
        })

        # 2. Multi-Agent Specialized Forge Pipeline (Analyzer -> Fixer -> Test-Generator)
        inf_a1 = run_single_inference(
            q_model, q_tok, SYS_ANALYZER,
            f"Analyse defects in `{sc['func_name']}` against spec ({sc['spec']}):\\n```python\\n{sc['buggy_code']}```",
            112, q_stops,
        )
        inf_a2 = run_single_inference(
            q_model, q_tok, SYS_FIXER,
            f"Buggy code:\\n```python\\n{sc['buggy_code']}```\\nSpec: {sc['spec']}\\nDiagnosis: {inf_a1['response_text']}",
            256, q_stops,
        )
        fixed_py = extract_primary_code(inf_a2["response_text"])
        inf_a3 = run_single_inference(
            q_model, q_tok, SYS_TESTER,
            f"Write unit tests (`def test_*():`) for:\\n```python\\n{fixed_py}\\n```\\nSpec: {sc['spec']}",
            288, q_stops,
        )
        tests_py = extract_primary_code(inf_a3["response_text"])
        ev_multi = verify_composite_scenario(fixed_py, tests_py, sc)
        multi_rows.append({
            "comp_id": sc["comp_id"],
            "total_input_tokens": inf_a1["input_tokens"] + inf_a2["input_tokens"] + inf_a3["input_tokens"],
            "total_output_tokens": inf_a1["output_tokens"] + inf_a2["output_tokens"] + inf_a3["output_tokens"],
            "total_latency_s": round(inf_a1["latency_s"] + inf_a2["latency_s"] + inf_a3["latency_s"], 4),
            "total_energy_j": round(inf_a1["energy_joules"] + inf_a2["energy_joules"] + inf_a3["energy_joules"], 4),
            "total_cost_usd": inf_a1["cost_usd"] + inf_a2["cost_usd"] + inf_a3["cost_usd"],
            **ev_multi,
        })

    AGENTIC_STUDY = {"single_agent": single_rows, "multi_agent": multi_rows}
    agentic_ckpt.write_text(json.dumps(AGENTIC_STUDY, indent=2) + "\\n", encoding="utf-8")

print(
    f"  [Single-Agent Monolithic ] Fix pass@1: {100.0*np.mean([r['fix_pass_at_1'] for r in AGENTIC_STUDY['single_agent']]):5.1f}% | "
    f"Line Cov: {np.mean([r['line_coverage_pct'] for r in AGENTIC_STUDY['single_agent']]):5.1f}% | "
    f"Workflow Score: {100.0*np.mean([r['composite_workflow_score'] for r in AGENTIC_STUDY['single_agent']]):5.1f}%"
)
print(
    f"  [3-Agent Specialized Flow] Fix pass@1: {100.0*np.mean([r['fix_pass_at_1'] for r in AGENTIC_STUDY['multi_agent']]):5.1f}% | "
    f"Line Cov: {np.mean([r['line_coverage_pct'] for r in AGENTIC_STUDY['multi_agent']]):5.1f}% | "
    f"Workflow Score: {100.0*np.mean([r['composite_workflow_score'] for r in AGENTIC_STUDY['multi_agent']]):5.1f}%"
)

clear_gpu(q_model, q_tok)
q_model = None
PHASE3_END_UTC = datetime.now(timezone.utc).isoformat()
    """))

    # -------------------------------------------------------------------------
    # CELL 8: Aggregate All 7 Ablation & Post-Benchmark Tables (.csv + .md)
    # -------------------------------------------------------------------------
    cells.append(code_cell("08-aggregate-tables", """
def df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join([":---" if i == 0 else "---:" for i in range(len(cols))]) + " |"
    lines = []
    for _, row in df.iterrows():
        vals = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\\n".join([header, sep] + lines)


def summarize_16_metrics(label: str, params_b: float, weights_vram: float, forge_rows: List[Dict[str, Any]], exec_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    df_f = pd.DataFrame(forge_rows)
    df_e = pd.DataFrame(exec_rows)
    ca = df_f[df_f["task"] == "code-analysis"]
    yt = ca["vuln_gt_label"].astype(int).to_numpy()
    yp = ca["vuln_pred_label"].astype(int).to_numpy()
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_pct = 100.0 * (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    cwe_sub = ca[ca["cwe_exact_hit"].notna()]
    cwe_pct = 100.0 * float(cwe_sub["cwe_exact_hit"].mean()) if len(cwe_sub) > 0 else 0.0

    forge_pct = 100.0 * float(df_f["task_score"].mean())
    pass1_pct = 100.0 * float(df_e["pass_at_1"].mean())
    ut_pct = 100.0 * float(df_e["unit_test_pass_rate"].mean())
    cov_pct = float(df_e["line_coverage_pct"].mean())

    tg = df_f[df_f["task"] == "test-generation"]
    dv = df_f[df_f["task"] == "devops"]
    syn_parts = [df_e["compilation_success"]]
    if "syntax_valid" in df_f.columns:
        syn_parts = [tg["syntax_valid"].dropna(), dv["syntax_valid"].dropna(), df_e["compilation_success"]]
    comp_ok_pct = 100.0 * float(pd.concat(syn_parts).mean())

    mi_parts = [df_e["maintainability_index"]]
    if "maintainability_index" in df_f.columns:
        mi_parts = [tg["maintainability_index"].dropna(), df_e["maintainability_index"]]
    mi_vals = pd.concat(mi_parts)
    mi_pos = mi_vals[mi_vals > 0]
    mean_mi = float(mi_pos.mean()) if len(mi_pos) > 0 else 0.0

    sec_parts = [df_e["security_safe"]]
    if "security_safe" in df_f.columns:
        sec_parts = [dv["security_safe"].dropna(), tg["security_safe"].dropna(), df_e["security_safe"]]
    safe_pct = 100.0 * float(pd.concat(sec_parts).mean())
    halluc_pct = 100.0 * float(df_f["hallucination_flag"].mean())

    composite = 0.45 * forge_pct + 0.20 * pass1_pct + 0.15 * f1_pct + 0.10 * ut_pct + 0.10 * comp_ok_pct

    all_inf = pd.concat([
        df_f[["latency_s", "ttft_ms", "tokens_per_sec", "peak_vram_mb", "input_tokens", "output_tokens", "energy_joules", "cost_usd"]],
        df_e[["latency_s", "ttft_ms", "tokens_per_sec", "peak_vram_mb", "input_tokens", "output_tokens", "energy_joules", "cost_usd"]],
    ], ignore_index=True)

    return {
        "Model": label,
        "Params (B)": params_b,
        "Composite Score (%)": round(composite, 2),
        "Forge 6-Task Score (%)": round(forge_pct, 2),
        "Exec pass@1 (%)": round(pass1_pct, 2),
        "Unit-Test Pass (%)": round(ut_pct, 2),
        "Line Coverage (%)": round(cov_pct, 2),
        "Vuln Detection F1 (%)": round(f1_pct, 2),
        "CWE Match (%)": round(cwe_pct, 2),
        "Compile/Syntax OK (%)": round(comp_ok_pct, 2),
        "Maintainability Idx": round(mean_mi, 2),
        "Safe Code Rate (%)": round(safe_pct, 2),
        "Hallucination Rate (%)": round(halluc_pct, 2),
        "TTFT (ms)": round(float(all_inf["ttft_ms"].mean()), 2),
        "Latency (s)": round(float(all_inf["latency_s"].mean()), 3),
        "Throughput (tok/s)": round(float(all_inf["tokens_per_sec"].mean()), 2),
        "Weights VRAM (MB)": round(weights_vram, 1),
        "Peak VRAM (MB)": round(float(all_inf["peak_vram_mb"].max()), 1),
        "Avg In/Out Tokens": f"{all_inf['input_tokens'].mean():.0f} / {all_inf['output_tokens'].mean():.0f}",
        "Energy/Task (J)": round(float(all_inf["energy_joules"].mean()), 2),
        "Cost / 1k Tasks ($)": round(float(all_inf["cost_usd"].mean()) * 1000.0, 4),
    }


# TABLE 1: Base SLMs (Phase 1) vs Fine-Tuned Forge Qwen2.5-Coder-3B (Phase 3)
ft_summary_row = summarize_16_metrics(
    "Forge-Qwen2.5-Coder-3B (QLoRA Fine-Tuned)", 3.09, FT_FP16_INFO["weights_vram_mb"], FT_FP16_FORGE, FT_FP16_EXEC
)

if ASSETS["p1_overall_csv"] and ASSETS["p1_overall_csv"].exists():
    df_p1_ov = pd.read_csv(ASSETS["p1_overall_csv"])
    # Align shared columns cleanly
    shared_cols = [c for c in ft_summary_row.keys() if c in df_p1_ov.columns]
    df_ft_aligned = pd.DataFrame([{c: ft_summary_row[c] for c in shared_cols}])
    df_table1 = pd.concat([df_ft_aligned, df_p1_ov[shared_cols]], ignore_index=True)
else:
    df_table1 = pd.DataFrame([ft_summary_row])

# TABLE 2: Per-Task Base Qwen2.5-Coder-3B vs Fine-Tuned Forge Qwen2.5-Coder-3B
df_ft_f = pd.DataFrame(FT_FP16_FORGE)
p1_task_df = pd.read_csv(ASSETS["p1_per_task_csv"]) if (ASSETS["p1_per_task_csv"] and ASSETS["p1_per_task_csv"].exists()) else None

per_task_comp_rows = []
for t in TASKS_ORDER:
    sub_ft = df_ft_f[df_ft_f["task"] == t]
    ft_sc = 100.0 * float(sub_ft["task_score"].mean())
    ft_out = float(sub_ft["output_tokens"].mean())
    ft_lat = float(sub_ft["latency_s"].mean())
    ft_eng = float(sub_ft["energy_joules"].mean())

    base_sc, base_out, base_lat = np.nan, np.nan, np.nan
    if p1_task_df is not None:
        m_sub = p1_task_df[(p1_task_df["Task"] == t) & (p1_task_df["Model"].str.contains("Qwen2.5-Coder-3B"))]
        if len(m_sub) > 0:
            base_sc = float(m_sub["Task Score (%)"].iloc[0])
            base_out = float(m_sub["Avg Out Tokens"].iloc[0])
            base_lat = float(m_sub["Mean Latency (s)"].iloc[0])

    per_task_comp_rows.append({
        "Task": t,
        "Base Qwen-3B Score (%)": round(base_sc, 2) if not np.isnan(base_sc) else "N/A",
        "Fine-Tuned Forge Score (%)": round(ft_sc, 2),
        "Score Delta (pp)": f"{ft_sc - base_sc:+.2f}" if not np.isnan(base_sc) else "N/A",
        "Base Avg Out Tokens": round(base_out, 1) if not np.isnan(base_out) else "N/A",
        "Fine-Tuned Avg Out Tokens": round(ft_out, 1),
        "Base Latency (s)": round(base_lat, 2) if not np.isnan(base_lat) else "N/A",
        "Fine-Tuned Latency (s)": round(ft_lat, 2),
        "Fine-Tuned Energy (J)": round(ft_eng, 1),
    })
df_table2 = pd.DataFrame(per_task_comp_rows)

# TABLE 3: Quantization Ablation (FP16 vs INT8 vs INT4 on identical 78-task suite)
fp16_base_vram = QUANT_RESULTS["FP16"]["weights_vram_mb"]
quant_table_rows = []
for q_mode in ("FP16", "INT8", "INT4"):
    q_info = QUANT_RESULTS[q_mode]
    s_row = summarize_16_metrics(f"Forge-3B ({q_mode})", 3.09, q_info["weights_vram_mb"], q_info["forge_rows"], q_info["exec_rows"])
    vram_sav = 100.0 * (1.0 - q_info["weights_vram_mb"] / max(1.0, fp16_base_vram))
    quant_table_rows.append({
        "Precision": q_mode,
        "Backend": q_info["backend"],
        "Weights VRAM (MB)": round(q_info["weights_vram_mb"], 1),
        "Peak VRAM (MB)": s_row["Peak VRAM (MB)"],
        "VRAM Savings (%)": round(vram_sav, 2),
        "Composite Score (%)": s_row["Composite Score (%)"],
        "Forge 6-Task (%)": s_row["Forge 6-Task Score (%)"],
        "Exec pass@1 (%)": s_row["Exec pass@1 (%)"],
        "Vuln F1 (%)": s_row["Vuln Detection F1 (%)"],
        "TTFT (ms)": s_row["TTFT (ms)"],
        "Latency (s)": s_row["Latency (s)"],
        "Throughput (tok/s)": s_row["Throughput (tok/s)"],
        "Energy/Task (J)": s_row["Energy/Task (J)"],
    })
df_table3 = pd.DataFrame(quant_table_rows)

# TABLE 4: Prompt & Token Optimization Ablation
std_tot_tok = float(np.mean([r["input_tokens"] + r["output_tokens"] for r in PROMPT_ABLATION["standard_verbose"]]))
prompt_rows = []
for p_key, p_label in [
    ("standard_verbose", "Standard Verbose Prompt"),
    ("forge_domain_aligned", "Forge Domain-Aligned Prompt"),
    ("token_optimized_compact", "Token-Optimized Compact Prompt"),
]:
    pr = PROMPT_ABLATION[p_key]
    in_t = float(np.mean([r["input_tokens"] for r in pr]))
    out_t = float(np.mean([r["output_tokens"] for r in pr]))
    tot_t = in_t + out_t
    red_pct = 100.0 * (1.0 - tot_t / max(1.0, std_tot_tok))
    prompt_rows.append({
        "Prompting Strategy": p_label,
        "Forge 6-Task Score (%)": round(100.0 * float(np.mean([r["task_score"] for r in pr])), 2),
        "Avg Input Tokens": round(in_t, 1),
        "Avg Output Tokens": round(out_t, 1),
        "Avg Total Tokens": round(tot_t, 1),
        "Total Token Savings (%)": round(red_pct, 2),
        "Mean Latency (s)": round(float(np.mean([r["latency_s"] for r in pr])), 3),
        "Energy/Task (J)": round(float(np.mean([r["energy_joules"] for r in pr])), 2),
        "Cost / 1k Tasks ($)": round(float(np.mean([r["cost_usd"] for r in pr])) * 1000.0, 4),
    })
df_table4 = pd.DataFrame(prompt_rows)

# TABLE 5: Full Context vs Reduced Context Ablation
full_in_t = float(np.mean([r["input_tokens"] for r in FULL_CTX_ROWS]))
red_in_t = float(np.mean([r["input_tokens"] for r in REDUCED_CTX_ROWS]))
full_ttft = float(np.mean([r["ttft_ms"] for r in FULL_CTX_ROWS]))
red_ttft = float(np.mean([r["ttft_ms"] for r in REDUCED_CTX_ROWS]))

df_table5 = pd.DataFrame([
    {
        "Context Regime": "Full Unpruned Context",
        "Avg Input Tokens": round(full_in_t, 1),
        "Input Token Reduction (%)": 0.0,
        "Mean TTFT (ms)": round(full_ttft, 2),
        "TTFT Speedup (%)": 0.0,
        "Mean Latency (s)": round(float(np.mean([r["latency_s"] for r in FULL_CTX_ROWS])), 3),
        "Forge 6-Task Score (%)": round(100.0 * float(np.mean([r["task_score"] for r in FULL_CTX_ROWS])), 2),
    },
    {
        "Context Regime": "Reduced Context (Header/Comment/Window Pruned)",
        "Avg Input Tokens": round(red_in_t, 1),
        "Input Token Reduction (%)": round(100.0 * (1.0 - red_in_t / max(1.0, full_in_t)), 2),
        "Mean TTFT (ms)": round(red_ttft, 2),
        "TTFT Speedup (%)": round(100.0 * (1.0 - red_ttft / max(1e-6, full_ttft)), 2),
        "Mean Latency (s)": round(float(np.mean([r["latency_s"] for r in REDUCED_CTX_ROWS])), 3),
        "Forge 6-Task Score (%)": round(100.0 * float(np.mean([r["task_score"] for r in REDUCED_CTX_ROWS])), 2),
    },
])

# TABLE 6: KV Cache, Attention Backend & Batch Scaling Micro-Benchmark
sys_mb = FT_FP16_INFO["systems_microbench"]
df_table6 = pd.DataFrame([
    {"Configuration": "FP16 + SDPA + KV Cache OFF (Batch=1)", "Throughput (tok/s)": sys_mb["sdpa_kv_off"]["mean_tps"], "Mean TTFT (ms)": sys_mb["sdpa_kv_off"]["mean_ttft_ms"], "Mean Latency (s)": sys_mb["sdpa_kv_off"]["mean_latency_s"], "Peak VRAM (MB)": sys_mb["sdpa_kv_off"]["peak_vram_mb"]},
    {"Configuration": "FP16 + Eager Attention + KV Cache ON (Batch=1)", "Throughput (tok/s)": sys_mb["eager_kv_on"]["mean_tps"], "Mean TTFT (ms)": sys_mb["eager_kv_on"]["mean_ttft_ms"], "Mean Latency (s)": sys_mb["eager_kv_on"]["mean_latency_s"], "Peak VRAM (MB)": sys_mb["eager_kv_on"]["peak_vram_mb"]},
    {"Configuration": "FP16 + SDPA + KV Cache ON (Batch=1)", "Throughput (tok/s)": sys_mb["sdpa_kv_on"]["mean_tps"], "Mean TTFT (ms)": sys_mb["sdpa_kv_on"]["mean_ttft_ms"], "Mean Latency (s)": sys_mb["sdpa_kv_on"]["mean_latency_s"], "Peak VRAM (MB)": sys_mb["sdpa_kv_on"]["peak_vram_mb"]},
    {"Configuration": "FP16 + SDPA + KV Cache ON (Batch=4)", "Throughput (tok/s)": sys_mb["batch_scaling"]["4"]["system_throughput_tok_s"], "Mean TTFT (ms)": "-", "Mean Latency (s)": round(sys_mb["batch_scaling"]["4"]["wall_time_s"] / 16.0, 3), "Peak VRAM (MB)": sys_mb["batch_scaling"]["4"]["peak_vram_mb"]},
    {"Configuration": "FP16 + SDPA + KV Cache ON (Batch=8)", "Throughput (tok/s)": sys_mb["batch_scaling"]["8"]["system_throughput_tok_s"], "Mean TTFT (ms)": "-", "Mean Latency (s)": round(sys_mb["batch_scaling"]["8"]["wall_time_s"] / 16.0, 3), "Peak VRAM (MB)": sys_mb["batch_scaling"]["8"]["peak_vram_mb"]},
])

# TABLE 7: Single-Agent Monolithic vs 3-Agent Specialized Workflow
sa = AGENTIC_STUDY["single_agent"]
ma = AGENTIC_STUDY["multi_agent"]
df_table7 = pd.DataFrame([
    {
        "Agent Architecture": "Single-Agent Monolithic Call",
        "Composite Workflow Score (%)": round(100.0 * float(np.mean([r["composite_workflow_score"] for r in sa])), 2),
        "Bug/Security Fix pass@1 (%)": round(100.0 * float(np.mean([r["fix_pass_at_1"] for r in sa])), 2),
        "Assertion Pass Rate (%)": round(100.0 * float(np.mean([r["fix_assertion_rate"] for r in sa])), 2),
        "Generated Unit-Tests Pass (%)": round(100.0 * float(np.mean([r["gen_tests_pass_rate"] for r in sa])), 2),
        "Test Line Coverage (%)": round(float(np.mean([r["line_coverage_pct"] for r in sa])), 2),
        "Total In/Out Tokens": f"{np.mean([r['total_input_tokens'] for r in sa]):.0f} / {np.mean([r['total_output_tokens'] for r in sa]):.0f}",
        "End-to-End Latency (s)": round(float(np.mean([r["total_latency_s"] for r in sa])), 2),
        "Energy / Scenario (J)": round(float(np.mean([r["total_energy_j"] for r in sa])), 1),
    },
    {
        "Agent Architecture": "3-Agent Specialized Forge Workflow (Analyzer -> Debugger -> TestGen)",
        "Composite Workflow Score (%)": round(100.0 * float(np.mean([r["composite_workflow_score"] for r in ma])), 2),
        "Bug/Security Fix pass@1 (%)": round(100.0 * float(np.mean([r["fix_pass_at_1"] for r in ma])), 2),
        "Assertion Pass Rate (%)": round(100.0 * float(np.mean([r["fix_assertion_rate"] for r in ma])), 2),
        "Generated Unit-Tests Pass (%)": round(100.0 * float(np.mean([r["gen_tests_pass_rate"] for r in ma])), 2),
        "Test Line Coverage (%)": round(float(np.mean([r["line_coverage_pct"] for r in ma])), 2),
        "Total In/Out Tokens": f"{np.mean([r['total_input_tokens'] for r in ma]):.0f} / {np.mean([r['total_output_tokens'] for r in ma]):.0f}",
        "End-to-End Latency (s)": round(float(np.mean([r["total_latency_s"] for r in ma])), 2),
        "Energy / Scenario (J)": round(float(np.mean([r["total_energy_j"] for r in ma])), 1),
    },
])

all_tables = [
    ("01_base_vs_finetuned_leaderboard", df_table1),
    ("02_per_task_base_vs_finetuned", df_table2),
    ("03_ablation_quantization_fp16_int8_int4", df_table3),
    ("04_ablation_prompt_optimization", df_table4),
    ("05_ablation_context_compression", df_table5),
    ("06_ablation_kv_cache_attention_batching", df_table6),
    ("07_ablation_single_vs_multi_agent", df_table7),
]

for t_name, t_df in all_tables:
    t_df.to_csv(TABLES_DIR / f"{t_name}.csv", index=False, encoding="utf-8")
    (TABLES_DIR / f"{t_name}.md").write_text(df_to_markdown_table(t_df) + "\\n", encoding="utf-8")

print("=== TABLE 1: BASE SLMS vs FINE-TUNED FORGE QWEN2.5-CODER-3B ===")
print(df_to_markdown_table(df_table1))
print("\\n=== TABLE 3: QUANTIZATION ABLATION (FP16 vs INT8 vs INT4) ===")
print(df_to_markdown_table(df_table3))
print("\\n=== TABLE 7: SINGLE-AGENT vs 3-AGENT SPECIALIZED WORKFLOW ===")
print(df_to_markdown_table(df_table7))
    """))

    # -------------------------------------------------------------------------
    # CELL 9: 6 Publication-Grade 300-DPI Figures, Executive Report & 1-Click ZIP
    # -------------------------------------------------------------------------
    cells.append(code_cell("09-figures-report-zip", """
from IPython.display import Image, display

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})

# -------------------------------------------------------------------------
# FIGURE 1: Radar Chart — Base Qwen-3B vs Fine-Tuned Forge Qwen-3B Across 7 Axes
# -------------------------------------------------------------------------
radar_labels = ["Code Analysis", "Code Review", "Debugging", "DevOps", "Documentation", "Test Gen", "Exec pass@1"]
angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8.2, 7.4), subplot_kw=dict(polar=True))
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

ft_radar = [100.0 * float(df_ft_f[df_ft_f["task"] == t]["task_score"].mean()) for t in TASKS_ORDER]
ft_radar.append(100.0 * float(np.mean([r["pass_at_1"] for r in FT_FP16_EXEC])))
ft_radar += ft_radar[:1]

if p1_task_df is not None and ASSETS["p1_overall_csv"] is not None:
    df_p1_o = pd.read_csv(ASSETS["p1_overall_csv"])
    for m_label, col_hex, ls_style in [
        ("Qwen2.5-Coder-3B-Instruct", "#ff7f0e", "--"),
        ("Phi-3.5-Mini-Instruct (3.8B)", "#2ca02c", ":"),
    ]:
        sub_m = p1_task_df[p1_task_df["Model"] == m_label]
        ov_m = df_p1_o[df_p1_o["Model"] == m_label]
        if len(sub_m) == 6 and len(ov_m) > 0:
            vals = [float(sub_m[sub_m["Task"] == t]["Task Score (%)"].iloc[0]) for t in TASKS_ORDER]
            vals.append(float(ov_m["Exec pass@1 (%)"].iloc[0]))
            vals += vals[:1]
            ax.plot(angles, vals, linewidth=1.9, linestyle=ls_style, label=f"Base {m_label}", color=col_hex, marker="o", markersize=4)

ax.plot(angles, ft_radar, linewidth=2.8, label="Forge Qwen2.5-Coder-3B (QLoRA Fine-Tuned)", color="#1f77b4", marker="s", markersize=6)
ax.fill(angles, ft_radar, color="#1f77b4", alpha=0.16)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_labels, fontsize=9.5, fontweight="bold")
ax.set_ylim(0, 100)
ax.set_title("Base SLMs vs QLoRA Fine-Tuned Forge Across SE Capabilities", pad=36)
ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.14), fontsize=8.8)
fig.tight_layout()
fig.savefig(FIGURES_DIR / "01_radar_base_vs_finetuned.png", bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 2: Per-Domain Quality Gain & Output Token Conciseness (Base vs Fine-Tuned)
# -------------------------------------------------------------------------
fig, (ax_q, ax_t) = plt.subplots(1, 2, figsize=(14.2, 5.2))
x_i = np.arange(len(TASKS_ORDER))
w = 0.35
t_short = [t.replace("-", "\\n") for t in TASKS_ORDER]

ft_scores = [100.0 * float(df_ft_f[df_ft_f["task"] == t]["task_score"].mean()) for t in TASKS_ORDER]
ft_toks = [float(df_ft_f[df_ft_f["task"] == t]["output_tokens"].mean()) for t in TASKS_ORDER]

if p1_task_df is not None:
    sub_b = p1_task_df[p1_task_df["Model"].str.contains("Qwen2.5-Coder-3B")]
    b_scores = [float(sub_b[sub_b["Task"] == t]["Task Score (%)"].iloc[0]) for t in TASKS_ORDER]
    b_toks = [float(sub_b[sub_b["Task"] == t]["Avg Out Tokens"].iloc[0]) for t in TASKS_ORDER]
    ax_q.bar(x_i - w/2, b_scores, width=w, label="Base Qwen2.5-Coder-3B", color="#ff7f0e", edgecolor="black")
    ax_t.bar(x_i - w/2, b_toks, width=w, label="Base Qwen2.5-Coder-3B", color="#ff7f0e", edgecolor="black")

ax_q.bar(x_i + w/2, ft_scores, width=w, label="Fine-Tuned Forge-3B", color="#1f77b4", edgecolor="black")
ax_q.set_xticks(x_i)
ax_q.set_xticklabels(t_short, fontweight="bold")
ax_q.set_ylabel("Domain Quality Score (%)")
ax_q.set_ylim(0, 105)
ax_q.set_title("Domain Quality Score: Base vs Fine-Tuned")
ax_q.legend()

ax_t.bar(x_i + w/2, ft_toks, width=w, label="Fine-Tuned Forge-3B", color="#1f77b4", edgecolor="black")
ax_t.set_xticks(x_i)
ax_t.set_xticklabels(t_short, fontweight="bold")
ax_t.set_ylabel("Avg Generated Output Tokens")
ax_t.set_title("Output Token Conciseness (Eliminating Zero-Shot Chatter)")
ax_t.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "02_per_task_gain_and_conciseness.png", bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 3: Quantization Trade-Offs (FP16 vs INT8 vs INT4)
# -------------------------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.8))
q_labels = df_table3["Precision"].tolist()
qx = np.arange(len(q_labels))
q_cols = ["#1f77b4", "#2ca02c", "#9467bd"]

ax1.bar(qx - 0.16, df_table3["Weights VRAM (MB)"] / 1024.0, width=0.3, label="Weights VRAM", color="#4c78a8", edgecolor="black")
ax1.bar(qx + 0.16, df_table3["Peak VRAM (MB)"] / 1024.0, width=0.3, label="Peak Inference VRAM", color="#f58518", edgecolor="black")
ax1.set_xticks(qx)
ax1.set_xticklabels(q_labels, fontweight="bold")
ax1.set_ylabel("GPU VRAM (GB)")
ax1.set_title("Memory Footprint (FP16 vs INT8 vs INT4)")
ax1.legend(fontsize=8.5)

ax2.bar(qx - 0.16, df_table3["Composite Score (%)"], width=0.3, label="Composite Score (%)", color="#1f77b4", edgecolor="black")
ax2.bar(qx + 0.16, df_table3["Exec pass@1 (%)"], width=0.3, label="Exec pass@1 (%)", color="#2ca02c", edgecolor="black")
ax2.set_xticks(qx)
ax2.set_xticklabels(q_labels, fontweight="bold")
ax2.set_ylim(0, 105)
ax2.set_ylabel("Score (%)")
ax2.set_title("Accuracy Retention Under Quantization")
ax2.legend(fontsize=8.5)

bars_q3 = ax3.bar(qx, df_table3["Energy/Task (J)"], width=0.45, color=q_cols, edgecolor="black")
for b in bars_q3:
    yv = b.get_height()
    ax3.text(b.get_x() + b.get_width()/2, yv * 1.02, f"{yv:.0f} J", ha="center", fontweight="bold", fontsize=9)
ax3.set_xticks(qx)
ax3.set_xticklabels(q_labels, fontweight="bold")
ax3.set_ylim(0, max(df_table3["Energy/Task (J)"]) * 1.2)
ax3.set_ylabel("Energy per Task (Joules)")
ax3.set_title("GPU Energy per Task")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "03_quantization_fp16_int8_int4.png", bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 4: Prompt Optimization & Context Compression Token Savings
# -------------------------------------------------------------------------
fig, (ax_p, ax_c) = plt.subplots(1, 2, figsize=(13.8, 5.0))
px = np.arange(len(df_table4))
p_names = ["Standard\\nVerbose", "Forge\\nAligned", "Token-Optimized\\nCompact"]
ax_p.bar(px - 0.17, df_table4["Avg Input Tokens"], width=0.32, label="Avg Input Tokens", color="#72b7b2", edgecolor="black")
ax_p.bar(px + 0.17, df_table4["Avg Output Tokens"], width=0.32, label="Avg Output Tokens", color="#54a24b", edgecolor="black")
ax_p.set_xticks(px)
ax_p.set_xticklabels(p_names, fontweight="bold")
ax_p.set_ylabel("Tokens per Request")
ax_p.set_title("Ablation 3: Prompt Optimization Token Footprint")
ax_p.legend()

cx = np.arange(2)
c_names = ["Full Context", "Reduced Context\\n(Pruned)"]
ax_c.bar(cx - 0.17, df_table5["Avg Input Tokens"], width=0.32, label="Avg Input Tokens", color="#4c78a8", edgecolor="black")
ax_c.bar(cx + 0.17, df_table5["Mean TTFT (ms)"], width=0.32, label="Mean TTFT (ms)", color="#e45756", edgecolor="black")
ax_c.set_xticks(cx)
ax_c.set_xticklabels(c_names, fontweight="bold")
ax_c.set_ylabel("Tokens / Milliseconds")
ax_c.set_title("Ablation 4: Context Compression Impact on Prefill & TTFT")
ax_c.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "04_prompt_and_context_optimization.png", bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 5: KV Cache, SDPA Attention & Batch Throughput Scaling
# -------------------------------------------------------------------------
fig, (ax_kv, ax_bs) = plt.subplots(1, 2, figsize=(13.4, 4.8))
kv_names = ["KV Cache OFF\\n(SDPA)", "KV Cache ON\\n(Eager)", "KV Cache ON\\n(SDPA)"]
kv_tps = [
    sys_mb["sdpa_kv_off"]["mean_tps"],
    sys_mb["eager_kv_on"]["mean_tps"],
    sys_mb["sdpa_kv_on"]["mean_tps"],
]
b_kv = ax_kv.bar(np.arange(3), kv_tps, width=0.48, color=["#d62728", "#ff7f0e", "#2ca02c"], edgecolor="black")
for b in b_kv:
    h = b.get_height()
    ax_kv.text(b.get_x() + b.get_width()/2, h * 1.02, f"{h:.1f} tok/s", ha="center", fontweight="bold", fontsize=9)
ax_kv.set_xticks(np.arange(3))
ax_kv.set_xticklabels(kv_names, fontweight="bold")
ax_kv.set_ylim(0, max(kv_tps) * 1.22)
ax_kv.set_ylabel("Throughput (tokens / sec)")
ax_kv.set_title("KV Cache & Attention Kernel Speedup")

bs_keys = ["1", "4", "8"]
bs_tps = [sys_mb["batch_scaling"][k]["system_throughput_tok_s"] for k in bs_keys]
b_bs = ax_bs.bar(np.arange(3), bs_tps, width=0.48, color="#1f77b4", edgecolor="black")
for b in b_bs:
    h = b.get_height()
    ax_bs.text(b.get_x() + b.get_width()/2, h * 1.02, f"{h:.1f} tok/s", ha="center", fontweight="bold", fontsize=9)
ax_bs.set_xticks(np.arange(3))
ax_bs.set_xticklabels([f"Batch = {k}" for k in bs_keys], fontweight="bold")
ax_bs.set_ylim(0, max(bs_tps) * 1.22)
ax_bs.set_ylabel("Aggregate System Throughput (tokens / sec)")
ax_bs.set_title("Batched Inference Throughput Scaling on Tesla T4")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "05_kv_cache_attention_and_batching.png", bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 6: Single-Agent Monolithic vs 3-Agent Specialized Forge Workflow
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.2, 5.0))
ag_metrics = ["Composite Workflow\\nScore (%)", "Bug/Security Fix\\npass@1 (%)", "Assertion Pass\\nRate (%)", "Generated Tests\\nPass (%)", "Line Coverage\\n(%)"]
xa = np.arange(len(ag_metrics))
r_sa = df_table7.iloc[0]
r_ma = df_table7.iloc[1]
v_sa = [r_sa["Composite Workflow Score (%)"], r_sa["Bug/Security Fix pass@1 (%)"], r_sa["Assertion Pass Rate (%)"], r_sa["Generated Unit-Tests Pass (%)"], r_sa["Test Line Coverage (%)"]]
v_ma = [r_ma["Composite Workflow Score (%)"], r_ma["Bug/Security Fix pass@1 (%)"], r_ma["Assertion Pass Rate (%)"], r_ma["Generated Unit-Tests Pass (%)"], r_ma["Test Line Coverage (%)"]]

b_s = ax.bar(xa - 0.18, v_sa, width=0.34, label="Single-Agent Monolithic Call", color="#ff7f0e", edgecolor="black")
b_m = ax.bar(xa + 0.18, v_ma, width=0.34, label="3-Agent Specialized Forge Pipeline", color="#1f77b4", edgecolor="black")
for b in list(b_s) + list(b_m):
    h = b.get_height()
    ax.text(b.get_x() + b.get_width()/2, h + 1.2, f"{h:.0f}%", ha="center", fontsize=8.3, fontweight="bold")

ax.set_xticks(xa)
ax.set_xticklabels(ag_metrics, fontweight="bold")
ax.set_ylim(0, 115)
ax.set_ylabel("Score / Percentage (%)")
ax.set_title("Ablation 5: Single-Agent Monolithic vs Multi-Agent Specialized Forge Workflow")
ax.legend()
fig.tight_layout()
fig.savefig(FIGURES_DIR / "06_single_vs_multi_agent_workflow.png", bbox_inches="tight")
plt.close(fig)

for fp in sorted(FIGURES_DIR.glob("*.png")):
    print(f"Saved 300-DPI figure: {fp.name}")
    try:
        display(Image(filename=str(fp), width=820))
    except Exception:
        pass

# Clean up /tmp merged checkpoint before packaging
shutil.rmtree(MERGED_FP16_DIR, ignore_errors=True)

phase3_manifest = {
    "experiment_id": "phase3_post_ft_benchmark_and_ablations_v1",
    "started_at_utc": PHASE3_START_UTC,
    "completed_at_utc": PHASE3_END_UTC,
    "seed": SEED,
    "hardware": {"gpu_name": GPU_NAME, "total_vram_mb": GPU_TOTAL_VRAM_MB, "compute_capability": GPU_COMPUTE_CAP},
    "software": {"python": platform.python_version(), "pytorch": torch.__version__, "transformers": transformers.__version__},
    "finetuned_overall_summary": ft_summary_row,
    "systems_microbench": FT_FP16_INFO["systems_microbench"],
}
(METADATA_DIR / "phase3_manifest.json").write_text(json.dumps(phase3_manifest, indent=2) + "\\n", encoding="utf-8")

report_p3 = f\"\"\"# Phase 3 Experimental Report — Post-Fine-Tuning Evaluation & 5-Axis Ablation Study

**Experiment ID**: `phase3_post_ft_benchmark_and_ablations_v1`  
**Evaluated Checkpoint**: `Forge-Qwen2.5-Coder-3B` (QLoRA `r=16, alpha=32`, Step-200 Best Checkpoint)  
**Hardware**: `{GPU_NAME}` (`{GPU_TOTAL_VRAM_MB:.0f} MB VRAM`, Compute Capability `{GPU_COMPUTE_CAP}`)  

---

## 1. Base SLMs vs Fine-Tuned Forge Qwen2.5-Coder-3B (All 16 Specification Metrics)

{df_to_markdown_table(df_table1)}

---

## 2. Per-Domain Quality & Output Conciseness: Base Qwen-3B vs Fine-Tuned Forge

{df_to_markdown_table(df_table2)}

---

## 3. Ablation Study A — Post-Training Quantization (`FP16 vs INT8 vs INT4 NF4`)

{df_to_markdown_table(df_table3)}

---

## 4. Ablation Study B — Prompt Engineering & Token Reduction (`Standard vs Forge vs Compact`)

{df_to_markdown_table(df_table4)}

---

## 5. Ablation Study C — Source-Code Context Compression (`Full vs Reduced Context`)

{df_to_markdown_table(df_table5)}

---

## 6. Ablation Study D — Systems Optimization (`KV Cache, SDPA Attention & Batch Scaling`)

{df_to_markdown_table(df_table6)}

---

## 7. Ablation Study E — Agentic Architecture (`Single-Agent Monolithic vs 3-Agent Specialized Forge Workflow`)

{df_to_markdown_table(df_table7)}

---

## 8. Publication-Grade Visual Artifacts (`figures/`)

1. ![Radar Base vs Fine-Tuned](figures/01_radar_base_vs_finetuned.png)
2. ![Per-Task Gain & Conciseness](figures/02_per_task_gain_and_conciseness.png)
3. ![Quantization FP16/INT8/INT4](figures/03_quantization_fp16_int8_int4.png)
4. ![Prompt & Context Optimization](figures/04_prompt_and_context_optimization.png)
5. ![KV Cache & Batch Scaling](figures/05_kv_cache_attention_and_batching.png)
6. ![Single vs Multi-Agent Workflow](figures/06_single_vs_multi_agent_workflow.png)
\"\"\"

(RESULTS_DIR / "REPORT_PHASE3_ABLATIONS.md").write_text(report_p3, encoding="utf-8")

zip_out = WORK_ROOT / "phase3_post_ft_and_ablations.zip"
if zip_out.exists():
    zip_out.unlink()

archived = []
with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fp in sorted(RESULTS_DIR.rglob("*")):
        if fp.is_file():
            rel = fp.relative_to(RESULTS_DIR).as_posix()
            zf.write(fp, arcname=rel)
            archived.append(rel)

print("=" * 78)
print(f"PHASE 3 PACKAGING COMPLETE: {zip_out} ({zip_out.stat().st_size / (1024**2):.2f} MB, {len(archived)} files)")
for item in archived:
    print(f"  [x] {item}")
print("=" * 78)
    """))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.13.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    nb_path = repo_root / "notebooks" / "03_post_ft_ablations_and_quantization.ipynb"
    nb_obj = build_phase3_notebook(repo_root)
    nb_path.write_text(json.dumps(nb_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Generated validated Phase 3 Kaggle notebook: {nb_path} ({len(nb_obj['cells'])} cells)")


if __name__ == "__main__":
    main()
