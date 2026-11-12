#!/usr/bin/env python3
"""
Generator for `notebooks/01_first_slm_benchmark.ipynb`.

Embeds `src/benchmark/evaluators.py` verbatim so the Kaggle notebook is 100%
self-contained, compiles every code cell via `ast.parse` before writing, and
produces a valid Jupyter nbformat v4 notebook ready for Kaggle GPU T4 x2.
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
    # Compile-check every Python cell at build time (strip IPython magics if any)
    py_only = "\n".join(
        ln for ln in clean.splitlines() if not ln.lstrip().startswith(("!", "%"))
    )
    try:
        ast.parse(py_only, filename=f"<cell:{cell_id}>")
    except SyntaxError as exc:
        raise SyntaxError(f"Syntax error in notebook cell '{cell_id}': {exc}") from exc

    lines = clean.splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook(repo_root: Path) -> Dict[str, Any]:
    evaluators_src = (repo_root / "src" / "benchmark" / "evaluators.py").read_text(encoding="utf-8")
    # Strip future annotations import so cell can combine cleanly anywhere
    evaluators_src = evaluators_src.replace("from __future__ import annotations\n", "")

    cells: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # CELL 0: Header & Engineering Specification
    # -------------------------------------------------------------------------
    cells.append(md_cell("00-header", """
# Phase 1 — Reproducible Baseline Benchmark of Small Language Models (SLMs) for Software Engineering, Testing & DevOps

**Project**: *Efficient Small Language Models for Intelligent Software Engineering, Testing and DevOps*  
**Stage**: `Phase 1 / 4` — Zero-Shot Baseline Evaluation (Pre-Fine-Tuning)  
**Target Hardware**: Kaggle `GPU T4 x2` (pinned to `cuda:0` — single NVIDIA Tesla T4 16 GB VRAM, Turing `sm_75`, FP16 Tensor Cores)

---

### Candidate Small Language Models Evaluated
| Model Slug | Hugging Face Checkpoint | Architecture / Family | Parameters | Precision | Strategic Role |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `qwen2.5-coder-3b` | `Qwen/Qwen2.5-Coder-3B-Instruct` | Qwen2.5-Coder | `3.09 B` | `FP16` | Primary code-specialized SLM candidate for Phase 2 QLoRA & local Ollama deployment |
| `phi-3.5-mini` | `microsoft/Phi-3.5-mini-instruct` | Microsoft Phi-3.5 | `3.82 B` | `FP16` | Reasoning & general SLM baseline explicitly required by specification |
| `deepseek-coder-1.3b` | `deepseek-ai/deepseek-coder-1.3b-instruct` | DeepSeek-Coder | `1.35 B` | `FP16` | Ultra-compact coding SLM lower-bound baseline |

### Evaluation Coverage (All 16 Specification Metrics)
1. **6 Specialized Forge Software Engineering Domains (`180` stratified test samples, `30/task`)**:
   - `code-analysis` (*PrimeVul* balanced 50/50 vulnerability & CWE detection: **Precision, Recall, F1, Specificity**)
   - `code-review` (*GitHub CodeReview* PR diff actionable review & identifier grounding)
   - `debugging` (Issue root-cause diagnosis, target file localization & unified diff structure)
   - `devops` (*NL2SH-ALFA* natural language to safe, syntactically valid Bash command)
   - `documentation` (*CodeSearchNet* grounded developer documentation & API hallucination check)
   - `test-generation` (*TestGenEval* unit test AST compilation, assertion density, Maintainability Index & static coverage)
2. **Executable Python SE Micro-Suite (`18` self-contained coding, bug-fixing & unit-testing tasks)**:
   - Sandboxed subprocess execution measuring genuine **`pass@1`**, **`Compilation/Execution Success`**, **`Unit-Test Pass Rate`**, and **`Line Test Coverage (%)`**.
3. **Hardware Telemetry & Efficiency**:
   - CUDA-synchronized **`Time-to-First-Token (TTFT)`**, **`End-to-End Latency`**, **`Throughput (tokens/s)`**, **`Weights & Peak GPU VRAM (MB)`**, **`CPU RAM (MB)`**, **`Input/Output Token Counts`**, **`Cloud GPU Cost ($/1k tasks)`**, and **`GPU Energy Consumption (Joules & Wh)`** via NVIDIA NVML power integration.

> **Kaggle Pre-Flight Checklist**:
> 1. Right sidebar $\\rightarrow$ **Accelerator**: `GPU T4 x2`
> 2. Right sidebar $\\rightarrow$ **Internet**: `ON`
> 3. Right sidebar $\\rightarrow$ **Input**: Attach your `se-slm-benchmark-v1` dataset (`se_slm_benchmark_bundle.zip`)
> 4. When complete, download **`/kaggle/working/first_benchmark_results.zip`** (single archive containing all CSV/Markdown tables, 300-DPI PNG figures, raw predictions, and `REPORT_FIRST_BENCHMARK.md`).
    """))

    # -------------------------------------------------------------------------
    # CELL 1: Environment Setup, Safe Optional Packages & Hardware Check
    # -------------------------------------------------------------------------
    cells.append(code_cell("01-env-setup", """
import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import threading
import time
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

# Restrict tokenizer thread contention and avoid CUDA memory fragmentation
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def install_lightweight_optional_packages() -> Dict[str, bool]:
    \"\"\"
    Install lightweight static-analysis and NVML telemetry packages WITHOUT
    touching Kaggle's pre-compiled PyTorch, CUDA, Transformers, or NumPy wheels.
    \"\"\"
    optional_pkgs = [
        ("radon", "radon"),
        ("pynvml", "nvidia-ml-py"),
        ("psutil", "psutil"),
    ]
    status: Dict[str, bool] = {}
    for import_name, pip_name in optional_pkgs:
        try:
            __import__(import_name)
            status[import_name] = True
        except ImportError:
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "--quiet", "--no-input", pip_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                __import__(import_name)
                status[import_name] = True
            except Exception:
                status[import_name] = False
    return status

OPTIONAL_DEPS = install_lightweight_optional_packages()

import numpy as np
import pandas as pd
import psutil
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Enforce strict determinism across Python, NumPy, and CUDA
SEED = 20261107
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise RuntimeError(
        "CRITICAL: No CUDA GPU detected! In Kaggle Notebook Options (right sidebar), "
        "please set Accelerator -> 'GPU T4 x2' and restart the session."
    )

PRIMARY_DEVICE = torch.device("cuda:0")
GPU_PROPS = torch.cuda.get_device_properties(0)
GPU_NAME = GPU_PROPS.name
GPU_TOTAL_VRAM_MB = round(GPU_PROPS.total_memory / (1024 ** 2), 1)
GPU_COMPUTE_CAP = f"{GPU_PROPS.major}.{GPU_PROPS.minor}"

print("=" * 78)
print("PHASE 1 SLM BENCHMARK — ENVIRONMENT & HARDWARE DIAGNOSTICS")
print("=" * 78)
print(f"Python Version       : {platform.python_version()}")
print(f"PyTorch Version      : {torch.__version__} (CUDA {torch.version.cuda})")
print(f"Transformers Version : {transformers.__version__}")
print(f"Detected GPUs        : {torch.cuda.device_count()} (Pinned to cuda:0 for accurate single-GPU telemetry)")
print(f"Primary GPU Model    : {GPU_NAME} ({GPU_TOTAL_VRAM_MB:.0f} MB VRAM, Compute Capability {GPU_COMPUTE_CAP})")
print(f"Optional Telemetry   : {OPTIONAL_DEPS}")
if GPU_PROPS.major < 7:
    print("[WARNING] Pascal GPU (e.g. P100) detected. NVIDIA T4 (sm_75) is strongly recommended!")
print("=" * 78)
    """))

    # -------------------------------------------------------------------------
    # CELL 2: Output Folder Architecture & Automatic Dataset Discovery
    # -------------------------------------------------------------------------
    cells.append(code_cell("02-data-discovery", """
# Configure output directory structure inside /kaggle/working (or ./kaggle_working locally)
WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./kaggle_working")
RESULTS_DIR = WORK_ROOT / "first_benchmark_results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METADATA_DIR = RESULTS_DIR / "metadata"

for d in (RESULTS_DIR, TABLES_DIR, FIGURES_DIR, PREDICTIONS_DIR, METADATA_DIR):
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_benchmark_files() -> Tuple[Path, Path, Optional[Path]]:
    \"\"\"
    Automatically locate `se_benchmark_v1.jsonl` and `se_executable_eval_v1.jsonl`
    anywhere inside `/kaggle/input` (including inside zip archives if uploaded raw)
    or local repository paths.
    \"\"\"
    search_roots = [
        Path("/kaggle/input"),
        Path("./data/benchmark"),
        Path("../data/benchmark"),
        WORK_ROOT / "_extracted_input",
    ]

    # First check direct unpacked files
    for root in search_roots:
        if not root.exists():
            continue
        matches = list(root.rglob("se_benchmark_v1.jsonl"))
        if matches:
            forge_p = matches[0]
            parent = forge_p.parent
            exec_matches = list(parent.glob("se_executable_eval_v1.jsonl")) or list(root.rglob("se_executable_eval_v1.jsonl"))
            if not exec_matches:
                raise FileNotFoundError(f"Found {forge_p}, but missing se_executable_eval_v1.jsonl!")
            manifest_matches = list(parent.glob("benchmark_manifest.json")) or list(root.rglob("benchmark_manifest.json"))
            return forge_p, exec_matches[0], (manifest_matches[0] if manifest_matches else None)

    # Fallback: check if a .zip bundle exists unextracted inside /kaggle/input
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for zpath in kaggle_in.rglob("*.zip"):
            with zipfile.ZipFile(zpath, "r") as zf:
                if "se_benchmark_v1.jsonl" in zf.namelist():
                    extract_dir = WORK_ROOT / "_extracted_input"
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    zf.extractall(extract_dir)
                    return (
                        extract_dir / "se_benchmark_v1.jsonl",
                        extract_dir / "se_executable_eval_v1.jsonl",
                        extract_dir / "benchmark_manifest.json" if (extract_dir / "benchmark_manifest.json").exists() else None,
                    )

    raise FileNotFoundError(
        "Could not locate `se_benchmark_v1.jsonl` in `/kaggle/input`!\\n"
        "HOW TO FIX:\\n"
        "  1. Upload `data/kaggle_upload/se_slm_benchmark_bundle.zip` as a Kaggle Dataset.\\n"
        "  2. Click '+ Add Input' in the right sidebar of this Kaggle Notebook and attach it."
    )


FORGE_BENCH_PATH, EXEC_BENCH_PATH, MANIFEST_PATH = discover_benchmark_files()

FORGE_SAMPLES: List[Dict[str, Any]] = [
    json.loads(line) for line in FORGE_BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()
]
EXEC_SAMPLES: List[Dict[str, Any]] = [
    json.loads(line) for line in EXEC_BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()
]

BENCHMARK_MANIFEST: Dict[str, Any] = {}
if MANIFEST_PATH and MANIFEST_PATH.exists():
    BENCHMARK_MANIFEST = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_hash = BENCHMARK_MANIFEST.get("forge_benchmark", {}).get("sha256")
    actual_hash = sha256_file(FORGE_BENCH_PATH)
    if expected_hash and expected_hash == actual_hash:
        print(f"[INTEGRITY OK] SHA-256 verified for {FORGE_BENCH_PATH.name}: {actual_hash[:16]}...")

task_counts = pd.Series([s["task"] for s in FORGE_SAMPLES]).value_counts().sort_index()
exec_counts = pd.Series([s["mode"] for s in EXEC_SAMPLES]).value_counts().sort_index()

print(f"Loaded Forge Benchmark Suite : {len(FORGE_SAMPLES)} samples from {FORGE_BENCH_PATH}")
for t_name, cnt in task_counts.items():
    print(f"  - {t_name:18s}: {cnt} samples")
print(f"Loaded Executable SE Suite   : {len(EXEC_SAMPLES)} tasks from {EXEC_BENCH_PATH}")
for m_name, cnt in exec_counts.items():
    print(f"  - {m_name:18s}: {cnt} tasks")
    """))

    # -------------------------------------------------------------------------
    # CELL 3: Domain & Sandboxed Execution Evaluators + Built-In Self-Test
    # -------------------------------------------------------------------------
    cell3_code = evaluators_src.strip() + "\n\n" + textwrap.dedent("""
def _run_evaluator_self_test() -> None:
    \"\"\"Quick 0.2s sanity check verifying all 6 domain evaluators & subprocess sandbox before downloading models.\"\"\"
    r1 = evaluate_forge_sample(
        "code-analysis",
        "Summary: Likely security vulnerability: CWE-125 (Out-of-bounds Read).",
        "Summary: Likely security vulnerability: CWE-125.",
        "int f(char *p) { return p[999]; }",
        {"label": 1, "cwe": ["CWE-125"]},
    )
    assert r1["vuln_correct"] == 1 and r1["cwe_exact_hit"] == 1

    r2 = evaluate_forge_sample(
        "devops",
        "```bash\\nmongod --port 27017\\n```",
        "```bash\\nmongod --port port\\n```",
        "Specify the port to listen on",
    )
    assert r2["command_binary_match"] == 1 and r2["security_safe"] == 1

    r_exec = evaluate_executable_python_task(
        "```python\\ndef add_two(a, b):\\n    return a + b\\n```",
        {"mode": "code_generation", "assertions": ["assert add_two(2, 3) == 5", "assert add_two(-1, 1) == 0"]},
    )
    assert r_exec["pass_at_1"] == 1 and r_exec["line_coverage_pct"] == 100.0
    print("[SELF-TEST OK] All 6 Forge domain evaluators and isolated Python execution sandbox verified.")

_run_evaluator_self_test()
    """).strip()
    cells.append(code_cell("03-evaluators", cell3_code))

    # -------------------------------------------------------------------------
    # CELL 4: Hardware-Synchronized Inference Engine, Exact TTFT & NVML Energy
    # -------------------------------------------------------------------------
    cells.append(code_cell("04-inference-engine", """
# Experiment Model Matrix & Generation Configuration
MODEL_CONFIGS: List[Dict[str, Any]] = [
    {
        "slug": "qwen2.5-coder-3b",
        "display_name": "Qwen2.5-Coder-3B-Instruct",
        "hf_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "family": "Qwen2.5-Coder",
        "params_b": 3.09,
        "trust_remote_code": False,
        "color": "#1f77b4",
    },
    {
        "slug": "phi-3.5-mini",
        "display_name": "Phi-3.5-Mini-Instruct (3.8B)",
        "hf_id": "microsoft/Phi-3.5-mini-instruct",
        "family": "Microsoft Phi",
        "params_b": 3.82,
        "trust_remote_code": False,
        "color": "#2ca02c",
    },
    {
        "slug": "deepseek-coder-1.3b",
        "display_name": "DeepSeek-Coder-1.3B-Instruct",
        "hf_id": "deepseek-ai/deepseek-coder-1.3b-instruct",
        "family": "DeepSeek-Coder",
        "params_b": 1.35,
        "trust_remote_code": False,
        "color": "#ff7f0e",
    },
]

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

# Reference Cloud T4 GPU on-demand hourly price ($0.35/hr on AWS g4dn.xlarge / GCP T4)
T4_HOURLY_USD = 0.35
T4_TDP_WATTS = 70.0


class FirstTokenTimerCriteria(StoppingCriteria):
    \"\"\"
    Captures exact CUDA-synchronized Time-to-First-Token (TTFT) inside `model.generate()`
    right after the prefill forward pass emits token #1, adding zero thread/GIL overhead.
    \"\"\"
    def __init__(self) -> None:
        super().__init__()
        self.first_token_timestamp: Optional[float] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        if self.first_token_timestamp is None:
            torch.cuda.synchronize(PRIMARY_DEVICE)
            self.first_token_timestamp = time.perf_counter()
        return False


class GPUEnergyMonitor:
    \"\"\"
    Integrates real GPU board power draw P(t) over inference duration (Joules = Watt * sec)
    using NVIDIA NVML (`pynvml`) at 10 Hz, with calibrated TDP fallback if driver restricts query.
    \"\"\"
    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self.nvml_handle = None
        self.nvml_available = False
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self.pynvml = pynvml
            self.nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            # Test power query once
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
        return T4_TDP_WATTS * 0.78  # Active FP16 inference load estimate on T4 if NVML restricted

    def measure_context(self) -> "_EnergySpan":
        return _EnergySpan(self)


class _EnergySpan:
    def __init__(self, monitor: GPUEnergyMonitor) -> None:
        self.monitor = monitor
        self.samples: List[Tuple[float, float]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.joules: float = 0.0
        self.avg_watts: float = 0.0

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
        # Trapezoidal integration of P(t) dt
        energy_j = 0.0
        for i in range(1, len(self.samples)):
            dt = max(0.0, self.samples[i][0] - self.samples[i - 1][0])
            p_mid = 0.5 * (self.samples[i][1] + self.samples[i - 1][1])
            energy_j += p_mid * dt
        duration = max(1e-6, t1 - self.t0)
        self.joules = energy_j
        self.avg_watts = energy_j / duration


ENERGY_MONITOR = GPUEnergyMonitor(device_index=0)
print(f"GPU Energy Telemetry : {'Hardware NVML Sensor Active' if ENERGY_MONITOR.nvml_available else 'Calibrated T4 TDP Model'}")


def format_chat_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    \"\"\"
    Format `[system, user]` messages using the model's native Jinja chat_template,
    with automatic fallback if a template rejects the `system` role.
    \"\"\"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            merged_messages = [
                {"role": "user", "content": f"{system_prompt}\\n\\n{user_prompt}"}
            ]
            try:
                return tokenizer.apply_chat_template(
                    merged_messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
    return f"### System:\\n{system_prompt}\\n\\n### Instruction:\\n{user_prompt}\\n\\n### Response:\\n"


def collect_stop_token_ids(tokenizer: Any, model: Any) -> List[int]:
    \"\"\"Collect all valid turn-ending EOS token IDs for clean generation termination.\"\"\"
    eos_ids = set()
    for src in (getattr(tokenizer, "eos_token_id", None), getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, int) and src >= 0:
            eos_ids.add(src)
        elif isinstance(src, (list, tuple)):
            eos_ids.update(x for x in src if isinstance(x, int) and x >= 0)

    unk_id = getattr(tokenizer, "unk_token_id", None)
    for tok_str in ("<|im_end|>", "<|endoftext|>", "<|end|>", "<|EOT|>", "<｜end▁of▁sentence｜>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                eos_ids.add(tid)
        except Exception:
            pass
    return sorted(eos_ids) if eos_ids else [0]


def unload_model_completely(model: Any = None, tokenizer: Any = None) -> None:
    \"\"\"Deterministically release all GPU VRAM and CPU RAM between sequential model benchmarks.\"\"\"
    if model is not None:
        del model
    if tokenizer is not None:
        del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize(PRIMARY_DEVICE)
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats(PRIMARY_DEVICE)


def load_slm_for_benchmark(cfg: Dict[str, Any]) -> Tuple[Any, Any, float, str]:
    \"\"\"
    Load SLM in native FP16 on `cuda:0` with SDPA fast attention (graceful fallback to eager).
    Returns `(model, tokenizer, weights_vram_mb, active_attn_backend)`.
    \"\"\"
    unload_model_completely()
    hf_id = cfg["hf_id"]
    trust_rc = cfg.get("trust_remote_code", False)

    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust_rc)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    attn_used = "sdpa"
    model = None
    load_attempts = [
        {"attn_implementation": "sdpa", "trust_remote_code": trust_rc, "use_device_map": True},
        {"attn_implementation": None, "trust_remote_code": trust_rc, "use_device_map": True},
        {"attn_implementation": "eager", "trust_remote_code": True, "use_device_map": True},
        {"attn_implementation": None, "trust_remote_code": trust_rc, "use_device_map": False},
    ]
    last_err: Optional[Exception] = None
    for attempt in load_attempts:
        try:
            kwargs: Dict[str, Any] = {
                "torch_dtype": torch.float16,
                "trust_remote_code": attempt["trust_remote_code"],
                "low_cpu_mem_usage": True,
            }
            if attempt["use_device_map"]:
                kwargs["device_map"] = {"": 0}
            if attempt["attn_implementation"] is not None:
                kwargs["attn_implementation"] = attempt["attn_implementation"]

            model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
            if not attempt["use_device_map"]:
                model = model.to(PRIMARY_DEVICE)
            attn_used = attempt["attn_implementation"] or "default"
            break
        except Exception as exc_load:
            last_err = exc_load
            unload_model_completely()

    if model is None:
        raise RuntimeError(f"Failed to load {hf_id}: {last_err}")

    # Sanitize generation_config for deterministic greedy decoding without warnings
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

    # Warmup CUDA kernels (2 short forward generations excluded from timing)
    warmup_prompt = format_chat_prompt(tokenizer, "You are a helpful coding assistant.", "Return `ok`.")
    warmup_inputs = tokenizer(warmup_prompt, return_tensors="pt").to(PRIMARY_DEVICE)
    with torch.inference_mode():
        for _ in range(2):
            _ = model.generate(
                **warmup_inputs,
                max_new_tokens=8,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
    del warmup_inputs
    torch.cuda.synchronize(PRIMARY_DEVICE)
    torch.cuda.empty_cache()

    return model, tokenizer, round(weights_vram_mb, 2), attn_used


def run_single_inference(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int,
    stop_token_ids: List[int],
) -> Dict[str, Any]:
    \"\"\"Execute greedy deterministic generation while recording exact TTFT, latency, VRAM, tokens & energy.\"\"\"
    formatted = format_chat_prompt(tokenizer, system_prompt, user_prompt)
    encoded = tokenizer(
        formatted,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    )
    input_ids = encoded["input_ids"].to(PRIMARY_DEVICE)
    attention_mask = encoded["attention_mask"].to(PRIMARY_DEVICE)
    input_tok_len = int(input_ids.shape[1])

    ttft_hook = FirstTokenTimerCriteria()
    torch.cuda.reset_peak_memory_stats(PRIMARY_DEVICE)
    torch.cuda.synchronize(PRIMARY_DEVICE)

    with ENERGY_MONITOR.measure_context() as energy_span:
        t_start = time.perf_counter()
        eos_arg: Any = stop_token_ids[0] if len(stop_token_ids) == 1 else stop_token_ids
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_arg,
                stopping_criteria=StoppingCriteriaList([ttft_hook]),
            )
        torch.cuda.synchronize(PRIMARY_DEVICE)
        t_end = time.perf_counter()

    gen_ids = output_ids[0, input_tok_len:]
    output_tok_len = int(gen_ids.shape[0])
    response_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    total_latency_s = max(1e-6, t_end - t_start)
    ttft_s = (
        max(1e-6, ttft_hook.first_token_timestamp - t_start)
        if ttft_hook.first_token_timestamp is not None
        else total_latency_s
    )
    peak_vram_mb = torch.cuda.max_memory_allocated(PRIMARY_DEVICE) / (1024 ** 2)
    cpu_ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    tokens_per_sec = output_tok_len / total_latency_s
    cost_usd = (total_latency_s / 3600.0) * T4_HOURLY_USD

    del input_ids, attention_mask, output_ids, gen_ids

    return {
        "response_text": response_text,
        "input_tokens": input_tok_len,
        "output_tokens": output_tok_len,
        "latency_s": round(total_latency_s, 4),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "cpu_ram_mb": round(cpu_ram_mb, 2),
        "energy_joules": round(energy_span.joules, 4),
        "avg_power_watts": round(energy_span.avg_watts, 2),
        "cost_usd": cost_usd,
    }
    """))

    # -------------------------------------------------------------------------
    # CELL 5: Main Benchmark Execution Loop with Per-Model Disk Checkpointing
    # -------------------------------------------------------------------------
    cells.append(code_cell("05-run-benchmark", """
ALL_FORGE_RECORDS: List[Dict[str, Any]] = []
ALL_EXEC_RECORDS: List[Dict[str, Any]] = []
MODEL_SYSTEM_INFO: Dict[str, Dict[str, Any]] = {}

BENCHMARK_START_UTC = datetime.now(timezone.utc).isoformat()

for m_idx, m_cfg in enumerate(MODEL_CONFIGS, start=1):
    slug = m_cfg["slug"]
    forge_ckpt_file = PREDICTIONS_DIR / f"{slug}_forge_predictions.jsonl"
    exec_ckpt_file = PREDICTIONS_DIR / f"{slug}_executable_predictions.jsonl"
    meta_ckpt_file = METADATA_DIR / f"{slug}_run_info.json"

    print("\\n" + "=" * 78)
    print(f"[{m_idx}/{len(MODEL_CONFIGS)}] BENCHMARKING MODEL: {m_cfg['display_name']} ({m_cfg['hf_id']})")
    print("=" * 78)

    # Resume support if checkpoint already exists in current working session
    if forge_ckpt_file.exists() and exec_ckpt_file.exists() and meta_ckpt_file.exists():
        cached_forge = [json.loads(l) for l in forge_ckpt_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        cached_exec = [json.loads(l) for l in exec_ckpt_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(cached_forge) == len(FORGE_SAMPLES) and len(cached_exec) == len(EXEC_SAMPLES):
            print(f"  [RESUME] Loaded completed checkpoint for {slug} ({len(cached_forge)} Forge + {len(cached_exec)} Exec).")
            ALL_FORGE_RECORDS.extend(cached_forge)
            ALL_EXEC_RECORDS.extend(cached_exec)
            MODEL_SYSTEM_INFO[slug] = json.loads(meta_ckpt_file.read_text(encoding="utf-8"))
            continue

    t_load0 = time.perf_counter()
    model, tokenizer, weights_vram_mb, attn_backend = load_slm_for_benchmark(m_cfg)
    load_time_s = round(time.perf_counter() - t_load0, 2)
    stop_ids = collect_stop_token_ids(tokenizer, model)
    num_params = sum(p.numel() for p in model.parameters())

    print(
        f"  Loaded in {load_time_s:.1f}s | Params: {num_params/1e9:.2f}B | "
        f"Weights VRAM: {weights_vram_mb:.0f} MB | Attention: {attn_backend} | Stop IDs: {stop_ids}"
    )

    model_forge_rows: List[Dict[str, Any]] = []
    t_model_start = time.perf_counter()

    # 1. Evaluate 180 Forge Multi-Domain Benchmark Samples
    for s_idx, sample in enumerate(FORGE_SAMPLES, start=1):
        task = sample["task"]
        max_new = MAX_NEW_TOKENS_BY_TASK.get(task, 256)

        inf = run_single_inference(
            model=model,
            tokenizer=tokenizer,
            system_prompt=sample["system_prompt"],
            user_prompt=sample["user_prompt"],
            max_new_tokens=max_new,
            stop_token_ids=stop_ids,
        )
        qual = evaluate_forge_sample(
            task=task,
            prediction=inf["response_text"],
            reference=sample["reference_response"],
            user_prompt=sample["user_prompt"],
            metadata=sample.get("metadata"),
        )

        row = {
            "model_slug": slug,
            "model_name": m_cfg["display_name"],
            "params_b": m_cfg["params_b"],
            "weights_vram_mb": weights_vram_mb,
            "benchmark_id": sample["benchmark_id"],
            "task": task,
            "source": sample.get("source", task),
            **inf,
            **qual,
        }
        model_forge_rows.append(row)

        if s_idx % 20 == 0 or s_idx == len(FORGE_SAMPLES):
            avg_score_so_far = 100.0 * np.mean([r["task_score"] for r in model_forge_rows])
            avg_tps_so_far = np.mean([r["tokens_per_sec"] for r in model_forge_rows])
            max_vram_so_far = max(r["peak_vram_mb"] for r in model_forge_rows)
            print(
                f"  [Forge {s_idx:3d}/{len(FORGE_SAMPLES)}] Task: {task:15s} | "
                f"Running Score: {avg_score_so_far:5.1f}% | "
                f"TTFT: {inf['ttft_ms']:6.1f} ms | "
                f"Avg Speed: {avg_tps_so_far:5.1f} tok/s | "
                f"Peak VRAM: {max_vram_so_far:6.0f} MB"
            )

    # 2. Evaluate 18 Sandboxed Executable Python Coding, Bugfix & Unit-Testing Tasks
    model_exec_rows: List[Dict[str, Any]] = []
    for e_idx, ex_task in enumerate(EXEC_SAMPLES, start=1):
        inf = run_single_inference(
            model=model,
            tokenizer=tokenizer,
            system_prompt=ex_task["system_prompt"],
            user_prompt=ex_task["user_prompt"],
            max_new_tokens=MAX_NEW_TOKENS_BY_TASK["executable-python"],
            stop_token_ids=stop_ids,
        )
        ex_eval = evaluate_executable_python_task(
            prediction=inf["response_text"],
            task_record=ex_task,
            timeout_sec=4.0,
        )
        ex_row = {
            "model_slug": slug,
            "model_name": m_cfg["display_name"],
            "exec_id": ex_task["exec_id"],
            "mode": ex_task["mode"],
            "category": ex_task["category"],
            **inf,
            **ex_eval,
        }
        model_exec_rows.append(ex_row)

    pass1_pct = 100.0 * np.mean([r["pass_at_1"] for r in model_exec_rows])
    ut_rate_pct = 100.0 * np.mean([r["unit_test_pass_rate"] for r in model_exec_rows])
    cov_pct = np.mean([r["line_coverage_pct"] for r in model_exec_rows])
    elapsed_min = (time.perf_counter() - t_model_start) / 60.0
    print(
        f"  [Executable Suite {len(EXEC_SAMPLES)}/{len(EXEC_SAMPLES)}] "
        f"pass@1: {pass1_pct:5.1f}% | Unit-Test Pass Rate: {ut_rate_pct:5.1f}% | "
        f"Avg Coverage: {cov_pct:5.1f}% | Completed in {elapsed_min:.1f} min"
    )

    # Persist checkpoints immediately before unloading model
    with forge_ckpt_file.open("w", encoding="utf-8") as f:
        for r in model_forge_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")

    with exec_ckpt_file.open("w", encoding="utf-8") as f:
        for r in model_exec_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")

    run_info = {
        "slug": slug,
        "hf_id": m_cfg["hf_id"],
        "display_name": m_cfg["display_name"],
        "exact_parameters": int(num_params),
        "weights_vram_mb": weights_vram_mb,
        "peak_vram_mb": round(max(r["peak_vram_mb"] for r in model_forge_rows + model_exec_rows), 2),
        "attention_backend": attn_backend,
        "load_time_s": load_time_s,
        "eval_wall_time_min": round(elapsed_min, 2),
    }
    meta_ckpt_file.write_text(json.dumps(run_info, indent=2) + "\\n", encoding="utf-8")

    MODEL_SYSTEM_INFO[slug] = run_info
    ALL_FORGE_RECORDS.extend(model_forge_rows)
    ALL_EXEC_RECORDS.extend(model_exec_rows)

    # Release 100% of GPU VRAM before loading next model
    unload_model_completely(model, tokenizer)

BENCHMARK_END_UTC = datetime.now(timezone.utc).isoformat()
print("\\n[ALL 3 MODELS COMPLETED SUCCESSFULLY]")
    """))

    # -------------------------------------------------------------------------
    # CELL 6: Aggregation of All 16 PDF Metrics & Export of CSV / Markdown Tables
    # -------------------------------------------------------------------------
    cells.append(code_cell("06-aggregate-tables", """
df_forge = pd.DataFrame(ALL_FORGE_RECORDS)
df_exec = pd.DataFrame(ALL_EXEC_RECORDS)


def df_to_markdown_table(df: pd.DataFrame) -> str:
    \"\"\"Pure-Python DataFrame -> GitHub-Flavored Markdown table converter (no `tabulate` dependency required).\"\"\"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join([":---" if i == 0 else "---:" for i in range(len(cols))]) + " |"
    body_lines = []
    for _, row in df.iterrows():
        formatted_vals = []
        for val in row:
            if isinstance(val, float):
                formatted_vals.append(f"{val:.2f}")
            else:
                formatted_vals.append(str(val))
        body_lines.append("| " + " | ".join(formatted_vals) + " |")
    return "\\n".join([header, sep] + body_lines)


def compute_binary_classification_metrics(sub_df: pd.DataFrame) -> Dict[str, float]:
    \"\"\"Compute exact vulnerability detection Precision, Recall, F1, Accuracy & Specificity on PrimeVul.\"\"\"
    y_true = sub_df["vuln_gt_label"].astype(int).to_numpy()
    y_pred = sub_df["vuln_pred_label"].astype(int).to_numpy()

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / max(1, len(y_true))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    cwe_sub = sub_df[sub_df["cwe_exact_hit"].notna()]
    cwe_hit_rate = float(cwe_sub["cwe_exact_hit"].mean()) if len(cwe_sub) > 0 else 0.0

    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision_pct": round(100.0 * precision, 2),
        "recall_pct": round(100.0 * recall, 2),
        "f1_pct": round(100.0 * f1, 2),
        "accuracy_pct": round(100.0 * accuracy, 2),
        "specificity_pct": round(100.0 * specificity, 2),
        "cwe_hit_pct": round(100.0 * cwe_hit_rate, 2),
    }


overall_rows: List[Dict[str, Any]] = []
vuln_exec_rows: List[Dict[str, Any]] = []
efficiency_rows: List[Dict[str, Any]] = []

for m_cfg in MODEL_CONFIGS:
    slug = m_cfg["slug"]
    m_name = m_cfg["display_name"]
    sub_f = df_forge[df_forge["model_slug"] == slug]
    sub_e = df_exec[df_exec["model_slug"] == slug]
    sub_all_inf = pd.concat([
        sub_f[["latency_s", "ttft_ms", "tokens_per_sec", "peak_vram_mb", "cpu_ram_mb", "input_tokens", "output_tokens", "energy_joules", "cost_usd"]],
        sub_e[["latency_s", "ttft_ms", "tokens_per_sec", "peak_vram_mb", "cpu_ram_mb", "input_tokens", "output_tokens", "energy_joules", "cost_usd"]],
    ], ignore_index=True)

    # 1. Vulnerability / Bug-Detection Precision, Recall, F1 (code-analysis PrimeVul)
    ca_df = sub_f[sub_f["task"] == "code-analysis"]
    vuln_stats = compute_binary_classification_metrics(ca_df)

    # 2. Code quality & compilation metrics across Python test-gen + executable tasks
    tg_df = sub_f[sub_f["task"] == "test-generation"]
    dv_df = sub_f[sub_f["task"] == "devops"]

    forge_mean_pct = 100.0 * float(sub_f["task_score"].mean())
    rouge_mean_pct = 100.0 * float(sub_f["rouge_l"].mean())
    pass_at_1_pct = 100.0 * float(sub_e["pass_at_1"].mean())
    ut_pass_pct = 100.0 * float(sub_e["unit_test_pass_rate"].mean())
    line_cov_pct = float(sub_e["line_coverage_pct"].mean())

    # Combined compilation/syntax validity across Python test-gen, DevOps bash, and Executable suite
    syntax_series = pd.concat([
        tg_df["syntax_valid"],
        dv_df["syntax_valid"],
        sub_e["compilation_success"],
    ], ignore_index=True)
    compile_success_pct = 100.0 * float(syntax_series.mean())

    # Maintainability Index (0..100) across generated Python code
    mi_series = pd.concat([tg_df["maintainability_index"], sub_e["maintainability_index"]], ignore_index=True)
    valid_mi = mi_series[mi_series > 0]
    mean_mi = float(valid_mi.mean()) if len(valid_mi) > 0 else 0.0

    # Safe generated code/commands rate (DevOps + TestGen + Executable)
    sec_series = pd.concat([dv_df["security_safe"], tg_df["security_safe"], sub_e["security_safe"]], ignore_index=True)
    safe_code_pct = 100.0 * float(sec_series.mean())

    # Hallucination / structural error rate across all 180 Forge tasks
    hallucination_pct = 100.0 * float(sub_f["hallucination_flag"].mean())

    # Composite Engineering Quality Score (weighted holistic index for model selection)
    composite_quality = (
        0.45 * forge_mean_pct
        + 0.20 * pass_at_1_pct
        + 0.15 * vuln_stats["f1_pct"]
        + 0.10 * ut_pass_pct
        + 0.10 * compile_success_pct
    )

    weights_vram = MODEL_SYSTEM_INFO[slug]["weights_vram_mb"]
    peak_vram = float(sub_all_inf["peak_vram_mb"].max())
    mean_latency = float(sub_all_inf["latency_s"].mean())
    mean_ttft = float(sub_all_inf["ttft_ms"].mean())
    mean_tps = float(sub_all_inf["tokens_per_sec"].mean())
    mean_in_tok = float(sub_all_inf["input_tokens"].mean())
    mean_out_tok = float(sub_all_inf["output_tokens"].mean())
    mean_energy_j = float(sub_all_inf["energy_joules"].mean())
    total_energy_wh = float(sub_all_inf["energy_joules"].sum()) / 3600.0
    cost_per_1k_usd = float(sub_all_inf["cost_usd"].mean()) * 1000.0

    overall_rows.append({
        "Model": m_name,
        "Params (B)": m_cfg["params_b"],
        "Composite Score (%)": round(composite_quality, 2),
        "Forge 6-Task Score (%)": round(forge_mean_pct, 2),
        "Exec pass@1 (%)": round(pass_at_1_pct, 2),
        "Unit-Test Pass (%)": round(ut_pass_pct, 2),
        "Line Coverage (%)": round(line_cov_pct, 2),
        "Vuln Detection F1 (%)": vuln_stats["f1_pct"],
        "Compile/Syntax OK (%)": round(compile_success_pct, 2),
        "Maintainability Idx": round(mean_mi, 2),
        "Safe Code Rate (%)": round(safe_code_pct, 2),
        "Hallucination Rate (%)": round(hallucination_pct, 2),
        "TTFT (ms)": round(mean_ttft, 2),
        "Latency (s)": round(mean_latency, 3),
        "Throughput (tok/s)": round(mean_tps, 2),
        "Peak VRAM (MB)": round(peak_vram, 1),
        "Avg In/Out Tokens": f"{mean_in_tok:.0f} / {mean_out_tok:.0f}",
        "Energy/Task (J)": round(mean_energy_j, 2),
        "Cost / 1k Tasks ($)": round(cost_per_1k_usd, 4),
    })

    cg_pass = 100.0 * float(sub_e[sub_e["mode"] == "code_generation"]["pass_at_1"].mean())
    bf_pass = 100.0 * float(sub_e[sub_e["mode"] == "bug_fixing"]["pass_at_1"].mean())
    tg_ut = 100.0 * float(sub_e[sub_e["mode"] == "test_generation"]["unit_test_pass_rate"].mean())

    vuln_exec_rows.append({
        "Model": m_name,
        "Vuln Precision (%)": vuln_stats["precision_pct"],
        "Vuln Recall (%)": vuln_stats["recall_pct"],
        "Vuln F1 (%)": vuln_stats["f1_pct"],
        "Vuln Specificity (%)": vuln_stats["specificity_pct"],
        "CWE Exact Match (%)": vuln_stats["cwe_hit_pct"],
        "TP / FP / TN / FN": f"{vuln_stats['TP']}/{vuln_stats['FP']}/{vuln_stats['TN']}/{vuln_stats['FN']}",
        "CodeGen pass@1 (%)": round(cg_pass, 2),
        "BugFix pass@1 (%)": round(bf_pass, 2),
        "TestGen PassRate (%)": round(tg_ut, 2),
        "Exec Line Coverage (%)": round(line_cov_pct, 2),
    })

    efficiency_rows.append({
        "Model": m_name,
        "Weights VRAM (MB)": round(weights_vram, 1),
        "Peak VRAM (MB)": round(peak_vram, 1),
        "CPU RAM (MB)": round(float(sub_all_inf["cpu_ram_mb"].max()), 1),
        "TTFT Mean ± Std (ms)": f"{mean_ttft:.1f} ± {sub_all_inf['ttft_ms'].std():.1f}",
        "TTFT P50 / P95 (ms)": f"{np.percentile(sub_all_inf['ttft_ms'], 50):.1f} / {np.percentile(sub_all_inf['ttft_ms'], 95):.1f}",
        "Latency Mean ± Std (s)": f"{mean_latency:.2f} ± {sub_all_inf['latency_s'].std():.2f}",
        "Latency P50 / P95 (s)": f"{np.percentile(sub_all_inf['latency_s'], 50):.2f} / {np.percentile(sub_all_inf['latency_s'], 95):.2f}",
        "Throughput (tok/s)": round(mean_tps, 2),
        "Avg Input Tokens": round(mean_in_tok, 1),
        "Avg Output Tokens": round(mean_out_tok, 1),
        "Energy / Task (J)": round(mean_energy_j, 2),
        "Total Energy (Wh)": round(total_energy_wh, 4),
        "Cost / 1k Tasks ($)": round(cost_per_1k_usd, 4),
    })

df_overall = pd.DataFrame(overall_rows).sort_values("Composite Score (%)", ascending=False).reset_index(drop=True)
df_vuln_exec = pd.DataFrame(vuln_exec_rows)
df_efficiency = pd.DataFrame(efficiency_rows)

# Per-Task Breakdown Table (6 Forge Tasks x 3 Models)
per_task_rows: List[Dict[str, Any]] = []
TASKS_ORDER = ["code-analysis", "code-review", "debugging", "devops", "documentation", "test-generation"]
for task in TASKS_ORDER:
    for m_cfg in MODEL_CONFIGS:
        sub = df_forge[(df_forge["task"] == task) & (df_forge["model_slug"] == m_cfg["slug"])]
        per_task_rows.append({
            "Task": task,
            "Model": m_cfg["display_name"],
            "Task Score (%)": round(100.0 * float(sub["task_score"].mean()), 2),
            "ROUGE-L (%)": round(100.0 * float(sub["rouge_l"].mean()), 2),
            "Hallucination (%)": round(100.0 * float(sub["hallucination_flag"].mean()), 2),
            "Mean TTFT (ms)": round(float(sub["ttft_ms"].mean()), 2),
            "Mean Latency (s)": round(float(sub["latency_s"].mean()), 3),
            "Throughput (tok/s)": round(float(sub["tokens_per_sec"].mean()), 2),
            "Avg Out Tokens": round(float(sub["output_tokens"].mean()), 1),
            "Avg Energy (J)": round(float(sub["energy_joules"].mean()), 2),
        })
df_per_task = pd.DataFrame(per_task_rows)

# Pivot table (Models x Tasks) for clean presentation
df_task_matrix = (
    df_per_task.pivot(index="Model", columns="Task", values="Task Score (%)")[TASKS_ORDER]
    .reindex([m["display_name"] for m in MODEL_CONFIGS])
    .reset_index()
)

# Save all tables as both CSV and GitHub-Flavored Markdown
table_exports = [
    ("01_overall_benchmark_leaderboard", df_overall),
    ("02_per_task_score_matrix", df_task_matrix),
    ("03_per_task_detailed_metrics", df_per_task),
    ("04_vulnerability_and_executable_suite", df_vuln_exec),
    ("05_hardware_efficiency_and_cost", df_efficiency),
]

for base_name, df_obj in table_exports:
    csv_p = TABLES_DIR / f"{base_name}.csv"
    md_p = TABLES_DIR / f"{base_name}.md"
    df_obj.to_csv(csv_p, index=False, encoding="utf-8")
    md_p.write_text(df_to_markdown_table(df_obj) + "\\n", encoding="utf-8")

print("=== OVERALL BASELINE SLM LEADERBOARD ===")
print(df_to_markdown_table(df_overall))
print("\\n=== PER-TASK QUALITY SCORE MATRIX (%) ===")
print(df_to_markdown_table(df_task_matrix))
    """))

    # -------------------------------------------------------------------------
    # CELL 7: Publication-Grade 300-DPI Figures (Pure Matplotlib — Zero Seaborn Breakage)
    # -------------------------------------------------------------------------
    cells.append(code_cell("07-generate-figures", """
from IPython.display import Image, display

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
})

MODEL_NAMES = [m["display_name"] for m in MODEL_CONFIGS]
MODEL_COLORS = {m["display_name"]: m["color"] for m in MODEL_CONFIGS}
MODEL_SLUGS = {m["display_name"]: m["slug"] for m in MODEL_CONFIGS}

# -------------------------------------------------------------------------
# FIGURE 1: 7-Axis Radar Chart (6 Forge SE Domains + Executable pass@1)
# -------------------------------------------------------------------------
radar_axes_labels = [
    "Code Analysis\\n(PrimeVul)",
    "Code Review\\n(PR Diff)",
    "Debugging\\n(Patching)",
    "DevOps\\n(NL2SH)",
    "Documentation\\n(Python)",
    "Test Gen\\n(Pytest)",
    "Executable\\n(pass@1)",
]
N_AXES = len(radar_axes_labels)
angles = np.linspace(0, 2 * np.pi, N_AXES, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8.2, 7.2), subplot_kw=dict(polar=True))
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

for m_cfg in MODEL_CONFIGS:
    m_name = m_cfg["display_name"]
    slug = m_cfg["slug"]
    vals = [
        100.0 * float(df_forge[(df_forge["model_slug"] == slug) & (df_forge["task"] == t)]["task_score"].mean())
        for t in TASKS_ORDER
    ]
    vals.append(100.0 * float(df_exec[df_exec["model_slug"] == slug]["pass_at_1"].mean()))
    vals += vals[:1]
    ax.plot(angles, vals, linewidth=2.3, label=m_name, color=m_cfg["color"], marker="o", markersize=5)
    ax.fill(angles, vals, color=m_cfg["color"], alpha=0.11)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_axes_labels, fontsize=9.5, fontweight="bold")
ax.set_ylim(0, 100)
ax.set_yticks([20, 40, 60, 80, 100])
ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8, color="#555555")
ax.set_title("Phase 1 Zero-Shot SLM Capabilities Across Software Engineering Domains", pad=24)
ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), fontsize=9)
fig.tight_layout()
fig1_path = FIGURES_DIR / "01_radar_se_capabilities.png"
fig.savefig(fig1_path, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 2: Quality vs Throughput Pareto Frontier (Bubble = Peak VRAM)
# -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.8, 5.6))
for _, row in df_overall.iterrows():
    m_name = row["Model"]
    x_tps = float(row["Throughput (tok/s)"])
    y_qual = float(row["Composite Score (%)"])
    vram_mb = float(row["Peak VRAM (MB)"])
    energy_j = float(row["Energy/Task (J)"])
    color = MODEL_COLORS[m_name]

    ax.scatter(
        x_tps,
        y_qual,
        s=max(180.0, vram_mb / 12.0),
        color=color,
        alpha=0.82,
        edgecolors="black",
        linewidth=1.4,
        zorder=4,
    )
    ax.annotate(
        f"{m_name}\\nScore: {y_qual:.1f}% | VRAM: {vram_mb/1024:.2f} GB\\nEnergy: {energy_j:.1f} J/task",
        xy=(x_tps, y_qual),
        xytext=(10, -8),
        textcoords="offset points",
        fontsize=8.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=color, alpha=0.92),
    )

ax.set_xlabel("Generation Throughput (tokens / second) — Higher is Faster →", fontweight="bold")
ax.set_ylabel("Composite SE Quality Score (%) — Higher is Better →", fontweight="bold")
ax.set_title("Quality–Throughput–VRAM Pareto Frontier on NVIDIA Tesla T4 (FP16)")
ax.margins(x=0.28, y=0.22)
fig.tight_layout()
fig2_path = FIGURES_DIR / "02_pareto_quality_vs_throughput_vram.png"
fig.savefig(fig2_path, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 3: Annotated Domain Heatmap + Security/Executable KPIs
# -------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

heat_cols = TASKS_ORDER
heat_matrix = np.zeros((len(MODEL_CONFIGS), len(heat_cols)))
for i, m_cfg in enumerate(MODEL_CONFIGS):
    for j, t in enumerate(heat_cols):
        sub = df_forge[(df_forge["model_slug"] == m_cfg["slug"]) & (df_forge["task"] == t)]
        heat_matrix[i, j] = 100.0 * float(sub["task_score"].mean())

im = ax1.imshow(heat_matrix, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
ax1.grid(False)
ax1.set_xticks(np.arange(len(heat_cols)))
ax1.set_xticklabels([t.replace("-", "\\n") for t in heat_cols], fontsize=9, fontweight="bold")
ax1.set_yticks(np.arange(len(MODEL_CONFIGS)))
ax1.set_yticklabels([m["display_name"] for m in MODEL_CONFIGS], fontsize=9.5, fontweight="bold")
ax1.set_title("Domain Quality Score Heatmap (%)")

for i in range(heat_matrix.shape[0]):
    for j in range(heat_matrix.shape[1]):
        val = heat_matrix[i, j]
        txt_color = "white" if val > 62 else "#111111"
        ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9.5)
fig.colorbar(im, ax=ax1, fraction=0.035, pad=0.03, label="Score (%)")

kpi_names = ["Vuln F1", "Exec pass@1", "Unit-Test Pass", "Line Cov", "Compile OK"]
x_pos = np.arange(len(kpi_names))
bar_w = 0.25

for idx, m_cfg in enumerate(MODEL_CONFIGS):
    m_name = m_cfg["display_name"]
    row_ov = df_overall[df_overall["Model"] == m_name].iloc[0]
    vals = [
        float(row_ov["Vuln Detection F1 (%)"]),
        float(row_ov["Exec pass@1 (%)"]),
        float(row_ov["Unit-Test Pass (%)"]),
        float(row_ov["Line Coverage (%)"]),
        float(row_ov["Compile/Syntax OK (%)"]),
    ]
    bars = ax2.bar(x_pos + (idx - 1) * bar_w, vals, width=bar_w, label=m_name, color=m_cfg["color"], edgecolor="black", linewidth=0.6)
    for b in bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

ax2.set_xticks(x_pos)
ax2.set_xticklabels(kpi_names, fontsize=9, fontweight="bold")
ax2.set_ylim(0, 114)
ax2.set_ylabel("Percentage (%)")
ax2.set_title("Vulnerability Detection & Executable Python Suite KPIs")
ax2.legend(fontsize=8.5, loc="upper left")

fig.tight_layout()
fig3_path = FIGURES_DIR / "03_domain_heatmap_and_executable_kpis.png"
fig.savefig(fig3_path, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 4: TTFT (ms) and End-to-End Latency (s) Distributions (Boxplots + P95)
# -------------------------------------------------------------------------
fig, (ax_ttft, ax_lat) = plt.subplots(1, 2, figsize=(13.5, 5.2))

ttft_data = [df_forge[df_forge["model_slug"] == m["slug"]]["ttft_ms"].to_numpy() for m in MODEL_CONFIGS]
lat_data = [df_forge[df_forge["model_slug"] == m["slug"]]["latency_s"].to_numpy() for m in MODEL_CONFIGS]
short_labels = ["Qwen2.5-Coder\\n3B", "Phi-3.5-Mini\\n3.8B", "DeepSeek-Coder\\n1.3B"]

bp1 = ax_ttft.boxplot(ttft_data, patch_artist=True, showfliers=False, widths=0.48)
ax_ttft.set_xticks(np.arange(1, len(short_labels) + 1))
ax_ttft.set_xticklabels(short_labels, fontweight="bold")
for patch, m_cfg in zip(bp1["boxes"], MODEL_CONFIGS):
    patch.set_facecolor(m_cfg["color"])
    patch.set_alpha(0.72)
for i, arr in enumerate(ttft_data, start=1):
    p95 = np.percentile(arr, 95)
    ax_ttft.scatter([i], [p95], color="#d62728", marker="D", s=45, zorder=5, label="P95" if i == 1 else None)
    ax_ttft.text(i, p95 * 1.03, f"P95: {p95:.0f} ms", ha="center", va="bottom", fontsize=8, color="#b30000", fontweight="bold")
ax_ttft.set_title("Time-to-First-Token (TTFT) Distribution")
ax_ttft.set_ylabel("TTFT (milliseconds) — Lower is Faster")
ax_ttft.legend(loc="upper right")

bp2 = ax_lat.boxplot(lat_data, patch_artist=True, showfliers=False, widths=0.48)
ax_lat.set_xticks(np.arange(1, len(short_labels) + 1))
ax_lat.set_xticklabels(short_labels, fontweight="bold")
for patch, m_cfg in zip(bp2["boxes"], MODEL_CONFIGS):
    patch.set_facecolor(m_cfg["color"])
    patch.set_alpha(0.72)
for i, arr in enumerate(lat_data, start=1):
    p95 = np.percentile(arr, 95)
    ax_lat.scatter([i], [p95], color="#d62728", marker="D", s=45, zorder=5, label="P95" if i == 1 else None)
    ax_lat.text(i, p95 * 1.03, f"P95: {p95:.2f} s", ha="center", va="bottom", fontsize=8, color="#b30000", fontweight="bold")
ax_lat.set_title("End-to-End Inference Latency Distribution")
ax_lat.set_ylabel("Latency per Task (seconds) — Lower is Faster")
ax_lat.legend(loc="upper right")

fig.tight_layout()
fig4_path = FIGURES_DIR / "04_ttft_and_latency_distributions.png"
fig.savefig(fig4_path, bbox_inches="tight")
plt.close(fig)

# -------------------------------------------------------------------------
# FIGURE 5: Systems Footprint Dashboard (VRAM vs T4 Limit, Tokens & GPU Energy)
# -------------------------------------------------------------------------
fig, (ax_mem, ax_tok, ax_eng) = plt.subplots(1, 3, figsize=(15.2, 4.9))

x_m = np.arange(len(MODEL_CONFIGS))
w_vram = [MODEL_SYSTEM_INFO[m["slug"]]["weights_vram_mb"] / 1024.0 for m in MODEL_CONFIGS]
p_vram = [MODEL_SYSTEM_INFO[m["slug"]]["peak_vram_mb"] / 1024.0 for m in MODEL_CONFIGS]

ax_mem.bar(x_m - 0.17, w_vram, width=0.32, label="Weights VRAM (GB)", color="#4c78a8", edgecolor="black")
ax_mem.bar(x_m + 0.17, p_vram, width=0.32, label="Peak Inference VRAM (GB)", color="#f58518", edgecolor="black")
ax_mem.axhline(GPU_TOTAL_VRAM_MB / 1024.0, color="#d62728", linestyle="--", linewidth=1.3, label=f"T4 Capacity ({GPU_TOTAL_VRAM_MB/1024:.0f} GB)")
for idx, pv in enumerate(p_vram):
    ax_mem.text(idx + 0.17, pv + 0.3, f"{pv:.2f}G", ha="center", fontsize=8.5, fontweight="bold")
ax_mem.set_xticks(x_m)
ax_mem.set_xticklabels(short_labels, fontsize=8.5, fontweight="bold")
ax_mem.set_ylim(0, max(18.0, (GPU_TOTAL_VRAM_MB / 1024.0) + 2.0))
ax_mem.set_ylabel("GPU Memory (GB)")
ax_mem.set_title("GPU VRAM Footprint (FP16)")
ax_mem.legend(fontsize=8)

in_toks = [float(df_forge[df_forge["model_slug"] == m["slug"]]["input_tokens"].mean()) for m in MODEL_CONFIGS]
out_toks = [float(df_forge[df_forge["model_slug"] == m["slug"]]["output_tokens"].mean()) for m in MODEL_CONFIGS]
ax_tok.bar(x_m - 0.17, in_toks, width=0.32, label="Avg Input Tokens", color="#72b7b2", edgecolor="black")
ax_tok.bar(x_m + 0.17, out_toks, width=0.32, label="Avg Output Tokens", color="#54a24b", edgecolor="black")
for idx, ot in enumerate(out_toks):
    ax_tok.text(idx + 0.17, ot + 12, f"{ot:.0f}", ha="center", fontsize=8.5, fontweight="bold")
ax_tok.set_xticks(x_m)
ax_tok.set_xticklabels(short_labels, fontsize=8.5, fontweight="bold")
ax_tok.set_ylabel("Token Count")
ax_tok.set_title("Token Consumption Profile")
ax_tok.legend(fontsize=8)

eng_vals = [
    float(df_overall[df_overall["Model"] == m["display_name"]]["Energy/Task (J)"].iloc[0])
    for m in MODEL_CONFIGS
]
bars_e = ax_eng.bar(x_m, eng_vals, width=0.46, color=[m["color"] for m in MODEL_CONFIGS], edgecolor="black")
for b in bars_e:
    yv = b.get_height()
    ax_eng.text(b.get_x() + b.get_width() / 2, yv + max(1.0, 0.03 * max(eng_vals)), f"{yv:.1f} J", ha="center", fontsize=9, fontweight="bold")
ax_eng.set_xticks(x_m)
ax_eng.set_xticklabels(short_labels, fontsize=8.5, fontweight="bold")
ax_eng.set_ylim(0, max(eng_vals) * 1.22 + 5)
ax_eng.set_ylabel("Energy per Task (Joules)")
ax_eng.set_title("GPU Energy Consumption per Task")

fig.tight_layout()
fig5_path = FIGURES_DIR / "05_memory_tokens_and_energy_profile.png"
fig.savefig(fig5_path, bbox_inches="tight")
plt.close(fig)

saved_figs = sorted(FIGURES_DIR.glob("*.png"))
print(f"Generated {len(saved_figs)} publication-grade 300-DPI figures:")
for fp in saved_figs:
    print(f"  - {fp.name} ({fp.stat().st_size / 1024:.1f} KB)")
    try:
        display(Image(filename=str(fp), width=820))
    except Exception:
        pass
    """))

    # -------------------------------------------------------------------------
    # CELL 8: Executive Markdown Report, Reproducibility Manifest & .zip Packaging
    # -------------------------------------------------------------------------
    cells.append(code_cell("08-package-results", """
winner_row = df_overall.iloc[0]
winner_name = str(winner_row["Model"])
winner_score = float(winner_row["Composite Score (%)"])

experiment_manifest = {
    "experiment_id": "phase1_baseline_slm_benchmark_v1",
    "started_at_utc": BENCHMARK_START_UTC,
    "completed_at_utc": BENCHMARK_END_UTC,
    "seed": SEED,
    "hardware": {
        "gpu_name": GPU_NAME,
        "gpu_total_vram_mb": GPU_TOTAL_VRAM_MB,
        "compute_capability": GPU_COMPUTE_CAP,
        "nvml_power_sensor_active": ENERGY_MONITOR.nvml_available,
    },
    "software": {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "optional_packages": OPTIONAL_DEPS,
    },
    "dataset": {
        "forge_samples": len(FORGE_SAMPLES),
        "executable_samples": len(EXEC_SAMPLES),
        "forge_sha256": sha256_file(FORGE_BENCH_PATH),
        "executable_sha256": sha256_file(EXEC_BENCH_PATH),
    },
    "models": MODEL_SYSTEM_INFO,
    "recommended_finetuning_candidate": {
        "winner_by_composite_score": winner_name,
        "composite_score_pct": winner_score,
        "selected_phase2_target": "Qwen/Qwen2.5-Coder-3B-Instruct",
    },
}

manifest_out = METADATA_DIR / "experiment_manifest.json"
manifest_out.write_text(json.dumps(experiment_manifest, indent=2) + "\\n", encoding="utf-8")

report_md = f\"\"\"# Phase 1 Experimental Report — Baseline Small Language Model (SLM) Benchmark

**Experiment ID**: `phase1_baseline_slm_benchmark_v1`  
**Execution Hardware**: `{GPU_NAME}` (`{GPU_TOTAL_VRAM_MB:.0f} MB VRAM`, Compute Capability `{GPU_COMPUTE_CAP}`, Precision `FP16`)  
**Software Stack**: `PyTorch {torch.__version__}` | `Transformers {transformers.__version__}` | `CUDA {torch.version.cuda}`  
**Evaluation Corpus**: `{len(FORGE_SAMPLES)}` stratified **Forge** test cases (`30/task × 6 SE domains`) + `{len(EXEC_SAMPLES)}` sandboxed executable Python coding/testing tasks (`seed = {SEED}`)

---

## 1. Overall SLM Leaderboard (All 16 Specification Metrics)

{df_to_markdown_table(df_overall)}

---

## 2. Per-Domain Quality Breakdown Across the 6 Forge Agents (%)

{df_to_markdown_table(df_task_matrix)}

---

## 3. Security Vulnerability Detection (`PrimeVul`) & Sandboxed Executable Python Suite

{df_to_markdown_table(df_vuln_exec)}

---

## 4. Hardware Telemetry, Latency Percentiles, Memory, Energy & Cloud Cost

{df_to_markdown_table(df_efficiency)}

---

## 5. Visual Analysis Artifacts (`figures/`)

1. ![Radar Capabilities](figures/01_radar_se_capabilities.png)
2. ![Pareto Quality vs Throughput](figures/02_pareto_quality_vs_throughput_vram.png)
3. ![Domain Heatmap & Executable KPIs](figures/03_domain_heatmap_and_executable_kpis.png)
4. ![TTFT & Latency Distributions](figures/04_ttft_and_latency_distributions.png)
5. ![VRAM, Tokens & GPU Energy](figures/05_memory_tokens_and_energy_profile.png)

---

## 6. Engineering Conclusion & Phase 2 Fine-Tuning Transition

- **Top Baseline Model**: **{winner_name}** achieved the highest holistic Composite Software Engineering Score (**{winner_score:.2f}%**).
- **Phase 2 Transition**: Based on code specialization, multi-task generalization across the 6 Forge domains, and low-resource local inference compatibility with **Ollama (`GGUF Q4_K_M`, ~1.9 GB)**, **`Qwen/Qwen2.5-Coder-3B-Instruct`** is established as our primary baseline for **Phase 2 Unsloth QLoRA Fine-Tuning** on the curated `train-v3.jsonl` splits.
\"\"\"

report_path = RESULTS_DIR / "REPORT_FIRST_BENCHMARK.md"
report_path.write_text(report_md, encoding="utf-8")

# Create single-click downloadable ZIP archive in /kaggle/working/
zip_output_path = WORK_ROOT / "first_benchmark_results.zip"
if zip_output_path.exists():
    zip_output_path.unlink()

archived_files: List[str] = []
with zipfile.ZipFile(zip_output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for file_path in sorted(RESULTS_DIR.rglob("*")):
        if file_path.is_file():
            rel_name = file_path.relative_to(RESULTS_DIR).as_posix()
            zf.write(file_path, arcname=rel_name)
            archived_files.append(rel_name)

zip_size_mb = zip_output_path.stat().st_size / (1024 ** 2)

print("=" * 78)
print("BENCHMARK ARTIFACT PACKAGING COMPLETE")
print("=" * 78)
print(f"Downloadable Archive : {zip_output_path} ({zip_size_mb:.2f} MB)")
print(f"Total Bundled Files  : {len(archived_files)}")
for rel in archived_files:
    print(f"  [x] {rel}")
print("=" * 78)
print("NEXT STEP: Download `first_benchmark_results.zip` from Kaggle's Output panel")
print("           and extract it into `results/01_first_benchmark/` in your Git repository!")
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
                "version": "3.10.14",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    nb_dir = repo_root / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)

    notebook_obj = build_notebook(repo_root)
    out_path = nb_dir / "01_first_slm_benchmark.ipynb"
    out_path.write_text(
        json.dumps(notebook_obj, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Generated validated Kaggle notebook: {out_path} ({len(notebook_obj['cells'])} cells)")


if __name__ == "__main__":
    main()
