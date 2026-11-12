#!/usr/bin/env python3
"""
Deterministic Benchmark Dataset & Kaggle Bundle Builder (Phase 1 & Phase 3).

Streams `dataset/<task>/test.jsonl` with zero heavy RAM usage to construct:
  1. `data/benchmark/se_benchmark_v1.jsonl` (180 stratified Forge samples: 30/task)
  2. `data/benchmark/se_executable_eval_v1.jsonl` (18 self-contained executable SE tasks)
  3. `data/benchmark/benchmark_manifest.json` (SHA-256 hashes, distributions, security audit)
  4. `data/kaggle_upload/se_slm_benchmark_bundle.zip` (Single-click Kaggle Dataset upload)
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List


SEED = 20261107
SAMPLES_PER_TASK = 30
MAX_PROMPT_CHARS = 5200
MAX_REF_CHARS = 3500

TASKS = [
    "code-analysis",
    "code-review",
    "debugging",
    "devops",
    "documentation",
    "test-generation",
]

SECRET_PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"ghp_[A-Za-z0-9]{36}"),
    re.compile(r"-----BEGIN (?:RSA|OPENSSH|EC|DSA) PRIVATE KEY-----"),
    re.compile(r"sk-[A-Za-z0-9]{40,}"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def contains_secret(text: str) -> bool:
    return any(p.search(text) for p in SECRET_PATTERNS)


def is_valid_record(rec: Dict[str, Any]) -> bool:
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return False
    sys_msg, usr_msg, ast_msg = msgs[0].get("content", ""), msgs[1].get("content", ""), msgs[2].get("content", "")
    if not usr_msg.strip() or not ast_msg.strip():
        return False
    if len(usr_msg) > MAX_PROMPT_CHARS or len(usr_msg) < 12:
        return False
    if len(ast_msg) > MAX_REF_CHARS or len(ast_msg) < 3:
        return False
    combined = f"{sys_msg}\n{usr_msg}\n{ast_msg}"
    if contains_secret(combined):
        return False
    return True


def reservoir_sample_task(task: str, dataset_root: Path, k: int, rng: random.Random) -> List[Dict[str, Any]]:
    test_path = dataset_root / task / "test.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test split: {test_path}")

    if task == "code-analysis":
        # Strictly balanced 50% vulnerable (label=1) and 50% safe (label=0)
        k_pos = k // 2
        k_neg = k - k_pos
        pos_pool: List[Dict[str, Any]] = []
        neg_pool: List[Dict[str, Any]] = []
        n_pos_seen = 0
        n_neg_seen = 0

        with test_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                rec = json.loads(line)
                if not is_valid_record(rec):
                    continue
                label = int(rec.get("label", 0))
                rec["_source_line"] = idx
                if label == 1:
                    n_pos_seen += 1
                    if len(pos_pool) < k_pos:
                        pos_pool.append(rec)
                    else:
                        j = rng.randint(0, n_pos_seen - 1)
                        if j < k_pos:
                            pos_pool[j] = rec
                else:
                    n_neg_seen += 1
                    if len(neg_pool) < k_neg:
                        neg_pool.append(rec)
                    else:
                        j = rng.randint(0, n_neg_seen - 1)
                        if j < k_neg:
                            neg_pool[j] = rec

        combined = pos_pool + neg_pool
        rng.shuffle(combined)
        return combined

    pool: List[Dict[str, Any]] = []
    n_seen = 0
    with test_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            rec = json.loads(line)
            if not is_valid_record(rec):
                continue
            rec["_source_line"] = idx
            n_seen += 1
            if len(pool) < k:
                pool.append(rec)
            else:
                j = rng.randint(0, n_seen - 1)
                if j < k:
                    pool[j] = rec
    return pool


def normalize_benchmark_record(rec: Dict[str, Any], task: str, idx_in_task: int) -> Dict[str, Any]:
    msgs = rec["messages"]
    return {
        "benchmark_id": f"{task}_{idx_in_task:03d}",
        "task": task,
        "source": rec.get("source", task),
        "source_line": rec.get("_source_line", -1),
        "system_prompt": msgs[0]["content"],
        "user_prompt": msgs[1]["content"],
        "reference_response": msgs[2]["content"],
        "metadata": {
            "label": rec.get("label"),
            "cwe": rec.get("cwe"),
            "project": rec.get("project"),
            "negative_kind": rec.get("negative_kind"),
        },
    }


def build_executable_se_suite() -> List[Dict[str, Any]]:
    """
    18 self-contained Software Engineering & DevOps Python tasks (6 code generation,
    6 bug-fixing, 6 unit-test generation) enabling 100% deterministic sandboxed
    execution for pass@1, compilation/execution rate, unit-test pass rate & line coverage.
    """
    sys_codegen = (
        "You are Forge, a concise software-engineering assistant. "
        "Return ONLY valid Python code inside a ```python ... ``` block implementing the requested function."
    )
    sys_bugfix = (
        "You are Forge, a concise debugging assistant. Fix the bug in the supplied Python function "
        "and return ONLY the complete corrected Python function inside a ```python ... ``` block."
    )
    sys_testgen = (
        "You are Forge, a concise test-generation assistant. Write standalone Python `def test_*():` "
        "functions using plain `assert` statements covering normal paths, edge cases, and invalid inputs. "
        "Do NOT import external packages beyond the Python standard library. Return ONLY a ```python ... ``` block."
    )

    return [
        # --- 6 Code Generation Tasks ---
        {
            "exec_id": "exec_codegen_001",
            "mode": "code_generation",
            "category": "devops-semver",
            "system_prompt": sys_codegen,
            "user_prompt": (
                "Implement `compare_semver(v1: str, v2: str) -> int` in Python. "
                "Each version has format `MAJOR.MINOR.PATCH` (optional leading `'v'`, e.g. `'v1.2.10'`). "
                "Return `-1` if v1 < v2, `0` if equal, and `1` if v1 > v2. Raise `ValueError` on malformed inputs."
            ),
            "assertions": [
                "assert compare_semver('1.2.3', '1.2.3') == 0",
                "assert compare_semver('v1.2.9', '1.2.10') == -1",
                "assert compare_semver('2.0.0', 'v1.99.99') == 1",
                "assert compare_semver('0.0.1', '0.0.0') == 1",
                "try:\n    compare_semver('1.2', '1.2.0')\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "exec_id": "exec_codegen_002",
            "mode": "code_generation",
            "category": "ci-dag-cycle",
            "system_prompt": sys_codegen,
            "user_prompt": (
                "Implement `has_dependency_cycle(graph: dict[str, list[str]]) -> bool` in Python "
                "that detects whether a directed CI/CD job dependency graph contains any cycle."
            ),
            "assertions": [
                "assert has_dependency_cycle({'build': ['lint'], 'test': ['build'], 'lint': []}) is False",
                "assert has_dependency_cycle({'a': ['b'], 'b': ['c'], 'c': ['a']}) is True",
                "assert has_dependency_cycle({'self': ['self']}) is True",
                "assert has_dependency_cycle({}) is False",
            ],
        },
        {
            "exec_id": "exec_codegen_003",
            "mode": "code_generation",
            "category": "log-parser",
            "system_prompt": sys_codegen,
            "user_prompt": (
                "Implement `summarize_error_codes(lines: list[str]) -> dict[int, int]` in Python. "
                "Each log line ends with `status=<INT>` (e.g. `'GET /api/users status=502'`). "
                "Count frequencies ONLY for HTTP error status codes (`400 <= status <= 599`), ignoring malformed lines."
            ),
            "assertions": [
                "assert summarize_error_codes(['GET /a status=200', 'POST /b status=500', 'GET /c status=404', 'POST /d status=500']) == {500: 2, 404: 1}",
                "assert summarize_error_codes(['invalid line', 'GET /ok status=204']) == {}",
                "assert summarize_error_codes(['GET /x status=400', 'GET /y status=599', 'GET /z status=600']) == {400: 1, 599: 1}",
            ],
        },
        {
            "exec_id": "exec_codegen_004",
            "mode": "code_generation",
            "category": "retry-backoff",
            "system_prompt": sys_codegen,
            "user_prompt": (
                "Implement `backoff_schedule(base: float, factor: float, retries: int, max_delay: float) -> list[float]`. "
                "For attempt `i` in `0..retries-1`, delay is `min(max_delay, base * (factor ** i))`. "
                "Return empty list if `retries <= 0`; raise `ValueError` if `base <= 0`, `factor < 1`, or `max_delay <= 0`."
            ),
            "assertions": [
                "assert backoff_schedule(1.0, 2.0, 4, 5.0) == [1.0, 2.0, 4.0, 5.0]",
                "assert backoff_schedule(0.5, 2.0, 0, 10.0) == []",
                "assert backoff_schedule(2.0, 1.0, 3, 10.0) == [2.0, 2.0, 2.0]",
                "try:\n    backoff_schedule(-1.0, 2.0, 3, 5.0)\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "exec_id": "exec_codegen_005",
            "mode": "code_generation",
            "category": "secret-redactor",
            "system_prompt": sys_codegen,
            "user_prompt": (
                "Implement `redact_env_secrets(env_text: str) -> str` in Python. "
                "Given `.env` lines (`KEY=VALUE`, ignoring blank lines and `#` comment lines verbatim), "
                "replace `VALUE` with `'[REDACTED]'` whenever `KEY` contains `'SECRET'`, `'TOKEN'`, `'PASSWORD'`, or `'API_KEY'` (case-insensitive)."
            ),
            "assertions": [
                "assert redact_env_secrets('APP_ENV=prod\\nDB_PASSWORD=s3cr3t\\nPORT=8080') == 'APP_ENV=prod\\nDB_PASSWORD=[REDACTED]\\nPORT=8080'",
                "assert redact_env_secrets('# comment\\ngh_token=abc123') == '# comment\\ngh_token=[REDACTED]'",
                "assert redact_env_secrets('PUBLIC_URL=https://example.com') == 'PUBLIC_URL=https://example.com'",
            ],
        },
        {
            "exec_id": "exec_codegen_006",
            "mode": "code_generation",
            "category": "rate-limiter",
            "system_prompt": sys_codegen,
            "user_prompt": (
                "Implement `filter_allowed_requests(timestamps: list[int], window_sec: int, max_requests: int) -> list[bool]`. "
                "Given non-decreasing request timestamps in seconds, return a boolean list indicating whether each request "
                "is allowed under a sliding window `[t - window_sec + 1, t]` counting ONLY previously allowed requests."
            ),
            "assertions": [
                "assert filter_allowed_requests([1, 2, 3, 4, 11], 10, 3) == [True, True, True, False, True]",
                "assert filter_allowed_requests([5, 5, 5], 1, 2) == [True, True, False]",
                "assert filter_allowed_requests([], 10, 5) == []",
            ],
        },
        # --- 6 Bug-Fixing Tasks ---
        {
            "exec_id": "exec_bugfix_001",
            "mode": "bug_fixing",
            "category": "off-by-one-chunking",
            "system_prompt": sys_bugfix,
            "user_prompt": (
                "Fix the bug in `chunk_items` (currently drops trailing elements and loops infinitely on `size <= 0` instead of raising `ValueError`):\n"
                "```python\n"
                "def chunk_items(items: list, size: int) -> list[list]:\n"
                "    out = []\n"
                "    for i in range(0, len(items) - size, size):\n"
                "        out.append(items[i:i + size])\n"
                "    return out\n"
                "```"
            ),
            "assertions": [
                "assert chunk_items([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
                "assert chunk_items([1, 2, 3], 3) == [[1, 2, 3]]",
                "assert chunk_items([], 4) == []",
                "try:\n    chunk_items([1, 2], 0)\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "exec_id": "exec_bugfix_002",
            "mode": "bug_fixing",
            "category": "mutable-default-bug",
            "system_prompt": sys_bugfix,
            "user_prompt": (
                "Fix the state-leakage bug across calls in `append_audit_event`:\n"
                "```python\n"
                "def append_audit_event(event: str, history: list[str] = []) -> list[str]:\n"
                "    history.append(event.strip())\n"
                "    return history\n"
                "```"
            ),
            "assertions": [
                "assert append_audit_event('login') == ['login']",
                "assert append_audit_event('logout') == ['logout']",
                "existing = ['init']\nassert append_audit_event('deploy', existing) == ['init', 'deploy']",
            ],
        },
        {
            "exec_id": "exec_bugfix_003",
            "mode": "bug_fixing",
            "category": "percentile-p95-bug",
            "system_prompt": sys_bugfix,
            "user_prompt": (
                "Fix the bug in `compute_p95_latency` (mutates input list, crashes on single-element list or empty list which should raise `ValueError`, and uses wrong index):\n"
                "```python\n"
                "import math\n"
                "def compute_p95_latency(latencies: list[float]) -> float:\n"
                "    latencies.sort()\n"
                "    idx = int(0.95 * len(latencies))\n"
                "    return latencies[idx]\n"
                "```\n"
                "Use nearest-rank index `max(0, math.ceil(0.95 * len(sorted_vals)) - 1)` without mutating the caller's list."
            ),
            "assertions": [
                "data = [100.0, 10.0, 20.0, 30.0, 40.0]\nres = compute_p95_latency(data)\nassert res == 100.0 and data[0] == 100.0",
                "assert compute_p95_latency([42.5]) == 42.5",
                "assert compute_p95_latency(list(range(1, 21))) == 19",
                "try:\n    compute_p95_latency([])\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "exec_id": "exec_bugfix_004",
            "mode": "bug_fixing",
            "category": "path-traversal-guard",
            "system_prompt": sys_bugfix,
            "user_prompt": (
                "Fix the security vulnerability in `is_safe_subpath(base_dir: str, user_path: str) -> bool` "
                "(currently vulnerable to prefix bypass like `/var/app_secrets` matching `/var/app` and `..` traversal):\n"
                "```python\n"
                "import os\n"
                "def is_safe_subpath(base_dir: str, user_path: str) -> bool:\n"
                "    full = os.path.abspath(os.path.join(base_dir, user_path))\n"
                "    return full.startswith(os.path.abspath(base_dir))\n"
                "```"
            ),
            "assertions": [
                "assert is_safe_subpath('/var/app', 'logs/app.log') is True",
                "assert is_safe_subpath('/var/app', '../app_secrets/key.pem') is False",
                "assert is_safe_subpath('/var/app', '../../etc/passwd') is False",
                "assert is_safe_subpath('/var/app', '') is True",
            ],
        },
        {
            "exec_id": "exec_bugfix_005",
            "mode": "bug_fixing",
            "category": "json-deep-merge",
            "system_prompt": sys_bugfix,
            "user_prompt": (
                "Fix `deep_merge_configs(base: dict, override: dict) -> dict` so nested dicts are merged recursively "
                "without mutating either `base` or `override`:\n"
                "```python\n"
                "def deep_merge_configs(base: dict, override: dict) -> dict:\n"
                "    merged = base\n"
                "    for k, v in override.items():\n"
                "        if isinstance(v, dict) and isinstance(merged.get(k), dict):\n"
                "            merged[k] = deep_merge_configs(merged[k], v)\n"
                "        else:\n"
                "            merged[k] = v\n"
                "    return merged\n"
                "```"
            ),
            "assertions": [
                "b = {'db': {'host': 'localhost', 'port': 5432}, 'debug': False}\no = {'db': {'port': 6432}}\nm = deep_merge_configs(b, o)\nassert m == {'db': {'host': 'localhost', 'port': 6432}, 'debug': False} and b['db']['port'] == 5432",
                "assert deep_merge_configs({'a': 1}, {'a': {'nested': True}}) == {'a': {'nested': True}}",
            ],
        },
        {
            "exec_id": "exec_bugfix_006",
            "mode": "bug_fixing",
            "category": "env-bool-parser",
            "system_prompt": sys_bugfix,
            "user_prompt": (
                "Fix `parse_bool_flag(val: str) -> bool` (`bool('false')` evaluates to `True` in Python! "
                "Accept `'1','true','yes','on'` as `True`, `'0','false','no','off'` as `False` case-insensitively with whitespace stripped, else raise `ValueError`):\n"
                "```python\n"
                "def parse_bool_flag(val: str) -> bool:\n"
                "    return bool(val.strip().lower())\n"
                "```"
            ),
            "assertions": [
                "assert parse_bool_flag('true') is True and parse_bool_flag(' YES ') is True and parse_bool_flag('1') is True",
                "assert parse_bool_flag('false') is False and parse_bool_flag('0') is False and parse_bool_flag('Off') is False",
                "try:\n    parse_bool_flag('maybe')\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        # --- 6 Unit-Test Generation Tasks (with line-coverage + mutant killing!) ---
        {
            "exec_id": "exec_testgen_001",
            "mode": "test_generation",
            "category": "unit-test-slugify",
            "system_prompt": sys_testgen,
            "user_prompt": (
                "Write unit tests (`def test_*():`) for `slugify_branch_name`:\n"
                "```python\n"
                "import re\n"
                "def slugify_branch_name(title: str, max_len: int = 40) -> str:\n"
                "    if max_len < 5:\n"
                "        raise ValueError('max_len must be >= 5')\n"
                "    cleaned = re.sub(r'[^a-zA-Z0-9]+', '-', title.strip().lower()).strip('-')\n"
                "    if not cleaned:\n"
                "        return 'unnamed-branch'\n"
                "    return cleaned[:max_len].rstrip('-')\n"
                "```"
            ),
            "target_code": (
                "import re\n"
                "def slugify_branch_name(title: str, max_len: int = 40) -> str:\n"
                "    if max_len < 5:\n"
                "        raise ValueError('max_len must be >= 5')\n"
                "    cleaned = re.sub(r'[^a-zA-Z0-9]+', '-', title.strip().lower()).strip('-')\n"
                "    if not cleaned:\n"
                "        return 'unnamed-branch'\n"
                "    return cleaned[:max_len].rstrip('-')\n"
            ),
            "mutants": [
                "import re\ndef slugify_branch_name(title: str, max_len: int = 40) -> str:\n    cleaned = re.sub(r'[^a-zA-Z0-9]+', '-', title.strip().lower()).strip('-')\n    return cleaned[:max_len]\n"
            ],
        },
        {
            "exec_id": "exec_testgen_002",
            "mode": "test_generation",
            "category": "unit-test-circuit-breaker",
            "system_prompt": sys_testgen,
            "user_prompt": (
                "Write unit tests (`def test_*():`) for `CircuitBreaker`:\n"
                "```python\n"
                "class CircuitBreaker:\n"
                "    def __init__(self, threshold: int = 3):\n"
                "        if threshold < 1:\n"
                "            raise ValueError('threshold >= 1 required')\n"
                "        self.threshold = threshold\n"
                "        self.failures = 0\n"
                "        self.state = 'CLOSED'\n"
                "    def record_failure(self) -> str:\n"
                "        self.failures += 1\n"
                "        if self.failures >= self.threshold:\n"
                "            self.state = 'OPEN'\n"
                "        return self.state\n"
                "    def record_success(self) -> str:\n"
                "        self.failures = 0\n"
                "        self.state = 'CLOSED'\n"
                "        return self.state\n"
                "```"
            ),
            "target_code": (
                "class CircuitBreaker:\n"
                "    def __init__(self, threshold: int = 3):\n"
                "        if threshold < 1:\n"
                "            raise ValueError('threshold >= 1 required')\n"
                "        self.threshold = threshold\n"
                "        self.failures = 0\n"
                "        self.state = 'CLOSED'\n"
                "    def record_failure(self) -> str:\n"
                "        self.failures += 1\n"
                "        if self.failures >= self.threshold:\n"
                "            self.state = 'OPEN'\n"
                "        return self.state\n"
                "    def record_success(self) -> str:\n"
                "        self.failures = 0\n"
                "        self.state = 'CLOSED'\n"
                "        return self.state\n"
            ),
            "mutants": [
                "class CircuitBreaker:\n    def __init__(self, threshold: int = 3):\n        self.threshold = threshold\n        self.failures = 0\n        self.state = 'CLOSED'\n    def record_failure(self) -> str:\n        self.failures += 1\n        if self.failures > self.threshold:\n            self.state = 'OPEN'\n        return self.state\n    def record_success(self) -> str:\n        self.state = 'CLOSED'\n        return self.state\n"
            ],
        },
        {
            "exec_id": "exec_testgen_003",
            "mode": "test_generation",
            "category": "unit-test-token-budget",
            "system_prompt": sys_testgen,
            "user_prompt": (
                "Write unit tests (`def test_*():`) for `allocate_context_budget`:\n"
                "```python\n"
                "def allocate_context_budget(total_tokens: int, system_tokens: int, reserve_output: int) -> int:\n"
                "    if total_tokens <= 0 or system_tokens < 0 or reserve_output <= 0:\n"
                "        raise ValueError('Invalid token parameters')\n"
                "    available = total_tokens - system_tokens - reserve_output\n"
                "    return max(0, available)\n"
                "```"
            ),
            "target_code": (
                "def allocate_context_budget(total_tokens: int, system_tokens: int, reserve_output: int) -> int:\n"
                "    if total_tokens <= 0 or system_tokens < 0 or reserve_output <= 0:\n"
                "        raise ValueError('Invalid token parameters')\n"
                "    available = total_tokens - system_tokens - reserve_output\n"
                "    return max(0, available)\n"
            ),
            "mutants": [
                "def allocate_context_budget(total_tokens: int, system_tokens: int, reserve_output: int) -> int:\n    return total_tokens - system_tokens - reserve_output\n"
            ],
        },
        {
            "exec_id": "exec_testgen_004",
            "mode": "test_generation",
            "category": "unit-test-parse-kv",
            "system_prompt": sys_testgen,
            "user_prompt": (
                "Write unit tests (`def test_*():`) for `parse_cli_overrides`:\n"
                "```python\n"
                "def parse_cli_overrides(pairs: list[str]) -> dict[str, str]:\n"
                "    result = {}\n"
                "    for item in pairs:\n"
                "        if '=' not in item:\n"
                "            raise ValueError(f'Missing = in {item}')\n"
                "        key, val = item.split('=', 1)\n"
                "        key = key.strip()\n"
                "        if not key:\n"
                "            raise ValueError('Empty key')\n"
                "        result[key] = val.strip()\n"
                "    return result\n"
                "```"
            ),
            "target_code": (
                "def parse_cli_overrides(pairs: list[str]) -> dict[str, str]:\n"
                "    result = {}\n"
                "    for item in pairs:\n"
                "        if '=' not in item:\n"
                "            raise ValueError(f'Missing = in {item}')\n"
                "        key, val = item.split('=', 1)\n"
                "        key = key.strip()\n"
                "        if not key:\n"
                "            raise ValueError('Empty key')\n"
                "        result[key] = val.strip()\n"
                "    return result\n"
            ),
            "mutants": [
                "def parse_cli_overrides(pairs: list[str]) -> dict[str, str]:\n    return dict(item.split('=') for item in pairs)\n"
            ],
        },
        {
            "exec_id": "exec_testgen_005",
            "mode": "test_generation",
            "category": "unit-test-sla-uptime",
            "system_prompt": sys_testgen,
            "user_prompt": (
                "Write unit tests (`def test_*():`) for `calculate_uptime_pct`:\n"
                "```python\n"
                "def calculate_uptime_pct(total_minutes: float, downtime_minutes: float) -> float:\n"
                "    if total_minutes <= 0 or downtime_minutes < 0 or downtime_minutes > total_minutes:\n"
                "        raise ValueError('Invalid duration values')\n"
                "    return round(100.0 * (total_minutes - downtime_minutes) / total_minutes, 4)\n"
                "```"
            ),
            "target_code": (
                "def calculate_uptime_pct(total_minutes: float, downtime_minutes: float) -> float:\n"
                "    if total_minutes <= 0 or downtime_minutes < 0 or downtime_minutes > total_minutes:\n"
                "        raise ValueError('Invalid duration values')\n"
                "    return round(100.0 * (total_minutes - downtime_minutes) / total_minutes, 4)\n"
            ),
            "mutants": [
                "def calculate_uptime_pct(total_minutes: float, downtime_minutes: float) -> float:\n    return round(100.0 * (total_minutes - downtime_minutes) / total_minutes, 2)\n"
            ],
        },
        {
            "exec_id": "exec_testgen_006",
            "mode": "test_generation",
            "category": "unit-test-docker-tag",
            "system_prompt": sys_testgen,
            "user_prompt": (
                "Write unit tests (`def test_*():`) for `split_image_reference`:\n"
                "```python\n"
                "def split_image_reference(image: str) -> tuple[str, str]:\n"
                "    image = image.strip()\n"
                "    if not image:\n"
                "        raise ValueError('Empty image reference')\n"
                "    last_slash = image.rfind('/')\n"
                "    last_colon = image.rfind(':')\n"
                "    if last_colon > last_slash:\n"
                "        repo, tag = image[:last_colon], image[last_colon + 1:]\n"
                "        if not repo or not tag:\n"
                "            raise ValueError('Invalid image:tag')\n"
                "        return repo, tag\n"
                "    return image, 'latest'\n"
                "```"
            ),
            "target_code": (
                "def split_image_reference(image: str) -> tuple[str, str]:\n"
                "    image = image.strip()\n"
                "    if not image:\n"
                "        raise ValueError('Empty image reference')\n"
                "    last_slash = image.rfind('/')\n"
                "    last_colon = image.rfind(':')\n"
                "    if last_colon > last_slash:\n"
                "        repo, tag = image[:last_colon], image[last_colon + 1:]\n"
                "        if not repo or not tag:\n"
                "            raise ValueError('Invalid image:tag')\n"
                "        return repo, tag\n"
                "    return image, 'latest'\n"
            ),
            "mutants": [
                "def split_image_reference(image: str) -> tuple[str, str]:\n    if ':' in image:\n        return tuple(image.split(':', 1))\n    return image, 'latest'\n"
            ],
        },
    ]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    dataset_root = repo_root / "dataset"
    bench_dir = repo_root / "data" / "benchmark"
    kaggle_dir = repo_root / "data" / "kaggle_upload"
    bench_dir.mkdir(parents=True, exist_ok=True)
    kaggle_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    all_records: List[Dict[str, Any]] = []
    per_task_stats: Dict[str, Any] = {}

    for task in TASKS:
        sampled = reservoir_sample_task(task, dataset_root, SAMPLES_PER_TASK, rng)
        normalized = [normalize_benchmark_record(r, task, i + 1) for i, r in enumerate(sampled)]
        all_records.extend(normalized)

        prompt_chars = [len(r["user_prompt"]) for r in normalized]
        ref_chars = [len(r["reference_response"]) for r in normalized]
        stat_entry: Dict[str, Any] = {
            "count": len(normalized),
            "avg_prompt_chars": round(sum(prompt_chars) / len(prompt_chars), 1),
            "max_prompt_chars": max(prompt_chars),
            "avg_reference_chars": round(sum(ref_chars) / len(ref_chars), 1),
        }
        if task == "code-analysis":
            n_vuln = sum(1 for r in normalized if r["metadata"].get("label") == 1)
            stat_entry["vulnerable_count"] = n_vuln
            stat_entry["safe_count"] = len(normalized) - n_vuln
        per_task_stats[task] = stat_entry

    forge_jsonl_path = bench_dir / "se_benchmark_v1.jsonl"
    with forge_jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    exec_records = build_executable_se_suite()
    exec_jsonl_path = bench_dir / "se_executable_eval_v1.jsonl"
    with exec_jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in exec_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "benchmark_version": "1.0.0",
        "seed": SEED,
        "security_secret_scan": "PASSED (0 secrets detected)",
        "forge_benchmark": {
            "file": "se_benchmark_v1.jsonl",
            "total_records": len(all_records),
            "samples_per_task": SAMPLES_PER_TASK,
            "sha256": sha256_file(forge_jsonl_path),
            "tasks": per_task_stats,
        },
        "executable_python_suite": {
            "file": "se_executable_eval_v1.jsonl",
            "total_records": len(exec_records),
            "modes": {
                "code_generation": sum(1 for r in exec_records if r["mode"] == "code_generation"),
                "bug_fixing": sum(1 for r in exec_records if r["mode"] == "bug_fixing"),
                "test_generation": sum(1 for r in exec_records if r["mode"] == "test_generation"),
            },
            "sha256": sha256_file(exec_jsonl_path),
        },
    }

    manifest_path = bench_dir / "benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    kaggle_meta = {
        "title": "SE SLM Benchmark Suite v1",
        "id": "your-kaggle-username/se-slm-benchmark-v1",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (kaggle_dir / "dataset-metadata.json").write_text(
        json.dumps(kaggle_meta, indent=2) + "\n", encoding="utf-8"
    )

    zip_path = kaggle_dir / "se_slm_benchmark_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(forge_jsonl_path, arcname="se_benchmark_v1.jsonl")
        zf.write(exec_jsonl_path, arcname="se_executable_eval_v1.jsonl")
        zf.write(manifest_path, arcname="benchmark_manifest.json")

    size_kb = zip_path.stat().st_size / 1024.0
    print(f"[OK] Built {forge_jsonl_path.name} ({len(all_records)} Forge samples)")
    print(f"[OK] Built {exec_jsonl_path.name} ({len(exec_records)} executable Python tasks)")
    print(f"[OK] Built Kaggle upload bundle: {zip_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
