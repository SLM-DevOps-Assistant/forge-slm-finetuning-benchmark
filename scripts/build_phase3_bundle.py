#!/usr/bin/env python3
"""
Phase 3 Self-Contained Kaggle Evaluation & Ablations Bundle Builder.

Packages into `data/kaggle_upload/se_slm_phase3_eval_bundle.zip`:
  1. `se_benchmark_v1.jsonl` (180 Forge test cases — identical to Phase 1)
  2. `se_executable_eval_v1.jsonl` (18 sandboxed Python coding/testing tasks — identical to Phase 1)
  3. `se_composite_agentic_eval_v1.jsonl` (12 end-to-end SE tasks for Single-Agent vs Multi-Agent ablation)
  4. `benchmark_manifest.json`
  5. `phase1_baseline/` (Phase 1 CSV leaderboards & raw Base Qwen-3B predictions for paired comparisons)
  6. `phase2_summary/` (Phase 2 training manifest & perplexity table)
  7. `lora_adapter/` (Phase 2 Step-200 Best QLoRA checkpoint weights & config)
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List


def build_composite_agentic_suite() -> List[Dict[str, Any]]:
    """
    12 end-to-end Software Engineering composite scenarios requiring:
      (1) Security/Bug Diagnosis -> (2) Patched Python Function -> (3) Unit Test Suite.
    Used in Study 5B to compare Single-Agent Monolithic generation against a
    3-Agent Specialized Forge Workflow (Analyzer -> Debugger -> Test-Generator).
    """
    return [
        {
            "comp_id": "comp_001",
            "title": "SQL Query Identifier Sanitizer",
            "func_name": "sanitize_column_name",
            "buggy_code": (
                "def sanitize_column_name(col: str) -> str:\n"
                "    # BUG: allows SQL injection characters like ';' and '--'\n"
                "    return col.strip()\n"
            ),
            "spec": (
                "`sanitize_column_name(col: str) -> str` must strip whitespace, verify `col` matches "
                "`^[a-zA-Z_][a-zA-Z0-9_]{0,63}$`, and return `col` if valid or raise `ValueError` otherwise."
            ),
            "assertions": [
                "assert sanitize_column_name(' user_id ') == 'user_id'",
                "assert sanitize_column_name('_created_at2') == '_created_at2'",
                "try:\n    sanitize_column_name('id; DROP TABLE users--')\n    assert False\nexcept ValueError:\n    pass",
                "try:\n    sanitize_column_name('123bad')\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_002",
            "title": "Safe Integer Division Rate Calculator",
            "func_name": "error_rate_pct",
            "buggy_code": (
                "def error_rate_pct(errors: int, total: int) -> float:\n"
                "    return round(100.0 * errors / total, 2)\n"
            ),
            "spec": (
                "`error_rate_pct(errors: int, total: int) -> float` must return `0.0` when `total == 0` "
                "(only if `errors == 0`), raise `ValueError` if `errors < 0`, `total < 0`, or `errors > total`, "
                "and otherwise return `round(100.0 * errors / total, 2)`."
            ),
            "assertions": [
                "assert error_rate_pct(0, 0) == 0.0",
                "assert error_rate_pct(5, 200) == 2.5",
                "try:\n    error_rate_pct(5, 0)\n    assert False\nexcept ValueError:\n    pass",
                "try:\n    error_rate_pct(-1, 10)\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_003",
            "title": "JWT Expiration Window Validator",
            "func_name": "is_token_active",
            "buggy_code": (
                "def is_token_active(exp_ts: int, now_ts: int, leeway_sec: int = 0) -> bool:\n"
                "    return now_ts < exp_ts - leeway_sec\n"
            ),
            "spec": (
                "`is_token_active(exp_ts: int, now_ts: int, leeway_sec: int = 0) -> bool` must raise `ValueError` "
                "if `leeway_sec < 0`, and return `True` iff `now_ts <= exp_ts + leeway_sec`."
            ),
            "assertions": [
                "assert is_token_active(1000, 1000, 0) is True",
                "assert is_token_active(1000, 1005, 5) is True",
                "assert is_token_active(1000, 1006, 5) is False",
                "try:\n    is_token_active(1000, 900, -5)\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_004",
            "title": "Safe YAML/Env Port Validator",
            "func_name": "validate_listen_port",
            "buggy_code": (
                "def validate_listen_port(port_val: str | int, allow_privileged: bool = False) -> int:\n"
                "    p = int(port_val)\n"
                "    return p\n"
            ),
            "spec": (
                "`validate_listen_port(port_val: str | int, allow_privileged: bool = False) -> int` must convert "
                "`port_val` to `int` (rejecting booleans like `True` with `ValueError`), enforce `1 <= p <= 65535`, "
                "and reject `p < 1024` with `ValueError` when `allow_privileged` is `False`."
            ),
            "assertions": [
                "assert validate_listen_port('8080') == 8080",
                "assert validate_listen_port(443, allow_privileged=True) == 443",
                "try:\n    validate_listen_port(80, allow_privileged=False)\n    assert False\nexcept ValueError:\n    pass",
                "try:\n    validate_listen_port(70000)\n    assert False\nexcept ValueError:\n    pass",
                "try:\n    validate_listen_port(True, allow_privileged=True)\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_005",
            "title": "Git Commit Hash Prefix Validator",
            "func_name": "normalize_commit_sha",
            "buggy_code": (
                "def normalize_commit_sha(sha: str) -> str:\n"
                "    return sha.lower()\n"
            ),
            "spec": (
                "`normalize_commit_sha(sha: str) -> str` must strip whitespace, lowercase `sha`, and verify it is "
                "between `7` and `40` hexadecimal characters (`0-9a-f`), else raise `ValueError`."
            ),
            "assertions": [
                "assert normalize_commit_sha('  A1B2C3D  ') == 'a1b2c3d'",
                "assert normalize_commit_sha('0123456789abcdef0123456789abcdef01234567') == '0123456789abcdef0123456789abcdef01234567'",
                "try:\n    normalize_commit_sha('abc12')\n    assert False\nexcept ValueError:\n    pass",
                "try:\n    normalize_commit_sha('zzzzzzz')\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_006",
            "title": "Webhook Signature Constant-Time Check",
            "func_name": "verify_webhook_header",
            "buggy_code": (
                "import hashlib, hmac\n"
                "def verify_webhook_header(payload: bytes, secret: str, header: str) -> bool:\n"
                "    digest = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()\n"
                "    return header.split('=')[1] == digest\n"
            ),
            "spec": (
                "`verify_webhook_header(payload: bytes, secret: str, header: str) -> bool` must raise `ValueError` "
                "if `not secret`, return `False` cleanly (never `IndexError`) if `header` does not start with `'sha256='`, "
                "and compare the hex HMAC-SHA256 digest using `hmac.compare_digest`."
            ),
            "assertions": [
                "import hashlib, hmac\nsig = 'sha256=' + hmac.new(b'sec', b'body', hashlib.sha256).hexdigest()\nassert verify_webhook_header(b'body', 'sec', sig) is True",
                "assert verify_webhook_header(b'body', 'sec', 'malformed_header') is False",
                "assert verify_webhook_header(b'body', 'sec', 'sha256=0000') is False",
                "try:\n    verify_webhook_header(b'body', '', 'sha256=abc')\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_007",
            "title": "Kubernetes Memory Limit Parser (Mi/Gi)",
            "func_name": "parse_k8s_memory_mib",
            "buggy_code": (
                "def parse_k8s_memory_mib(spec: str) -> int:\n"
                "    if spec.endswith('Gi'):\n"
                "        return int(spec[:-2]) * 1000\n"
                "    return int(spec[:-2])\n"
            ),
            "spec": (
                "`parse_k8s_memory_mib(spec: str) -> int` must strip whitespace and convert positive integer memory "
                "strings ending in `'Mi'` (`1x`) or `'Gi'` (`1024x`) into MiB (e.g. `'2Gi' -> 2048`, `'512Mi' -> 512`). "
                "Raise `ValueError` for `<= 0`, missing units, or malformed strings."
            ),
            "assertions": [
                "assert parse_k8s_memory_mib('512Mi') == 512",
                "assert parse_k8s_memory_mib(' 2Gi ') == 2048",
                "try:\n    parse_k8s_memory_mib('0Mi')\n    assert False\nexcept ValueError:\n    pass",
                "try:\n    parse_k8s_memory_mib('1024')\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_008",
            "title": "Log Sanitizer against CRLF Log Injection",
            "func_name": "sanitize_log_field",
            "buggy_code": (
                "def sanitize_log_field(val: str, max_len: int = 120) -> str:\n"
                "    return val[:max_len]\n"
            ),
            "spec": (
                "`sanitize_log_field(val: str, max_len: int = 120) -> str` must raise `ValueError` if `max_len < 1`, "
                "replace all `'\\r'`, `'\\n'`, and `'\\t'` characters with single spaces `' '`, strip outer whitespace, "
                "and truncate to `max_len`."
            ),
            "assertions": [
                "assert sanitize_log_field('alice\\nADMIN_LOGIN=true') == 'alice ADMIN_LOGIN=true'",
                "assert sanitize_log_field('  hello\\r\\nworld  ', 5) == 'hello'",
                "try:\n    sanitize_log_field('ok', 0)\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_009",
            "title": "CI Test Flakiness Score Calculator",
            "func_name": "is_flaky_test",
            "buggy_code": (
                "def is_flaky_test(outcomes: list[bool]) -> bool:\n"
                "    return True in outcomes and False in outcomes\n"
            ),
            "spec": (
                "`is_flaky_test(outcomes: list[bool]) -> bool` must raise `ValueError` if `len(outcomes) < 2`, "
                "and return `True` iff the list contains BOTH at least one `True` and at least one `False`."
            ),
            "assertions": [
                "assert is_flaky_test([True, False, True]) is True",
                "assert is_flaky_test([True, True, True]) is False",
                "assert is_flaky_test([False, False]) is False",
                "try:\n    is_flaky_test([True])\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_010",
            "title": "Allow-Listed CLI Command Validator (MCP Security)",
            "func_name": "validate_mcp_command",
            "buggy_code": (
                "def validate_mcp_command(cmd: str, allowlist: set[str]) -> list[str]:\n"
                "    parts = cmd.split()\n"
                "    if parts[0] in allowlist:\n"
                "        return parts\n"
                "    raise PermissionError('Blocked')\n"
            ),
            "spec": (
                "`validate_mcp_command(cmd: str, allowlist: set[str]) -> list[str]` must raise `ValueError` on empty "
                "`cmd`, raise `PermissionError` if `cmd` contains shell chaining/redirection metacharacters "
                "(`';'`, `'&&'`, `'||'`, `'|'`, `'`'`, `'$('`, `'>'`, `'<'`) OR if `parts[0]` is not in `allowlist`, "
                "and otherwise return `cmd.split()`."
            ),
            "assertions": [
                "assert validate_mcp_command('pytest tests/unit', {'pytest', 'git'}) == ['pytest', 'tests/unit']",
                "try:\n    validate_mcp_command('pytest ; rm -rf /', {'pytest'})\n    assert False\nexcept PermissionError:\n    pass",
                "try:\n    validate_mcp_command('curl http://evil', {'pytest'})\n    assert False\nexcept PermissionError:\n    pass",
                "try:\n    validate_mcp_command('   ', {'pytest'})\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_011",
            "title": "Exponential Moving Average Latency Tracker",
            "func_name": "compute_ema_series",
            "buggy_code": (
                "def compute_ema_series(values: list[float], alpha: float = 0.2) -> list[float]:\n"
                "    ema = [0.0]\n"
                "    for v in values:\n"
                "        ema.append(alpha * v + (1 - alpha) * ema[-1])\n"
                "    return ema\n"
            ),
            "spec": (
                "`compute_ema_series(values: list[float], alpha: float = 0.2) -> list[float]` must raise `ValueError` "
                "unless `0.0 < alpha <= 1.0`, return `[]` for empty `values`, initialize `ema[0] = float(values[0])`, "
                "and compute `ema[i] = round(alpha * values[i] + (1.0 - alpha) * ema[i-1], 4)`."
            ),
            "assertions": [
                "assert compute_ema_series([], 0.5) == []",
                "assert compute_ema_series([10.0, 20.0], 0.5) == [10.0, 15.0]",
                "try:\n    compute_ema_series([1.0], 0.0)\n    assert False\nexcept ValueError:\n    pass",
            ],
        },
        {
            "comp_id": "comp_012",
            "title": "API Key Masking for LLMOps Audit Logs",
            "func_name": "mask_api_key",
            "buggy_code": (
                "def mask_api_key(key: str) -> str:\n"
                "    return key[:4] + '****' + key[-4:]\n"
            ),
            "spec": (
                "`mask_api_key(key: str) -> str` must strip whitespace; if `len(stripped) <= 8`, return `'[REDACTED]'` "
                "(never leaking short secrets!), else return `stripped[:4] + '...' + stripped[-4:]`."
            ),
            "assertions": [
                "assert mask_api_key('sk-1234567890abcdef') == 'sk-1...cdef'",
                "assert mask_api_key('short123') == '[REDACTED]'",
                "assert mask_api_key('   ') == '[REDACTED]'",
            ],
        },
    ]


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    bench_dir = repo_root / "data" / "benchmark"
    kaggle_dir = repo_root / "data" / "kaggle_upload"
    p1_dir = repo_root / "results" / "01_first_benchmark"
    p2_dir = repo_root / "results" / "02_qlora_finetuning"
    adapter_dir = p2_dir / "lora_adapter"

    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(
            f"Missing Phase 2 LoRA weights at {adapter_dir / 'adapter_model.safetensors'}!"
        )

    comp_tasks = build_composite_agentic_suite()
    comp_path = bench_dir / "se_composite_agentic_eval_v1.jsonl"
    with comp_path.open("w", encoding="utf-8", newline="\n") as f:
        for t in comp_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    zip_path = kaggle_dir / "se_slm_phase3_eval_bundle.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Core Benchmark Suites
        for fname in (
            "se_benchmark_v1.jsonl",
            "se_executable_eval_v1.jsonl",
            "se_composite_agentic_eval_v1.jsonl",
            "benchmark_manifest.json",
        ):
            zf.write(bench_dir / fname, arcname=fname)

        # 2. Phase 1 Baseline Tables & Base Qwen-3B Raw Predictions
        for csv_p in sorted((p1_dir / "tables").glob("*.csv")):
            zf.write(csv_p, arcname=f"phase1_baseline/{csv_p.name}")
        if (p1_dir / "metadata" / "experiment_manifest.json").exists():
            zf.write(
                p1_dir / "metadata" / "experiment_manifest.json",
                arcname="phase1_baseline/experiment_manifest.json",
            )
        for pred_name in (
            "qwen2.5-coder-3b_forge_predictions.jsonl",
            "qwen2.5-coder-3b_executable_predictions.jsonl",
        ):
            pp = p1_dir / "predictions" / pred_name
            if pp.exists():
                zf.write(pp, arcname=f"phase1_baseline/{pred_name}")

        # 3. Phase 2 Training Summary
        if (p2_dir / "metadata" / "finetuning_manifest.json").exists():
            zf.write(
                p2_dir / "metadata" / "finetuning_manifest.json",
                arcname="phase2_summary/finetuning_manifest.json",
            )
        ppl_csv = p2_dir / "tables" / "03_per_task_perplexity_before_vs_after.csv"
        if ppl_csv.exists():
            zf.write(ppl_csv, arcname="phase2_summary/03_per_task_perplexity_before_vs_after.csv")

        # 4. Phase 2 Best LoRA Adapter
        for fp in sorted(adapter_dir.iterdir()):
            if fp.is_file():
                zf.write(fp, arcname=f"lora_adapter/{fp.name}")

    size_mb = zip_path.stat().st_size / (1024 ** 2)
    print(f"[OK] Built {comp_path.name} ({len(comp_tasks)} composite agentic SE scenarios)")
    print(f"[OK] Built self-contained Phase 3 Kaggle bundle: {zip_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
