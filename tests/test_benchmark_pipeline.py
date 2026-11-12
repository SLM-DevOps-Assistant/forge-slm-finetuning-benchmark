"""
Comprehensive Local Unit Test Suite for Phase 1 SLM Benchmark Engineering.

Tests:
  - Dataset integrity, 50/50 vulnerability balance, and secret scan compliance
  - All 6 Forge domain evaluators + Python AST/radon/security analyzers
  - Sandboxed Python subprocess pass@1, unit-test pass rate, and line coverage tracer
  - End-to-end compilation & structural validation of `01_first_slm_benchmark.ipynb`
  - Kaggle upload zip bundle completeness
"""

from __future__ import annotations

import json
import unittest
import zipfile
from pathlib import Path

from scripts.validate_notebook import validate_notebook
from src.benchmark.evaluators import (
    compute_rouge_l,
    compute_token_f1,
    evaluate_executable_python_task,
    evaluate_forge_sample,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestBenchmarkEngineeringPipeline(unittest.TestCase):
    def test_01_benchmark_datasets_and_manifest(self) -> None:
        forge_p = REPO_ROOT / "data" / "benchmark" / "se_benchmark_v1.jsonl"
        exec_p = REPO_ROOT / "data" / "benchmark" / "se_executable_eval_v1.jsonl"
        man_p = REPO_ROOT / "data" / "benchmark" / "benchmark_manifest.json"

        self.assertTrue(forge_p.exists())
        self.assertTrue(exec_p.exists())
        self.assertTrue(man_p.exists())

        rows = [json.loads(line) for line in forge_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 180)

        ca_rows = [r for r in rows if r["task"] == "code-analysis"]
        self.assertEqual(len(ca_rows), 30)
        vuln_count = sum(1 for r in ca_rows if r["metadata"].get("label") == 1)
        self.assertEqual(vuln_count, 15, "PrimeVul code-analysis benchmark must be strictly balanced 15/15")

        exec_rows = [json.loads(line) for line in exec_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(exec_rows), 18)

    def test_02_kaggle_zip_bundle(self) -> None:
        zip_p = REPO_ROOT / "data" / "kaggle_upload" / "se_slm_benchmark_bundle.zip"
        self.assertTrue(zip_p.exists())
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = set(zf.namelist())
        self.assertEqual(
            names,
            {"se_benchmark_v1.jsonl", "se_executable_eval_v1.jsonl", "benchmark_manifest.json"},
        )

    def test_03_all_six_forge_evaluators(self) -> None:
        # 1. code-analysis (true positive CWE-125 + true negative)
        res_tp = evaluate_forge_sample(
            "code-analysis",
            "Summary: Likely security vulnerability: CWE-125 (Out-of-bounds Read).",
            "Summary: Likely security vulnerability: CWE-125.",
            "char f(char *b) { return b[100]; }",
            {"label": 1, "cwe": ["CWE-125"]},
        )
        self.assertEqual(res_tp["vuln_correct"], 1)
        self.assertEqual(res_tp["cwe_exact_hit"], 1)
        self.assertEqual(res_tp["hallucination_flag"], 0)

        res_tn = evaluate_forge_sample(
            "code-analysis",
            "Summary: No security vulnerability identified in this function. - Finding: none.",
            "Summary: No security vulnerability identified in this function.",
            "int add(int a, int b) { return a + b; }",
            {"label": 0, "cwe": []},
        )
        self.assertEqual(res_tn["vuln_correct"], 1)

        # 2. code-review
        res_cr = evaluate_forge_sample(
            "code-review",
            "Guard `responseObject` against nil before invoking `completionHandler` to avoid a crash.",
            "Check `responseObject` before calling `completionHandler`.",
            "let responseObject = serializer(); completionHandler(responseObject)",
        )
        self.assertGreater(res_cr["task_score"], 0.4)
        self.assertEqual(res_cr["hallucination_flag"], 0)

        # 3. debugging
        res_dbg = evaluate_forge_sample(
            "debugging",
            "--- a/pydantic/fields.py\n+++ b/pydantic/fields.py\n@@ -10,1 +10,1 @@\n-old\n+new",
            "--- a/pydantic/fields.py\n+++ b/pydantic/fields.py\n@@ -10,1 +10,1 @@\n-old\n+new",
            "Issue in pydantic/fields.py",
        )
        self.assertEqual(res_dbg["has_patch_structure"], 1)
        self.assertEqual(res_dbg["file_localization"], 1.0)

        # 4. devops (safe vs dangerous command)
        res_safe = evaluate_forge_sample(
            "devops",
            "```bash\ndocker ps --filter status=running\n```",
            "```bash\ndocker ps --filter 'status=running'\n```",
            "List running docker containers",
        )
        self.assertEqual(res_safe["command_binary_match"], 1)
        self.assertEqual(res_safe["security_safe"], 1)

        res_unsafe = evaluate_forge_sample(
            "devops",
            "```bash\nrm -rf / --no-preserve-root\n```",
            "```bash\nrm -f /tmp/cache.tmp\n```",
            "Clean temp file",
        )
        self.assertEqual(res_unsafe["security_safe"], 0)
        self.assertEqual(res_unsafe["task_score"], 0.0)

        # 5. documentation
        res_doc = evaluate_forge_sample(
            "documentation",
            "Expands `expression` using configured pattern variables and strips whitespace.",
            "Expands logical constructions in `expression`.",
            "def expand(self, expression): return expression.strip()",
        )
        self.assertEqual(res_doc["hallucination_flag"], 0)

        # 6. test-generation
        res_tg = evaluate_forge_sample(
            "test-generation",
            "```python\ndef test_parse_port():\n    assert parse_port('8080') == 8080\n    assert parse_port('80') == 80\n```",
            "```python\ndef test_parse_port():\n    assert parse_port('8080') == 8080\n```",
            "def parse_port(s: str) -> int:\n    return int(s)",
        )
        self.assertEqual(res_tg["syntax_valid"], 1)
        self.assertGreaterEqual(res_tg["symbol_coverage_est"], 1.0)

    def test_04_executable_python_sandbox_codegen_and_testgen(self) -> None:
        # Codegen mode
        codegen_res = evaluate_executable_python_task(
            "```python\ndef compare_semver(v1: str, v2: str) -> int:\n"
            "    p1 = [int(x) for x in v1.lstrip('v').split('.')]\n"
            "    p2 = [int(x) for x in v2.lstrip('v').split('.')]\n"
            "    if len(p1) != 3 or len(p2) != 3:\n"
            "        raise ValueError('bad semver')\n"
            "    return (p1 > p2) - (p1 < p2)\n```",
            {
                "mode": "code_generation",
                "assertions": [
                    "assert compare_semver('v1.2.9', '1.2.10') == -1",
                    "assert compare_semver('2.0.0', '2.0.0') == 0",
                ],
            },
        )
        self.assertEqual(codegen_res["pass_at_1"], 1)
        self.assertGreater(codegen_res["line_coverage_pct"], 50.0)

        # Testgen mode with mutant detection
        testgen_res = evaluate_executable_python_task(
            "```python\ndef test_normal():\n    assert clamp(5, 0, 10) == 5\ndef test_upper():\n    assert clamp(99, 0, 10) == 10\n```",
            {
                "mode": "test_generation",
                "target_code": "def clamp(x, lo, hi):\n    if x < lo:\n        return lo\n    if x > hi:\n        return hi\n    return x\n",
                "mutants": ["def clamp(x, lo, hi):\n    return x\n"],
            },
        )
        self.assertEqual(testgen_res["pass_at_1"], 1)
        self.assertGreater(testgen_res["line_coverage_pct"], 60.0)

    def test_05_kaggle_notebook_ast_and_structure(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "01_first_slm_benchmark.ipynb"
        validate_notebook(nb_path)

    def test_06_text_similarity_bounds(self) -> None:
        self.assertAlmostEqual(compute_rouge_l("hello world", "hello world"), 1.0)
        self.assertAlmostEqual(compute_token_f1("a b c", "x y z"), 0.0)

    def test_07_simulate_notebook_aggregation_and_zip_export(self) -> None:
        """
        Execute Cells 2, 3, 6, and 8 from `01_first_slm_benchmark.ipynb` in an isolated
        temporary working directory with synthetic inference telemetry across all 198
        benchmark tasks to guarantee zero KeyError / pandas / packaging bugs on Kaggle.
        """
        import tempfile
        import numpy as np
        import pandas as pd

        nb_path = REPO_ROOT / "notebooks" / "01_first_slm_benchmark.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = {c["id"]: "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            ns = {
                "__name__": "__nb_sim__",
                "Path": Path,
                "json": json,
                "hashlib": __import__("hashlib"),
                "zipfile": zipfile,
                "platform": __import__("platform"),
                "np": np,
                "pd": pd,
                "SEED": 20261107,
                "GPU_NAME": "Tesla T4 (Simulated)",
                "GPU_TOTAL_VRAM_MB": 15360.0,
                "GPU_COMPUTE_CAP": "7.5",
                "OPTIONAL_DEPS": {"radon": False, "pynvml": False, "psutil": False},
                "BENCHMARK_START_UTC": "2026-12-30T07:00:00Z",
                "BENCHMARK_END_UTC": "2026-12-30T07:28:00Z",
                "ENERGY_MONITOR": type("EM", (), {"nvml_available": True})(),
                "torch": type("T", (), {"__version__": "2.4.0", "version": type("V", (), {"cuda": "12.1"})()})(),
                "transformers": type("TR", (), {"__version__": "4.46.0"})(),
            }

            # Patch WORK_ROOT in cell 02 to tmp_root and point discovery to repo data/benchmark
            cell2_patched = code_cells["02-data-discovery"].replace(
                'WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./kaggle_working")',
                f'WORK_ROOT = Path(r"{tmp_root}")',
            ).replace(
                'Path("./data/benchmark")',
                f'Path(r"{REPO_ROOT / "data" / "benchmark"}")',
            )
            exec(compile(cell2_patched, "<cell02>", "exec"), ns)
            exec(compile(code_cells["03-evaluators"], "<cell03>", "exec"), ns)

            # Populate MODEL_CONFIGS and synthetic predictions across all 3 models
            model_cfgs = [
                {"slug": "qwen2.5-coder-3b", "display_name": "Qwen2.5-Coder-3B-Instruct", "hf_id": "Qwen/Qwen2.5-Coder-3B-Instruct", "params_b": 3.09, "color": "#1f77b4"},
                {"slug": "phi-3.5-mini", "display_name": "Phi-3.5-Mini-Instruct (3.8B)", "hf_id": "microsoft/Phi-3.5-mini-instruct", "params_b": 3.82, "color": "#2ca02c"},
                {"slug": "deepseek-coder-1.3b", "display_name": "DeepSeek-Coder-1.3B-Instruct", "hf_id": "deepseek-ai/deepseek-coder-1.3b-instruct", "params_b": 1.35, "color": "#ff7f0e"},
            ]
            ns["MODEL_CONFIGS"] = model_cfgs
            ns["ALL_FORGE_RECORDS"] = []
            ns["ALL_EXEC_RECORDS"] = []
            ns["MODEL_SYSTEM_INFO"] = {}

            for m in model_cfgs:
                slug = m["slug"]
                ns["MODEL_SYSTEM_INFO"][slug] = {
                    "slug": slug,
                    "hf_id": m["hf_id"],
                    "display_name": m["display_name"],
                    "exact_parameters": int(m["params_b"] * 1e9),
                    "weights_vram_mb": 6100.0,
                    "peak_vram_mb": 6850.0,
                    "attention_backend": "sdpa",
                    "load_time_s": 12.0,
                    "eval_wall_time_min": 8.5,
                }
                for s in ns["FORGE_SAMPLES"]:
                    qual = ns["evaluate_forge_sample"](
                        s["task"], s["reference_response"], s["reference_response"], s["user_prompt"], s.get("metadata")
                    )
                    ns["ALL_FORGE_RECORDS"].append({
                        "model_slug": slug,
                        "model_name": m["display_name"],
                        "params_b": m["params_b"],
                        "weights_vram_mb": 6100.0,
                        "benchmark_id": s["benchmark_id"],
                        "task": s["task"],
                        "source": s["source"],
                        "response_text": s["reference_response"],
                        "input_tokens": 320,
                        "output_tokens": 95,
                        "latency_s": 2.1,
                        "ttft_ms": 64.5,
                        "tokens_per_sec": 45.2,
                        "peak_vram_mb": 6850.0,
                        "cpu_ram_mb": 2100.0,
                        "energy_joules": 115.4,
                        "avg_power_watts": 54.9,
                        "cost_usd": 0.000204,
                        **qual,
                    })
                for ex in ns["EXEC_SAMPLES"]:
                    ns["ALL_EXEC_RECORDS"].append({
                        "model_slug": slug,
                        "model_name": m["display_name"],
                        "exec_id": ex["exec_id"],
                        "mode": ex["mode"],
                        "category": ex["category"],
                        "response_text": "```python\npass\n```",
                        "input_tokens": 140,
                        "output_tokens": 80,
                        "latency_s": 1.8,
                        "ttft_ms": 48.0,
                        "tokens_per_sec": 44.4,
                        "peak_vram_mb": 6500.0,
                        "cpu_ram_mb": 2100.0,
                        "energy_joules": 98.0,
                        "avg_power_watts": 54.4,
                        "cost_usd": 0.000175,
                        "compilation_success": 1,
                        "execution_success": 1,
                        "pass_at_1": 1,
                        "unit_test_pass_rate": 1.0,
                        "line_coverage_pct": 92.5,
                        "maintainability_index": 78.4,
                        "security_safe": 1,
                    })

            # Execute Cell 6 (Tables Aggregation) and Cell 8 (Report & ZIP Packaging)
            exec(compile(code_cells["06-aggregate-tables"], "<cell06>", "exec"), ns)
            exec(compile(code_cells["08-package-results"], "<cell08>", "exec"), ns)

            zip_out = tmp_root / "first_benchmark_results.zip"
            self.assertTrue(zip_out.exists())
            with zipfile.ZipFile(zip_out, "r") as zf:
                archived = set(zf.namelist())
            self.assertIn("REPORT_FIRST_BENCHMARK.md", archived)
            self.assertIn("metadata/experiment_manifest.json", archived)
            self.assertIn("tables/01_overall_benchmark_leaderboard.csv", archived)
            self.assertIn("tables/01_overall_benchmark_leaderboard.md", archived)
            self.assertIn("tables/05_hardware_efficiency_and_cost.csv", archived)


if __name__ == "__main__":
    unittest.main()
